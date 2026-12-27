package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.Parameter
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.Dropout
import ai.djl.nn.norm.LayerNorm
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.NormalInitializer
import ai.djl.util.PairList
import kotlin.math.sqrt

/** Hierarchical entity-pair and neighborhood encoders for link prediction. */
internal class HittER(
    private val numEntities: Long,
    numRelations: Long,
    private val width: Int,
    heads: Int,
    entityLayers: Int,
    contextLayers: Int,
) : AbstractBlock() {
    private fun table(
        name: String,
        rows: Long,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(Shape(rows, width.toLong()))
                .optInitializer(NormalInitializer(0.02f))
                .build(),
        )

    // The final input row is [MASK]. It is excluded from the candidate vocabulary.
    private val entities = table("entities", numEntities + 1)
    private val relations = table("relations", 2 * numRelations)
    private val specials = table("specials", 2)
    private val pairTypes = table("pairTypes", 3)
    private val contextTypes = table("contextTypes", 3)
    private val entityEncoder = List(entityLayers) { addChildBlock("entity$it", HittERLayer(width, heads)) }
    private val contextEncoder = List(contextLayers) { addChildBlock("context$it", HittERLayer(width, heads)) }

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val shape = Shape(1, 3, width.toLong())
        for (layer in entityEncoder + contextEncoder) layer.initialize(manager, dataType, shape)
    }

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = Array(2) { Shape(inputs[0][0], numEntities) }

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val (entityIds, relationIds, present) = inputs
        val owner = entityIds.manager
        val device = entityIds.device
        val batch = entityIds.shape[0]
        val pairs = entityIds.shape[1]
        val dim = width.toLong()
        return owner.newSubManager().use { scope ->
            scope.tempAttachAll(entityIds, relationIds, present)

            fun weights(parameter: Parameter) = parameterStore.getValue(parameter, device, training)

            val entityTable = weights(entities)
            val entityTokens = entityTable.get(entityIds.reshape(-1)).also { it.attach(scope) }
            val relationTokens = weights(relations).get(relationIds.reshape(-1)).also { it.attach(scope) }
            val specialTokens = weights(specials).get(":, :").also { it.attach(scope) }
            val cls = specialTokens.get("0").reshape(1, 1, dim).broadcast(Shape(batch * pairs, 1, dim))
            val lowerTypes = weights(pairTypes).get(":, :").also { it.attach(scope) }
            val tokens = cls.concat(entityTokens.expandDims(1), 1).concat(relationTokens.expandDims(1), 1).add(lowerTypes)
            var lower = Dropout.dropout(tokens, 0.6f, training).head()
            for (layer in entityEncoder) lower = layer.encode(parameterStore, lower, null, training)

            val pairsEncoded = lower.get(":, 0, :").reshape(batch, pairs, dim)
            val global = specialTokens.get("1").reshape(1, 1, dim).broadcast(Shape(batch, 1, dim))
            val typeIds = scope.create(LongArray(pairs.toInt() + 1) { index -> minOf(index, 2).toLong() })
            val upperTypes = weights(contextTypes).get(typeIds).also { it.attach(scope) }
            val padding =
                scope
                    .ones(Shape(batch, 1))
                    .concat(present, 1)
                    .sub(1f)
                    .mul(1e9f)
                    .reshape(batch, 1, 1, pairs + 1)
            var context = global.concat(pairsEncoded, 1).add(upperTypes)
            for (layer in contextEncoder) context = layer.encode(parameterStore, context, padding, training)

            val vocabulary = entityTable.get("0:$numEntities, :").also { it.attach(scope) }.transpose()
            val link = context.get(":, 0, :").matMul(vocabulary).also { it.attach(owner) }
            if (training) {
                val recovery = context.get(":, 1, :").matMul(vocabulary).also { it.attach(owner) }
                NDList(link, recovery)
            } else {
                NDList(link)
            }
        }
    }
}

/** Bidirectional multi-head attention with token-wise layer normalization. */
private class HittERLayer(
    private val width: Int,
    private val heads: Int,
) : AbstractBlock() {
    private fun linear(
        name: String,
        units: Int,
    ) = addChildBlock(name, Linear.builder().setUnits(units.toLong()).build())

    private val qkv = linear("qkv", 3 * width)
    private val attentionOutput = linear("attentionOutput", width)
    private val expand = linear("expand", 4 * width)
    private val contract = linear("contract", width)
    private val attentionNorm = addChildBlock("attentionNorm", LayerNorm.builder().axis(2).build())
    private val outputNorm = addChildBlock("outputNorm", LayerNorm.builder().axis(2).build())

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        for (child in listOf(qkv, attentionOutput, expand, attentionNorm, outputNorm)) {
            child.initialize(manager, dataType, inputShapes[0])
        }
        contract.initialize(manager, dataType, expand.getOutputShapes(arrayOf(inputShapes[0]))[0])
    }

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = arrayOf(inputs[0])

    fun encode(
        store: ParameterStore,
        tokens: NDArray,
        padding: NDArray?,
        training: Boolean,
    ): NDArray = forward(store, if (padding == null) NDList(tokens) else NDList(tokens, padding), training).head()

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val tokens = inputs.head()
        val batch = tokens.shape[0]
        val length = tokens.shape[1]
        val headWidth = (width / heads).toLong()

        fun run(
            block: AbstractBlock,
            value: NDArray,
        ) = block.forward(parameterStore, NDList(value), training).head()

        fun residual(
            value: NDArray,
            update: NDArray,
        ) = value.add(Dropout.dropout(update, 0.1f, training).head())

        val combined = run(qkv, tokens)

        fun component(offset: Int) =
            combined
                .get(":, :, ${offset * width}:${(offset + 1) * width}")
                .reshape(batch, length, heads.toLong(), headWidth)
                .swapAxes(1, 2)

        val logits = component(0).matMul(component(1).swapAxes(2, 3)).div(sqrt(headWidth.toDouble()))
        val masked = if (inputs.size == 2) logits.add(inputs[1]) else logits
        val attention = Dropout.dropout(masked.softmax(3), 0.1f, training).head()
        val attended = attention.matMul(component(2)).swapAxes(1, 2).reshape(batch, length, width.toLong())
        val state = run(attentionNorm, residual(tokens, run(attentionOutput, attended)))
        val feedForward = run(contract, Activation.gelu(run(expand, state)))
        return NDList(run(outputNorm, residual(state, feedForward)))
    }
}
