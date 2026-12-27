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
    private val detachReplacements: Boolean,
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

    // Adamax clips each parameter separately, so keep [MASK] outside the vocabulary table.
    private val entities = table("entities", numEntities)
    private val maskEntity = table("maskEntity", 1)
    private val relations = table("relations", 2 * numRelations)
    private val localCls = table("localCls", 1)
    private val globalCls = table("globalCls", 1)
    private val pairTypes = table("pairTypes", 3)
    private val contextTypes = table("contextTypes", 3)
    private val entityEncoder = List(entityLayers) { addChildBlock("entity$it", HittERLayer(width, heads)) }
    private val contextEncoder = List(contextLayers) { addChildBlock("context$it", HittERLayer(width, heads, upper = true)) }
    private val pairInputNorm =
        addChildBlock(
            "pairInputNorm",
            LayerNorm
                .builder()
                .axis(2)
                .optEpsilon(1e-12f)
                .build(),
        )
    private val contextInputNorm =
        addChildBlock(
            "contextInputNorm",
            LayerNorm
                .builder()
                .axis(2)
                .optEpsilon(1e-12f)
                .build(),
        )

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val shape = Shape(1, 3, width.toLong())
        for (layer in entityEncoder + contextEncoder) layer.initialize(manager, dataType, shape)
        pairInputNorm.initialize(manager, dataType, shape)
        contextInputNorm.initialize(manager, dataType, shape)
    }

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> {
        val batch = inputs.getOrElse(2) { inputs[0] }[0]
        val scores = Shape(batch, numEntities)
        val selected = inputs.getOrNull(5) ?: return arrayOf(scores)
        val auxiliary = if (selected.dimension() == 1) Shape(batch) else Shape(selected[0], numEntities)
        return arrayOf(scores, auxiliary)
    }

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val (entityIds, relationIds, present, pairOrder, replacements) = inputs
        val owner = entityIds.manager
        val device = entityIds.device
        val batch = present.shape[0]
        val pairs = present.shape[1]
        val activePairs = entityIds.size()
        val dim = width.toLong()
        return owner.newSubManager().use { scope ->
            scope.tempAttachAll(inputs)

            fun weights(parameter: Parameter) = parameterStore.getValue(parameter, device, training)

            val entityTable = weights(entities).get(":, :").also { it.attach(scope) }
            val entityInputs = entityTable.concat(weights(maskEntity), 0)
            val lookedUp = entityInputs.get(entityIds.reshape(-1))
            val entityTokens =
                if (training && detachReplacements) {
                    val replaced = replacements.reshape(-1, 1)
                    lookedUp.mul(replaced.neg().add(1f)).add(lookedUp.stopGradient().mul(replaced))
                } else {
                    lookedUp
                }
            val relationTokens = weights(relations).get(relationIds.reshape(-1)).also { it.attach(scope) }
            val clsWeights = weights(localCls).get(":, :").also { it.attach(scope) }
            val cls = clsWeights.reshape(1, 1, dim).broadcast(Shape(activePairs, 1, dim))
            val lowerTypes = weights(pairTypes).get(":, :").also { it.attach(scope) }
            val tokens = cls.concat(entityTokens.expandDims(1), 1).concat(relationTokens.expandDims(1), 1).add(lowerTypes)
            val pairInput = Dropout.dropout(tokens, 0.6f, training).head()
            var lower = pairInputNorm.forward(parameterStore, NDList(pairInput), training).head()
            for (layer in entityEncoder) lower = layer.encode(parameterStore, lower, null, training)

            val pairsEncoded = lower.get(":, 0, :").get(pairOrder).reshape(batch, pairs, dim)
            val globalWeights = weights(globalCls).get(":, :").also { it.attach(scope) }
            val global = globalWeights.reshape(1, 1, dim).broadcast(Shape(batch, 1, dim))
            val typeIds = scope.create(LongArray(pairs.toInt() + 1) { index -> minOf(index, 2).toLong() })
            val upperTypes = weights(contextTypes).get(typeIds).also { it.attach(scope) }
            val padding =
                scope
                    .ones(Shape(batch, 1))
                    .concat(present, 1)
                    .sub(1f)
                    .mul(1e9f)
                    .reshape(batch, 1, 1, pairs + 1)
            val contextInput = Dropout.dropout(global.concat(pairsEncoded, 1).add(upperTypes), 0.1f, training).head()
            var context = contextInputNorm.forward(parameterStore, NDList(contextInput), training).head()
            for (layer in contextEncoder) context = layer.encode(parameterStore, context, padding, training)

            val query = context.get(":, 0, :")
            val recovery =
                if (training && inputs.size == 6) {
                    val candidates = Dropout.dropout(entityTable, 0.6f, true).head().transpose()
                    context
                        .get(":, 1, :")
                        .get(inputs[5].reshape(-1))
                        .matMul(candidates)
                        .also { it.attach(owner) }
                } else {
                    null
                }
            val candidates = Dropout.dropout(entityTable, 0.6f, training).head().transpose()
            val link = query.matMul(candidates).also { it.attach(owner) }
            if (!training && inputs.size == 6) {
                val targets = entityTable.get(inputs[5]).also { it.attach(scope) }
                val trueScores = query.mul(targets).sum(intArrayOf(1)).also { it.attach(owner) }
                NDList(link, trueScores)
            } else if (recovery != null) {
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
    private val upper: Boolean = false,
) : AbstractBlock() {
    private fun linear(
        name: String,
        units: Int,
    ) = addChildBlock(name, Linear.builder().setUnits(units.toLong()).build()).also {
        it.setInitializer(NormalInitializer(0.02f), Parameter.Type.WEIGHT)
    }

    // Independent projections also retain independent gradient clipping.
    private val query = linear("query", width)
    private val key = linear("key", width)
    private val value = linear("value", width)
    private val attentionOutput = linear("attentionOutput", width)
    private val expand = linear("expand", 4 * width)
    private val contract = linear("contract", width)
    private val attentionNorm =
        addChildBlock(
            "attentionNorm",
            LayerNorm
                .builder()
                .axis(2)
                .optEpsilon(if (upper) 1e-5f else 1e-12f)
                .build(),
        )
    private val outputNorm =
        addChildBlock(
            "outputNorm",
            LayerNorm
                .builder()
                .axis(2)
                .optEpsilon(if (upper) 1e-5f else 1e-12f)
                .build(),
        )

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        for (child in listOf(query, key, value, attentionOutput, expand, attentionNorm, outputNorm)) {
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

        fun project(block: AbstractBlock) =
            run(block, tokens)
                .reshape(batch, length, heads.toLong(), headWidth)
                .swapAxes(1, 2)

        val logits = project(query).matMul(project(key).swapAxes(2, 3)).div(sqrt(headWidth.toDouble()))
        val masked = if (inputs.size == 2) logits.add(inputs[1]) else logits
        val attention = Dropout.dropout(masked.softmax(3), 0.1f, training).head()
        val attended = attention.matMul(project(value)).swapAxes(1, 2).reshape(batch, length, width.toLong())
        val state = run(attentionNorm, residual(tokens, run(attentionOutput, attended)))
        val expanded = Activation.gelu(run(expand, state))
        val intermediate =
            if (upper) {
                Dropout.dropout(expanded, 0.1f, training).head()
            } else {
                expanded
            }
        val feedForward = run(contract, intermediate)
        return NDList(run(outputNorm, residual(state, feedForward)))
    }
}
