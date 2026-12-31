package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Parameter
import ai.djl.nn.norm.BatchNorm
import ai.djl.nn.norm.Dropout
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import ai.djl.util.PairList
import kotlin.math.sqrt

/** Scores all candidate tails for a batch of (head, relation) queries, including inverse relations. */
class TuckER(
    private val numEntities: Long,
    numRelations: Long,
    private val entityDimension: Long = 200,
    private val relationDimension: Long = 200,
    private val inputDropout: Float = 0.2f,
    private val relationDropout: Float = 0.2f,
    private val outputDropout: Float = 0.3f,
) : AbstractBlock() {
    init {
        require(numEntities > 0 && numRelations > 0 && entityDimension > 0 && relationDimension > 0)
        require(listOf(inputDropout, relationDropout, outputDropout).all { it >= 0f && it < 1f })
    }

    private val entities = embedding("entities", numEntities, entityDimension)
    private val relations = embedding("relations", Math.multiplyExact(numRelations, 2L), relationDimension)
    private val core =
        addParameter(
            Parameter
                .builder()
                .setName("core")
                .setType(Parameter.Type.WEIGHT)
                .optShape(Shape(relationDimension, entityDimension, entityDimension))
                .optInitializer(UniformInitializer(1f))
                .build(),
        )
    private val inputNorm = addChildBlock("inputNorm", BatchNorm.builder().build())
    private val outputNorm = addChildBlock("outputNorm", BatchNorm.builder().build())

    private fun embedding(
        name: String,
        rows: Long,
        dimension: Long,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(Shape(rows, dimension))
                .optInitializer(UniformInitializer(sqrt(6.0 / (rows + dimension)).toFloat()))
                .build(),
        )

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        inputNorm.initialize(manager, dataType, Shape(1, entityDimension))
        outputNorm.initialize(manager, dataType, Shape(1, entityDimension))
    }

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> {
        val queries = inputs.single()
        require(queries.dimension() == 2 && queries[1] == 2L) { "Expected (head, relation) queries, got $queries." }
        return arrayOf(Shape(queries[0], numEntities))
    }

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        require(inputs.size == 1 || inputs.size == 3) { "Expected queries with optional relation IDs and per-query offsets." }
        val query = inputs.head()
        getOutputShapes(arrayOf(query.shape))
        val batch = query.shape[0]
        val parent = query.manager
        return parent.newSubManager().use { scope ->
            val entityTable = parameterStore.getValue(entities, query.device, training)
            val relationTable = parameterStore.getValue(relations, query.device, training)
            val headIds = query.get(NDIndex(":, 0")).also { it.attach(scope) }
            val relationIds = if (inputs.size == 3) inputs[1] else query.get(NDIndex(":, 1")).also { it.attach(scope) }
            val head = entityTable.get(headIds).also { it.attach(scope) }
            val relation = relationTable.get(relationIds).also { it.attach(scope) }
            val weights = parameterStore.getValue(core, query.device, training)
            val flattened = weights.reshape(relationDimension, entityDimension * entityDimension).also { it.attach(scope) }
            val contracted = relation.matMul(flattened)
            // Expand before dropout so that queries sharing a relation still get independent masks.
            val perQuery = if (inputs.size == 3) contracted.get(inputs[2]) else contracted
            val matrices = perQuery.reshape(batch, entityDimension, entityDimension)
            val normalizedHead = inputNorm.forward(parameterStore, NDList(head), training && batch > 1).head()
            val input = drop(normalizedHead, inputDropout, training).reshape(batch, 1, entityDimension)
            val transformed = input.batchMatMul(drop(matrices, relationDropout, training)).reshape(batch, entityDimension)
            val normalizedOutput = outputNorm.forward(parameterStore, NDList(transformed), training && batch > 1).head()
            val candidates = entityTable.transpose().also { it.attach(scope) }
            NDList(drop(normalizedOutput, outputDropout, training).matMul(candidates).also { it.attach(parent) })
        }
    }

    private fun drop(
        array: NDArray,
        rate: Float,
        training: Boolean,
    ): NDArray = Dropout.dropout(array, rate, training).singletonOrThrow()
}
