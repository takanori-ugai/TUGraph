package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.convolutional.Conv2d
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.BatchNorm
import ai.djl.nn.norm.Dropout
import ai.djl.training.ParameterStore
import ai.djl.util.PairList

/** ConvE encodes the head and relation with a two-dimensional convolution. */
class ConvE(
    private val numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    private val gridHeight: Long = 10,
    private val filters: Long = 16,
    private val dropout: Float = 0.2f,
    private val featureDropout: Float = dropout,
    private val hiddenDropout: Float = 0.3f,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = true) {
    init {
        require(gridHeight >= 2 && dimension % gridHeight == 0L && dimension / gridHeight >= 3)
        require(filters > 0 && dropout in 0f..<1f && featureDropout in 0f..<1f && hiddenDropout in 0f..<1f)
    }

    private val gridWidth = dimension / gridHeight
    private val featureHeight = 2 * gridHeight - 2
    private val featureWidth = gridWidth - 2
    private val featureCount = filters * featureHeight * featureWidth
    private val kernel = weight("kernel", filters, 1, 3, 3)
    private val projection = weight("projection", dimension, featureCount)
    private val inputNorm = addChildBlock("inputNorm", BatchNorm.builder().build())
    private val featureNorm = addChildBlock("featureNorm", BatchNorm.builder().build())
    private val hiddenNorm = addChildBlock("hiddenNorm", BatchNorm.builder().build())

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        inputNorm.initialize(manager, dataType, Shape(1, 1, 2 * gridHeight, gridWidth))
        featureNorm.initialize(manager, dataType, Shape(1, filters, featureHeight, featureWidth))
        hiddenNorm.initialize(manager, dataType, Shape(1, dimension))
    }

    override fun optimizer() = adam()

    override fun trainingLoss(
        pos: NDArray,
        neg: NDArray,
    ): NDArray = logisticLoss(pos, neg)

    override fun score(
        parameterStore: ParameterStore,
        training: Boolean,
        head: NDArray,
        relation: NDArray,
        tail: NDArray,
        headIds: NDArray,
        relationIds: NDArray,
        tailIds: NDArray,
    ): NDArray {
        val encoded =
            if (training || head.shape[0] < 2) {
                encode(parameterStore, training, head, relation)
            } else {
                encodeDistinctQueries(parameterStore, head, relation, headIds, relationIds)
            }
        return encoded.mul(tail).sum(featureAxis)
    }

    private fun encodeDistinctQueries(
        store: ParameterStore,
        head: NDArray,
        relation: NDArray,
        headIds: NDArray,
        relationIds: NDArray,
    ): NDArray {
        val heads = headIds.toLongArray()
        val relations = relationIds.toLongArray()
        val rows = LinkedHashMap<Pair<Long, Long>, Int>()
        val unique = ArrayList<Long>()
        val inverse = LongArray(heads.size)
        for (row in heads.indices) {
            inverse[row] =
                rows
                    .getOrPut(heads[row] to relations[row]) {
                        unique.add(row.toLong())
                        unique.lastIndex
                    }.toLong()
        }
        if (unique.size == heads.size) {
            return encode(store, false, head, relation)
        }

        val manager = head.manager
        val selected = manager.create(unique.toLongArray())
        val restoreOrder = manager.create(inverse)
        val features = encode(store, false, head.get(selected), relation.get(selected))
        return features.get(restoreOrder)
    }

    private fun encode(
        store: ParameterStore,
        training: Boolean,
        head: NDArray,
        relation: NDArray,
    ): NDArray {
        val batch = head.shape[0]
        val headGrid = head.reshape(batch, 1, gridHeight, gridWidth)
        val relationGrid = relation.reshape(batch, 1, gridHeight, gridWidth)
        val grid = headGrid.concat(relationGrid, 2)
        val input = normalize(inputNorm, store, grid, training)
        val droppedInput = Dropout.dropout(input, dropout, training).singletonOrThrow()
        val kernelWeights = store.getValue(kernel, head.device, training)
        val featureMaps = Conv2d.conv2d(droppedInput, kernelWeights).singletonOrThrow()
        val normalizedFeatures = normalize(featureNorm, store, featureMaps, training)
        val features = Dropout.dropout(Activation.relu(normalizedFeatures), featureDropout, training).singletonOrThrow()
        val projectionWeights = store.getValue(projection, head.device, training)
        val projected = Linear.linear(features.reshape(batch, featureCount), projectionWeights).singletonOrThrow()
        val hidden = Dropout.dropout(projected, hiddenDropout, training).singletonOrThrow()
        // BatchNorm uses running statistics when only one hidden vector is available.
        return Activation.relu(normalize(hiddenNorm, store, hidden, training && batch > 1))
    }

    internal fun allTailScoringBlock(): AbstractBlock = AllTailScoringBlock()

    private inner class AllTailScoringBlock : AbstractBlock() {
        private val scorer = addChildBlock("convE", this@ConvE)

        override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> {
            val queries = inputs.single()
            require(queries.dimension() == 2 && queries[1] == 2L) { "Expected (head, relation) queries, got $queries." }
            return arrayOf(Shape(queries[0], numEntities))
        }

        override fun initializeChildBlocks(
            manager: NDManager,
            dataType: DataType,
            vararg inputShapes: Shape,
        ) {
            scorer.initialize(manager, dataType, Shape(inputShapes.single()[0], TRIPLE))
        }

        override fun forwardInternal(
            parameterStore: ParameterStore,
            inputs: NDList,
            training: Boolean,
            params: PairList<String, Any>?,
        ): NDList {
            val queries = inputs.singletonOrThrow()
            val parent = queries.manager
            return parent.newSubManager().use { scope ->
                val headIds = queries.get(NDIndex(":, 0")).also { it.attach(scope) }
                val relationIds = queries.get(NDIndex(":, 1")).also { it.attach(scope) }
                val entityTable = parameterStore.getValue(entities, queries.device, training)
                val relationTable = parameterStore.getValue(relations, queries.device, training)
                val heads = entityTable.get(headIds).also { it.attach(scope) }
                val relations = relationTable.get(relationIds).also { it.attach(scope) }
                val encoded = encode(parameterStore, training, heads, relations)
                val candidates = entityTable.transpose().also { it.attach(scope) }
                NDList(encoded.matMul(candidates).also { it.attach(parent) })
            }
        }
    }

    private fun normalize(
        block: BatchNorm,
        store: ParameterStore,
        array: NDArray,
        training: Boolean,
    ): NDArray = block.forward(store, NDList(array), training).singletonOrThrow()
}
