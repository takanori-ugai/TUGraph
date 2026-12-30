package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Parameter
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.NormalInitializer
import ai.djl.util.PairList

/** Which member of a triple is predicted against the complete vocabulary. */
enum class RescalTarget(
    internal val column: Int,
) {
    HEAD(0),
    RELATION(1),
    TAIL(2),
}

/** Regularization of the entity vectors and rank-scaled relation matrix. */
enum class RescalRegularizer { F2, N3 }

/** RESCAL with a shared entity table and one full bilinear matrix per relation. */
class Rescal(
    private val numEntities: Long,
    private val numRelations: Long,
    private val rank: Long = 100,
    initSize: Float = 0.001f,
    private val trainingTargets: Set<RescalTarget> = emptySet(),
    private val regularization: Float = 0f,
    private val regularizer: RescalRegularizer = RescalRegularizer.N3,
) : AbstractBlock() {
    init {
        require(numEntities > 0 && numRelations > 0 && rank > 0)
        require(initSize.isFinite() && initSize > 0f)
        require(regularization.isFinite() && regularization >= 0f)
    }

    private val relationWidth = Math.multiplyExact(rank, rank)
    private val entities = table("entities", Shape(numEntities, rank), initSize)
    private val relations = table("relations", Shape(numRelations, relationWidth), initSize)

    private fun table(
        name: String,
        shape: Shape,
        initSize: Float,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(shape)
                .optInitializer(NormalInitializer(initSize))
                .build(),
        )

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> {
        val shape = inputs.single()
        require(shape.dimension() == 2 && shape[1] == TRIPLE) { "Expected a batch of triples, got $shape." }
        val outputs =
            if (trainingTargets.isEmpty()) {
                listOf(Shape(shape[0], 1))
            } else {
                trainingTargets.map { Shape(shape[0], if (it == RescalTarget.RELATION) numRelations else numEntities) }
            }
        return (if (regularization > 0f) outputs + Shape() else outputs).toTypedArray()
    }

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList = score(parameterStore, inputs.singletonOrThrow(), training, trainingTargets, regularization)

    /** One score per candidate for each query row, in candidate ID order. */
    internal fun candidates(
        store: ParameterStore,
        triples: NDArray,
        target: RescalTarget,
    ): NDArray = score(store, triples, false, setOf(target), 0f).singletonOrThrow()

    private fun score(
        store: ParameterStore,
        triples: NDArray,
        training: Boolean,
        targets: Set<RescalTarget>,
        penalty: Float,
    ): NDList {
        val entityTable = store.getValue(entities, triples.device, training)
        val relationTable = store.getValue(relations, triples.device, training)
        return scoreTables(triples, entityTable, relationTable, targets, penalty)
    }

    /** The relation IDs in [triples] address the compact batch relation table. */
    internal fun trainingScores(
        triples: NDArray,
        entityTable: NDArray,
        relationTable: NDArray,
    ): NDList = scoreTables(triples, entityTable, relationTable, trainingTargets, regularization)

    private fun scoreTables(
        triples: NDArray,
        entityTable: NDArray,
        relationTable: NDArray,
        targets: Set<RescalTarget>,
        penalty: Float,
    ): NDList {
        val shape = triples.shape
        require(shape.dimension() == 2 && shape[1] == TRIPLE) { "Expected a batch of triples, got $shape." }
        val batch = shape[0]
        val parent = triples.manager
        return parent.newSubManager().use { scope ->
            scope.tempAttachAll(triples)
            val head = entityTable.get(triples.get(NDIndex(":, 0"))).also { it.attach(scope) }
            val tail = entityTable.get(triples.get(NDIndex(":, 2"))).also { it.attach(scope) }
            val relation = relationTable.get(triples.get(NDIndex(":, 1"))).also { it.attach(scope) }.reshape(batch, rank, rank)
            val headRow = head.reshape(batch, 1, rank)
            val tailColumn = tail.reshape(batch, rank, 1)
            val output = NDList()
            if (targets.isEmpty()) {
                output.add(headRow.batchMatMul(relation).batchMatMul(tailColumn).reshape(batch, 1))
            }
            for (target in targets) {
                val values =
                    when (target) {
                        RescalTarget.HEAD -> {
                            relation
                                .batchMatMul(tailColumn)
                                .reshape(batch, rank)
                                .matMul(entityTable.transpose().also { it.attach(scope) })
                        }

                        RescalTarget.TAIL -> {
                            headRow
                                .batchMatMul(relation)
                                .reshape(batch, rank)
                                .matMul(entityTable.transpose().also { it.attach(scope) })
                        }

                        RescalTarget.RELATION -> {
                            head
                                .reshape(batch, rank, 1)
                                .batchMatMul(tail.reshape(batch, 1, rank))
                                .reshape(batch, relationWidth)
                                .matMul(relationTable.transpose().also { it.attach(scope) })
                        }
                    }
                output.add(values)
            }
            if (penalty > 0f) {
                val power = if (regularizer == RescalRegularizer.N3) 3 else 2
                val scaled = relation.div(Math.cbrt(rank.toDouble()).toFloat())
                val norm =
                    head
                        .abs()
                        .pow(power)
                        .sum()
                        .add(scaled.abs().pow(power).sum())
                        .add(tail.abs().pow(power).sum())
                output.add(norm.mul(penalty / batch))
            }
            output.also { it.attach(parent) }
        }
    }
}
