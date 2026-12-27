package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.Parameter
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.util.PairList
import kotlin.math.sqrt

/** Shared embedding lookup and batched scoring for knowledge graph triples. */
abstract class TripleScoringBlock(
    numEntities: Long,
    numRelations: Long,
    protected val dimension: Long,
    val higherIsBetter: Boolean,
    relationDimension: Long = dimension,
) : AbstractBlock() {
    private val headIndex = NDIndex(":, 0")
    private val relationIndex = NDIndex(":, 1")
    private val tailIndex = NDIndex(":, 2")
    protected val featureAxis = intArrayOf(1)

    init {
        require(numEntities > 0 && numRelations > 0 && dimension > 0 && relationDimension > 0)
    }

    private val weightInitializer = UniformInitializer(1f / sqrt(dimension.toDouble()).toFloat())

    protected val entities = weight("entities", numEntities, dimension)
    protected val relations = weight("relations", numRelations, relationDimension)

    protected fun weight(
        name: String,
        vararg dimensions: Long,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optInitializer(weightInitializer)
                .optShape(Shape(*dimensions))
                .build(),
        )

    final override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val outputs = NDList(inputs.size)
        for (input in inputs) {
            val parent = input.manager
            val output =
                parent.newSubManager().use { scope ->
                    val triples = input.reshape(tripleCount(input.shape), TRIPLE).also { it.attach(scope) }
                    val heads = triples.get(headIndex)
                    val relations = triples.get(relationIndex)
                    val tails = triples.get(tailIndex)
                    val entityTable = parameterStore.getValue(entities, input.device, training)
                    val relationTable = parameterStore.getValue(this.relations, input.device, training)
                    val head = entityTable.get(heads).also { it.attach(scope) }
                    val relation = relationTable.get(relations).also { it.attach(scope) }
                    val tail = entityTable.get(tails).also { it.attach(scope) }
                    score(parameterStore, training, head, relation, tail, heads, relations, tails).also { it.attach(parent) }
                }
            outputs.add(output)
        }
        return outputs
    }

    protected abstract fun score(
        parameterStore: ParameterStore,
        training: Boolean,
        head: NDArray,
        relation: NDArray,
        tail: NDArray,
        headIds: NDArray,
        relationIds: NDArray,
        tailIds: NDArray,
    ): NDArray

    internal open val sumRankingLoss: Boolean = false

    internal open val useBernoulliSampling: Boolean = false

    internal open fun optimizer(): Optimizer = Optimizer.sgd().setLearningRateTracker(Tracker.fixed(LEARNING_RATE)).build()

    internal open fun trainingLoss(
        pos: NDArray,
        neg: NDArray,
    ): NDArray? = null

    internal open fun trainingPenalty(): NDArray? = null

    protected fun logisticLoss(
        pos: NDArray,
        neg: NDArray,
    ): NDArray =
        pos.neg().use { negated ->
            Activation.softPlus(negated).use { positiveLoss ->
                Activation.softPlus(neg).use { negativeLoss ->
                    negativeLoss.sum(featureAxis).use { positiveLoss.add(it) }.use {
                        it.div(1 + neg.shape[1])
                    }
                }
            }
        }

    protected fun adam(): Optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(LEARNING_RATE)).build()

    final override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = Array(inputs.size) { Shape(tripleCount(inputs[it])) }

    private fun tripleCount(shape: Shape): Long {
        require(
            (shape.dimension() == 1 && shape.size() % TRIPLE == 0L) ||
                (shape.dimension() >= 2 && shape[shape.dimension() - 1] == TRIPLE),
        ) { "Expected flat triples or a final axis of length $TRIPLE, got $shape." }
        return shape.size() / TRIPLE
    }
}
