package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.Initializer
import ai.djl.training.initializer.UniformInitializer
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.util.PairList
import jp.live.ugai.tugraph.train.distanceNegativeSamplingLoss
import kotlin.math.sqrt

/** Linear regression embeddings with distinct relation slopes for head and tail. */
class LineaRE(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    internal val numNegatives: Int = 128,
    internal val batchSize: Int = 128,
    private val margin: Float = 15f,
    private val temperature: Float = 1f,
    private val beta: Float = 1.25f,
    private val regularization: Float = 0.01f,
    private val learningRate: Float = 0.001f,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = false) {
    init {
        require(numNegatives > 0 && batchSize > 0)
        require(margin.isFinite() && margin > 0f)
        require(temperature.isFinite() && temperature > 0f)
        require(beta.isFinite() && beta > 0f)
        require(regularization.isFinite() && regularization >= 0f)
        require(learningRate.isFinite() && learningRate > 0f)
    }

    internal var reuseDirectionalScores = false

    private val headSlopes = weight("headSlopes", numRelations, dimension).also { it.initializer = Initializer.ZEROS }
    private val tailSlopes = weight("tailSlopes", numRelations, dimension).also { it.initializer = Initializer.ZEROS }

    init {
        entities.initializer = UniformInitializer(sqrt(6.0 / (numEntities.toDouble() + dimension)).toFloat())
        relations.initializer = UniformInitializer(sqrt(6.0 / (numRelations.toDouble() + dimension)).toFloat())
    }

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        if (!reuseDirectionalScores || !training || inputs.size != 3 || inputs[0].shape.dimension() != 1) {
            return super.forwardInternal(parameterStore, inputs, training, params)
        }
        val relationIds = inputs[0]
        val parent = relationIds.manager
        return parent.newSubManager().use { scope ->
            val device = relationIds.device
            val table = parameterStore.getValue(entities, device, true)
            val head = table.get(inputs[1]).also { it.attach(scope) }
            val tail = table.get(inputs[2]).also { it.attach(scope) }
            val headSlope = parameterStore.getValue(headSlopes, device, true).get(relationIds).also { it.attach(scope) }
            val tailSlope = parameterStore.getValue(tailSlopes, device, true).get(relationIds).also { it.attach(scope) }
            val bias = parameterStore.getValue(relations, device, true).get(relationIds).also { it.attach(scope) }
            val distances =
                head
                    .mul(headSlope.expandDims(1))
                    .add(bias.expandDims(1))
                    .sub(tail.mul(tailSlope.expandDims(1)))
                    .abs()
                    .sum(intArrayOf(2))
            NDList(distances.get(":, 0"), distances.get(":, 1:").reshape(-1)).also { it.attach(parent) }
        }
    }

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
        val manager = relation.manager
        val headSlope = parameterStore.getValue(headSlopes, relation.device, training).get(relationIds).also { it.attach(manager) }
        val tailSlope = parameterStore.getValue(tailSlopes, relation.device, training).get(relationIds).also { it.attach(manager) }
        return head
            .mul(headSlope)
            .add(relation)
            .sub(tail.mul(tailSlope))
            .abs()
            .sum(featureAxis)
    }

    override fun optimizer(): Optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(learningRate)).build()

    override fun trainingLoss(
        pos: NDArray,
        neg: NDArray,
    ): NDArray = distanceNegativeSamplingLoss(margin, temperature, pos, neg, beta)

    override fun trainingPenalty(): NDArray =
        entities.array.square().use { squares ->
            squares.sum().use { norm -> norm.mul(regularization / entities.array.shape[0]) }
        }

    internal fun clearGradients() {
        getParameters().values().forEach { parameter -> parameter.array.gradient.use { it.muli(0f) } }
    }
}
