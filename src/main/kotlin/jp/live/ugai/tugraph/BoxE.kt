package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.nn.Activation
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.distanceNegativeSamplingLoss
import kotlin.math.sqrt

/** BoxE for binary relations, with a separate box for each argument position. */
class BoxE(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    private val margin: Float = 6f,
    private val adversarialTemperature: Float = 0f,
    val numNegatives: Int = 16,
    private val distanceOrder: Int = 2,
    val batchSize: Int = 128,
    private val learningRate: Float = 0.001f,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = false) {
    private val bumps = weight("bumps", numEntities, dimension)
    private val tailCenter = weight("tailCenter", numRelations, dimension)
    private val headShape = weight("headShape", numRelations, dimension)
    private val tailShape = weight("tailShape", numRelations, dimension)
    private val headScale = weight("headScale", numRelations, 1)
    private val tailScale = weight("tailScale", numRelations, 1)

    init {
        require(margin.isFinite() && margin > 0f)
        require(adversarialTemperature.isFinite() && adversarialTemperature >= 0f)
        require(numNegatives > 0 && batchSize > 0)
        require(distanceOrder == 1 || distanceOrder == 2)
        require(learningRate.isFinite() && learningRate > 0f)
        val initializer = UniformInitializer(0.5f / sqrt(dimension.toFloat()))
        for (parameter in listOf(entities, relations, bumps, tailCenter, headShape, tailShape)) {
            parameter.initializer = initializer
        }
        headScale.initializer = UniformInitializer(1f)
        tailScale.initializer = UniformInitializer(1f)
    }

    override fun optimizer(): Optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(learningRate)).build()

    override fun trainingLoss(
        pos: NDArray,
        neg: NDArray,
    ): NDArray = distanceNegativeSamplingLoss(margin, adversarialTemperature, pos, neg)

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
        val scope = head.manager
        val device = head.device
        val bumpTable = parameterStore.getValue(bumps, device, training)
        val headBump = bumpTable.get(headIds).also { it.attach(scope) }
        val tailBump = bumpTable.get(tailIds).also { it.attach(scope) }
        val headPoint = Activation.tanh(head.add(tailBump))
        val tailPoint = Activation.tanh(tail.add(headBump))
        val tailBase = parameterStore.getValue(tailCenter, device, training).get(relationIds).also { it.attach(scope) }
        val headShapes = parameterStore.getValue(headShape, device, training).get(relationIds).also { it.attach(scope) }
        val tailShapes = parameterStore.getValue(tailShape, device, training).get(relationIds).also { it.attach(scope) }
        val headScales = parameterStore.getValue(headScale, device, training).get(relationIds).also { it.attach(scope) }
        val tailScales = parameterStore.getValue(tailScale, device, training).get(relationIds).also { it.attach(scope) }
        return distance(headPoint, relation, headShapes, headScales).add(distance(tailPoint, tailBase, tailShapes, tailScales))
    }

    private fun distance(
        point: NDArray,
        base: NDArray,
        shape: NDArray,
        scale: NDArray,
    ): NDArray {
        // Normalize the shape to unit geometric mean, then learn its overall size separately.
        val logShape = shape.abs().maximum(1e-8f).log()
        val normalized = logShape.sub(logShape.mean(featureAxis, true)).exp()
        val extent = normalized.mul(Activation.elu(scale, 1f).add(1f)).mul(0.5f)
        val lower = Activation.tanh(base.sub(extent))
        val upper = Activation.tanh(base.add(extent))
        val halfWidth = upper.sub(lower).mul(0.5f)
        val width = halfWidth.mul(2f).add(1f)
        val offset = point.sub(lower.add(halfWidth)).abs()
        // Add the difference between the outside and inside slopes beyond the boundary.
        val outside = Activation.relu(offset.sub(halfWidth))
        val slopeChange = width.sub(width.pow(-1))
        return offset.div(width).add(outside.mul(slopeChange)).norm(distanceOrder, featureAxis, false)
    }
}
