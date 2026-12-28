package jp.live.ugai.tugraph.train

import ai.djl.Device
import ai.djl.ndarray.NDArray
import ai.djl.training.optimizer.Optimizer

/** Adamax with the warmup and decoupled weight decay used by the HittER reference. */
internal class HittERAdamax(
    private val totalSteps: Int,
    private val peakLearningRate: Float,
) : Optimizer(Settings()) {
    private val firstMoments = HashMap<String, MutableMap<Device, NDArray>>()
    private val infinityNorms = HashMap<String, MutableMap<Device, NDArray>>()

    override fun update(
        name: String,
        weight: NDArray,
        grad: NDArray,
    ) {
        val progress = (updateCount(name) - 1).coerceAtLeast(0).toFloat() / totalSteps
        val rate = peakLearningRate * if (progress < 0.1f) progress / 0.1f else ((1f - progress) / 0.9f).coerceAtLeast(0f)
        val first = withDefaultState(firstMoments, name, weight.device) { weight.manager.zeros(weight.shape, weight.dataType) }
        val infinity = withDefaultState(infinityNorms, name, weight.device) { weight.manager.zeros(weight.shape, weight.dataType) }
        grad.manager.newSubManager().use { scope ->
            scope.tempAttachAll(grad, weight, first, infinity)
            val norm = grad.square().sum().sqrt()
            val clipped = grad.div(norm.add(1e-6f).maximum(1f))
            first.muli(0.9f).addi(clipped.mul(0.1f))
            infinity.muli(0.999f)
            infinity.maximum(clipped.abs().add(1e-6f)).copyTo(infinity)
            val direction = first.div(infinity.add(1e-6f)).add(weight.mul(0.01f))
            weight.subi(direction.mul(rate))
        }
    }

    private class Settings : OptimizerBuilder<Settings>() {
        override fun self(): Settings = this
    }
}
