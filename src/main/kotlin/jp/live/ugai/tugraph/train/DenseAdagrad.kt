package jp.live.ugai.tugraph.train

import ai.djl.Device
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.types.DataType
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.ParameterTracker
import ai.djl.training.tracker.Tracker
import java.util.concurrent.ConcurrentHashMap

/**
 * Dense Adagrad optimizer implementation that avoids sparse gradient conversion.
 *
 * This is useful when gradients are already dense or when sparse conversion would add overhead.
 *
 * @param learningRateTracker Tracker that provides per-parameter learning rates.
 * @param epsilon Numerical stability term added to the denominator.
 * @param builder Optimizer builder used to configure base optimizer settings.
 * @param epsilonInsideSqrt Places epsilon inside the square root, as in Downhill's AdaGrad.
 */
class DenseAdagrad(
    private val learningRateTracker: ParameterTracker,
    private val epsilon: Float,
    builder: Optimizer.OptimizerBuilder<*>,
    private val epsilonInsideSqrt: Boolean,
) : Optimizer(builder) {
    constructor(
        learningRateTracker: ParameterTracker,
        epsilon: Float,
        builder: Optimizer.OptimizerBuilder<*>,
    ) : this(learningRateTracker, epsilon, builder, false)

    private val history: MutableMap<String, MutableMap<Device, NDArray>> = ConcurrentHashMap()

    /**
     * Updates the given parameter `weight` in-place using the Dense Adagrad optimizer with the provided `grad`.
     *
     * The method:
     * - Validates the computed learning rate and configured weight decay and throws IllegalStateException if
     *   either is NaN or infinite.
     * - Optionally rescales and clips `grad`, and optionally adds a weight-decay term before applying updates.
     * - Updates the optimizer's per-parameter, per-device accumulated squared-gradient state.
     * - Computes the denominator as sqrt(accumulated_state) + epsilon and applies the Adagrad update:
     *   weight -= (lr * processedGrad) / denom.
     *
     * @param name Identifier for the parameter; used to read and update the optimizer state for this parameter and device.
     * @param weight The parameter NDArray to update in-place.
     * @param grad The gradient NDArray for the parameter.
     * @throws IllegalStateException if the learning rate or weight decay is NaN or infinite.
     */
    override fun update(
        name: String,
        weight: NDArray,
        grad: NDArray,
    ) {
        val count = updateCount(name)
        val lr = learningRateTracker.getNewValue(name, count)
        val wd = weightDecay
        check(!(lr.isNaN() || wd.isNaN() || lr.isInfinite() || wd.isInfinite())) {
            "learning rate or weight decay is nan or infinite"
        }

        grad.manager.newSubManager().use { tempManager ->
            val workType =
                if (weight.dataType == DataType.FLOAT16 || weight.dataType == DataType.BFLOAT16) {
                    DataType.FLOAT32
                } else {
                    weight.dataType
                }
            var gradWork =
                if (grad.dataType == workType) grad else grad.toType(workType, false).also { it.attach(tempManager) }
            if (rescaleGrad != 1.0f) {
                gradWork = gradWork.mul(rescaleGrad).also { it.attach(tempManager) }
            }
            if (clipGrad > 0f) {
                gradWork = gradWork.clip(-clipGrad, clipGrad).also { it.attach(tempManager) }
            }
            if (wd != 0f) {
                val weightWork =
                    if (weight.dataType == workType) weight else weight.toType(workType, false).also { it.attach(tempManager) }
                val wdTerm = weightWork.mul(wd).also { it.attach(tempManager) }
                gradWork = gradWork.add(wdTerm).also { it.attach(tempManager) }
            }

            val state =
                withDefaultState(history, name, weight.device) {
                    weight.manager.zeros(weight.shape, workType, weight.device)
                }
            applyAdagradStep(weight, gradWork, state, lr, epsilon, epsilonInsideSqrt)
        }
    }

    class Builder : Optimizer.OptimizerBuilder<Builder>() {
        private var learningRateTracker: ParameterTracker = Tracker.fixed(0.001f)
        private var epsilon: Float = 1.0e-8f
        private var epsilonInsideSqrt: Boolean = false

        /**
         * Sets the tracker used to obtain per-parameter learning rates.
         *
         * @param tracker The ParameterTracker to use for learning rate scheduling.
         * @return This Builder instance.
         */
        fun optLearningRateTracker(tracker: ParameterTracker): Builder {
            this.learningRateTracker = tracker
            return this
        }

        /**
         * Sets the epsilon used for numerical stability in denominator computations.
         *
         * @param value The epsilon value added to the denominator to avoid division by zero.
         * @return This Builder.
         */
        fun optEpsilon(value: Float): Builder {
            this.epsilon = value
            return this
        }

        internal fun optEpsilonInsideSqrt(): Builder {
            epsilonInsideSqrt = true
            return this
        }

        /**
         * Provide the current builder instance for method chaining.
         *
         * @return This builder instance.
         */
        override fun self(): Builder = this

        /**
         * Create a DenseAdagrad optimizer configured with the builder's current settings.
         *
         * @return A new DenseAdagrad instance configured with the builder's learningRateTracker and epsilon.
         */
        fun build(): DenseAdagrad = DenseAdagrad(learningRateTracker, epsilon, this, epsilonInsideSqrt)
    }

    companion object {
        /**
         * Create a new Builder for configuring and constructing a DenseAdagrad optimizer.
         *
         * @return A new Builder instance.
         */
        fun builder(): Builder = Builder()
    }
}

internal fun applyAdagradStep(
    weight: NDArray,
    gradWork: NDArray,
    state: NDArray,
    lr: Float,
    epsilon: Float,
    epsilonInsideSqrt: Boolean = false,
) {
    gradWork.mul(gradWork).use { gradSq ->
        state.addi(gradSq)
    }
    val denominator =
        if (epsilonInsideSqrt) {
            state.add(epsilon).use { it.sqrt() }
        } else {
            state.sqrt().use { it.add(epsilon) }
        }
    denominator.use { denom ->
        gradWork.mul(lr).use { scaled ->
            scaled.div(denom).use { update ->
                weight.subi(update)
            }
        }
    }
}
