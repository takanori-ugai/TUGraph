package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.nn.Activation
import ai.djl.training.ParameterStore
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.DenseAdagrad

/** HolE scores the circular cross-correlation of head and tail embeddings. */
class HolE(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    private val margin: Float = 0.2f,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = true) {
    init {
        require(margin > 0f && margin < 1f)
    }

    internal fun boundEntities() {
        val embedding = entities.array
        embedding.norm(featureAxis, true).use { norm ->
            norm.maximum(1f).use { embedding.divi(it) }
        }
    }

    override fun optimizer(): Optimizer = DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(LEARNING_RATE)).build()

    override fun trainingLoss(
        pos: NDArray,
        neg: NDArray,
    ): NDArray =
        Activation.sigmoid(pos).use { positive ->
            Activation.sigmoid(neg).use { negative ->
                positive.expandDims(1).use { columns ->
                    negative.sub(columns).use { gap ->
                        gap.add(margin).use { shifted ->
                            shifted.maximum(0f).use { it.mean(featureAxis) }
                        }
                    }
                }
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
        val headSpectrum = head.rfft(dimension, 1)
        val tailSpectrum = tail.rfft(dimension, 1)
        val correlation = headSpectrum.conj().mul(tailSpectrum).irfft(dimension, 1)
        return relation.mul(correlation).sum(featureAxis)
    }
}
