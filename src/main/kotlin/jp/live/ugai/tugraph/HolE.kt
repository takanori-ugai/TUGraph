package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.training.ParameterStore

/** HolE scores the circular cross-correlation of head and tail embeddings. */
class HolE(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = true) {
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
