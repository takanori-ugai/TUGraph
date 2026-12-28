package jp.live.ugai.tugraph.demo

import jp.live.ugai.tugraph.AutoSFProfile

/** AutoSF link prediction with a previously searched score structure. */
data class AutoSFRunOptions(
    val profile: AutoSFProfile = AutoSFProfile.FB15K,
    val dimension: Int = profile.dimension,
    val batchSize: Int = profile.batchSize,
    val learningRate: Float = profile.learningRate,
    val decay: Float = profile.decay,
    val regularization: Float = profile.regularization,
) {
    init {
        require(dimension > 0 && dimension % 4 == 0 && batchSize > 0)
        require(learningRate.isFinite() && learningRate > 0f)
        require(decay > 0f && decay <= 1f)
        require(regularization.isFinite() && regularization >= 0f)
    }
}
