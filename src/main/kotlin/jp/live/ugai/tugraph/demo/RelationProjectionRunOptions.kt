package jp.live.ugai.tugraph.demo

/** PairRE and TripleRE training options, with PairRE Wikikg defaults. */
data class RelationProjectionRunOptions(
    val dimension: Long = 200,
    val batchSize: Int = 512,
    val negatives: Int = 128,
    val margin: Float = 6f,
    val temperature: Float = 1f,
    val learningRate: Float = 0.001f,
) {
    init {
        require(dimension > 0 && batchSize > 0 && negatives > 0)
        require(margin.isFinite() && margin > 0f)
        require(temperature.isFinite() && temperature >= 0f)
        require(learningRate.isFinite() && learningRate > 0f)
    }
}
