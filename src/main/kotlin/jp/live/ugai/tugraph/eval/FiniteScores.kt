package jp.live.ugai.tugraph.eval

import ai.djl.ndarray.NDArray

internal class NonFiniteRankingScore : IllegalArgumentException("Ranking requires finite model scores.")

/** Fail explicitly when a model returns a non-finite score for a ranking query. */
internal fun requireFiniteScores(scores: NDArray) {
    val invalid =
        scores.isNaN().use { nan ->
            scores.isInfinite().use { infinity ->
                nan.logicalOr(infinity).use { it.any().use { result -> result.getBoolean() } }
            }
        }
    if (invalid) throw NonFiniteRankingScore()
}
