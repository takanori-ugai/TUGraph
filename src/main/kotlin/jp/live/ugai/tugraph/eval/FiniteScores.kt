package jp.live.ugai.tugraph.eval

import ai.djl.ndarray.NDArray

/** Fail explicitly when a model returns a non-finite score for a ranking query. */
internal fun requireFiniteScores(scores: NDArray) {
    val hasNaN = scores.isNaN().use { it.any().use { result -> result.getBoolean() } }
    val hasInfinity = scores.isInfinite().use { it.any().use { result -> result.getBoolean() } }
    require(!hasNaN && !hasInfinity) { "Ranking requires finite model scores." }
}
