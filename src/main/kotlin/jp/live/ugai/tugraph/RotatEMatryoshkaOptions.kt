package jp.live.ugai.tugraph

/** Options for the 200-real-coordinate prefix of the 400-coordinate RotatE embedding. */
data class RotatEMatryoshkaOptions(
    val reuseScores: Boolean = true,
    val evaluatePrefix: Boolean = false,
)
