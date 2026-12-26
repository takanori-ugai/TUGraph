package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runTripleScoringDemo

/** Train and evaluate HolE on the bundled graph. */
fun main() = runHolEDemo()

internal fun runHolEDemo() = runTripleScoringDemo("hole") { entities, relations -> HolE(entities, relations) }
