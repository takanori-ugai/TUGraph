package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runTripleScoringDemo

/** Train and evaluate HolE on the bundled graph. */
fun main() = runTripleScoringDemo("hole") { entities, relations -> HolE(entities, relations) }
