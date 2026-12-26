package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runTripleScoringDemo

/** Train and evaluate TransD on the bundled graph. */
fun main() = runTripleScoringDemo("transd") { entities, relations -> TransD(entities, relations) }
