package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runTripleScoringDemo

/** Train and evaluate TransH on the bundled graph. */
fun main() = runTransHDemo()

internal fun runTransHDemo() = runTripleScoringDemo("transh") { entities, relations -> TransH(entities, relations) }
