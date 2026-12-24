package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runTripleScoringDemo

/** Train and evaluate ConvE on the bundled graph. */
fun main() = runTripleScoringDemo("conve") { entities, relations -> ConvE(entities, relations) }
