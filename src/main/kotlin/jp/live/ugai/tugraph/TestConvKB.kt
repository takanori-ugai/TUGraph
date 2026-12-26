package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runTripleScoringDemo

/** Train and evaluate ConvKB on the bundled graph. */
fun main() = runTripleScoringDemo("convkb") { entities, relations -> ConvKB(entities, relations) }
