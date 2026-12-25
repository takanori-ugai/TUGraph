package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runTripleScoringDemo
import jp.live.ugai.tugraph.demo.trainConvE

/** Train and evaluate ConvE on the bundled graph. */
fun main() = runConvEDemo()

internal fun runConvEDemo() = runTripleScoringDemo("conve", trainModel = ::trainConvE) { entities, relations -> ConvE(entities, relations) }
