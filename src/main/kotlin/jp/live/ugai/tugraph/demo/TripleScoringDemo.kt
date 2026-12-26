package jp.live.ugai.tugraph.demo

import ai.djl.engine.Engine
import ai.djl.nn.Block

internal fun runTripleScoringDemo(model: String) {
    val result = runEmbedding(EmbeddingRunOptions(model)).single()
    println("Training-data tail ranking ${result.tail}")
    println("Training-data head ranking ${result.head}")
}

internal fun runLegacyEmbeddingDemo(
    model: String,
    train: String = "data/sample.csv",
    afterTraining: (Block, TriplesInfo) -> Unit = { _, _ -> },
) {
    val device = Engine.getInstance().getDevices(1).first()
    val result =
        runEmbedding(EmbeddingRunOptions(model, train = train, device = device, filtered = false), afterTraining = afterTraining).single()
    println("Tail")
    result.tail.forEach { (metric, value) -> println("$metric : $value") }
    println("Head")
    result.head.forEach { (metric, value) -> println("$metric : $value") }
}
