package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.TripleFormat
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.demo.runLegacyEmbeddingDemo

fun main(args: Array<String>) = runTransEDemo(args)

internal fun runTransEDemo(args: Array<String>) {
    require(args.isEmpty() || args.size == 2) { "Usage: TestTransE [train.tsv valid.tsv]" }
    if (args.isEmpty()) {
        runLegacyEmbeddingDemo("transe", train = "data/ex/train2id-hrt.txt")
        return
    }

    val result =
        runEmbedding(
            EmbeddingRunOptions("transe", args[0], args[1], format = TripleFormat.TSV, epochs = TRANSE_MAX_EPOCHS, filtered = false),
            reportTraining = true,
            onExampleScore = { println("Example training triple score: $it") },
        ).single()
    println("Tail")
    result.tail.forEach { (metric, value) -> println("$metric : $value") }
    println("Head")
    result.head.forEach { (metric, value) -> println("$metric : $value") }
}

/** Marker class for the TestTransE example. */
class TestTransE
