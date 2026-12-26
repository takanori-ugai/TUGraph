package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.RotatERunSettings
import jp.live.ugai.tugraph.demo.TripleFormat
import jp.live.ugai.tugraph.demo.runEmbedding

fun main(args: Array<String>) = runRotatEDemo(args)

internal fun runRotatEDemo(args: Array<String>) {
    require(args.isEmpty() || args.size in 3..10) {
        "Usage: TestRotatE train.tsv valid.tsv test.tsv [epochs] [dimension] [gamma] [temperature] [negatives] [batchSize] [learningRate]"
    }
    val options =
        if (args.isEmpty()) {
            EmbeddingRunOptions("rotate")
        } else {
            EmbeddingRunOptions("rotate", args[0], args[1], args[2], TripleFormat.TSV, args.getOrNull(3)?.toInt() ?: NEPOCH)
        }
    val settings =
        RotatERunSettings(
            dimensions = args.getOrNull(4)?.toLong() ?: DIMENSION,
            gamma = args.getOrNull(5)?.toFloat() ?: 12f,
            temperature = args.getOrNull(6)?.toFloat() ?: 1f,
            negatives = args.getOrNull(7)?.toInt() ?: 256,
            batchSize = args.getOrNull(8)?.toInt() ?: 512,
            learningRate = args.getOrNull(9)?.toFloat() ?: 0.0001f,
        )
    val result = runEmbedding(options, rotateSettings = settings).last()
    val label = if (result.split == EvaluationSplit.TEST) "Test" else "Training-data"
    val metrics = listOf("MR", "MRR", "HIT@1", "HIT@3", "HIT@10")
    println("$label filtered head ${result.head}")
    println("$label filtered tail ${result.tail}")
    println("$label filtered overall ${metrics.associateWith { (result.head.getValue(it) + result.tail.getValue(it)) / 2f }}")
}

/** Marker class for the TestRotatE example. */
class TestRotatE
