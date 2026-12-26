package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.KGaPRunOptions
import jp.live.ugai.tugraph.demo.TripleFormat
import jp.live.ugai.tugraph.demo.overallMetrics
import jp.live.ugai.tugraph.demo.runEmbedding
import java.nio.file.Path

/** Positional command-line interface for KGaP. */
object TestKGaP {
    @JvmStatic
    fun main(args: Array<String>) {
        require(args.size in 7..14) {
            "Usage: TestKGaP train valid test entities relations bundle output " +
                "[clusters] [graphEpochs] [promptEpochs] [batchSize] [width] [prefixLength] [conve|transe]"
        }
        val options =
            EmbeddingRunOptions(
                model = "kgap",
                train = args[0],
                valid = args[1],
                test = args[2],
                format = TripleFormat.TSV,
                epochs = args.getOrNull(9)?.toInt() ?: 15,
                kgap =
                    KGaPRunOptions(
                        entityDescriptions = Path.of(args[3]),
                        relationDescriptions = Path.of(args[4]),
                        bundle = Path.of(args[5]),
                        output = Path.of(args[6]),
                        clusters = args.getOrNull(7)?.toLong() ?: 2,
                        graphEpochs = args.getOrNull(8)?.toInt() ?: 15,
                        batchSize = args.getOrNull(10)?.toInt() ?: 8,
                        width = args.getOrNull(11)?.toLong() ?: 200,
                        prefixLength = args.getOrNull(12)?.toLong() ?: 10,
                        graphScorer = args.getOrNull(13) ?: "conve",
                    ),
            )
        val test = runEmbedding(options).single { it.split == EvaluationSplit.TEST }
        println("Test ${test.overallMetrics()}")
    }
}
