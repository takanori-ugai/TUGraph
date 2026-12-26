package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.CustomizERunOptions
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.TripleFormat
import jp.live.ugai.tugraph.demo.overallMetrics
import jp.live.ugai.tugraph.demo.runEmbedding

/** Positional command-line interface for CustomizE. */
object TestCustomizE {
    @JvmStatic
    fun main(args: Array<String>) {
        require(args.size in 3..6) { "Usage: TestCustomizE train.tsv valid.tsv test.tsv [epochs] [dimensions] [batchSize]" }
        val defaults = CustomizERunOptions()
        val options =
            EmbeddingRunOptions(
                model = "customize",
                train = args[0],
                valid = args[1],
                test = args[2],
                format = TripleFormat.TSV,
                epochs = args.getOrNull(3)?.toInt() ?: 20,
                customize =
                    CustomizERunOptions(
                        dimensions = args.getOrNull(4)?.split(",")?.map(String::toInt) ?: defaults.dimensions,
                        batchSize = args.getOrNull(5)?.toInt() ?: defaults.batchSize,
                    ),
            )
        var dimensions = emptyMap<Int, Int>()
        val results = runEmbedding(options, onCustomizEDimensions = { dimensions = it })
        results.forEach { println("${it.split.name.lowercase().replaceFirstChar(Char::uppercaseChar)} ${it.overallMetrics()}") }
        println("Selected dimensions $dimensions")
    }
}
