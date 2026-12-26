package jp.live.ugai.tugraph

import ai.djl.Device
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.TripleFormat
import jp.live.ugai.tugraph.demo.embeddingModels
import jp.live.ugai.tugraph.demo.runEmbedding

/** Command-line entry point for the registered knowledge graph embedding models. */
object RunEmbedding {
    @JvmStatic
    fun main(args: Array<String>) {
        if (args.isEmpty() || args.contentEquals(arrayOf("--help"))) {
            println(
                "Usage: RunEmbedding --model <name> [--train <path>] [--valid <path>] [--test <path>] " +
                    "[--format csv|tsv] [--epochs <n>] [--device cpu|gpu:0] [--rank raw|filtered] [--seed <int>]",
            )
            println("Models: ${embeddingModels.joinToString()}")
            return
        }
        val options = parseEmbeddingOptions(args)
        for (result in runEmbedding(options)) {
            val rank = if (result.filtered) "filtered" else "raw"
            val split = result.split.name.lowercase()
            println("$split $rank head ${result.head}")
            println("$split $rank tail ${result.tail}")
        }
    }
}

internal fun parseEmbeddingOptions(args: Array<String>): EmbeddingRunOptions {
    require(args.size % 2 == 0) { "Each option requires a value. See --help." }
    val allowed = setOf("--model", "--train", "--valid", "--test", "--format", "--epochs", "--device", "--rank", "--seed")
    val values = mutableMapOf<String, String>()
    for (index in args.indices step 2) {
        val key = args[index]
        val value = args[index + 1]
        require(key in allowed) { "Unknown option $key. See --help." }
        require(key !in values) { "Duplicate option $key." }
        require(value.isNotBlank() && !value.startsWith("--")) { "Missing value for $key." }
        values[key] = value
    }
    return EmbeddingRunOptions(
        model = requireNotNull(values["--model"]) { "--model is required. See --help." },
        train = values["--train"] ?: "data/sample.csv",
        valid = values["--valid"],
        test = values["--test"],
        format =
            values["--format"]?.let {
                when (it.lowercase()) {
                    "csv" -> TripleFormat.CSV
                    "tsv" -> TripleFormat.TSV
                    else -> error("--format must be csv or tsv.")
                }
            },
        epochs = values["--epochs"]?.toInt() ?: NEPOCH,
        device = values["--device"]?.let(::parseEmbeddingDevice),
        filtered =
            when (values["--rank"]) {
                null, "filtered" -> true
                "raw" -> false
                else -> error("--rank must be raw or filtered.")
            },
        seed = values["--seed"]?.toInt(),
    )
}

private fun parseEmbeddingDevice(value: String): Device =
    if (value.startsWith("gpu:")) {
        val index = value.removePrefix("gpu:").toIntOrNull()
        require(index != null && index >= 0) { "GPU device must be gpu:<non-negative index>." }
        Device.gpu(index)
    } else {
        Device.fromName(value)
    }
