package jp.live.ugai.tugraph

import ai.djl.Device
import jp.live.ugai.tugraph.demo.AdaERunOptions
import jp.live.ugai.tugraph.demo.AutoSFRunOptions
import jp.live.ugai.tugraph.demo.CpN3RunOptions
import jp.live.ugai.tugraph.demo.CustomizERunOptions
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.FastTransDRunOptions
import jp.live.ugai.tugraph.demo.FastTransERunOptions
import jp.live.ugai.tugraph.demo.FastTransHRunOptions
import jp.live.ugai.tugraph.demo.FastTransRRunOptions
import jp.live.ugai.tugraph.demo.HittERRunOptions
import jp.live.ugai.tugraph.demo.KGaPRunOptions
import jp.live.ugai.tugraph.demo.LineaRERunOptions
import jp.live.ugai.tugraph.demo.LinkPredictionResult
import jp.live.ugai.tugraph.demo.PTransERunOptions
import jp.live.ugai.tugraph.demo.RelationProjectionRunOptions
import jp.live.ugai.tugraph.demo.RescalRunOptions
import jp.live.ugai.tugraph.demo.RotatERunSettings
import jp.live.ugai.tugraph.demo.TripleFormat
import jp.live.ugai.tugraph.demo.TripleRERunOptions
import jp.live.ugai.tugraph.demo.defaultFastTransEOptions
import jp.live.ugai.tugraph.demo.embeddingModels
import jp.live.ugai.tugraph.demo.runEmbedding
import java.nio.file.Path

/** Command-line entry point for the registered knowledge graph embedding models. */
object RunEmbedding {
    @JvmStatic
    fun main(args: Array<String>) {
        if (args.isEmpty() || args.contentEquals(arrayOf("--help"))) {
            println(
                "Usage: RunEmbedding --model <name> [--train <path>] [--valid <path>] [--test <path>] " +
                    "[--format csv|tsv] [--epochs <n>] [--device cpu|gpu:0] [--rank raw|filtered] " +
                    "[--parallel-eval true|false] [--seed <int>] [--model-input <path>] [--model-output <path>]",
            )
            println(
                "TransR: [--threads 8] [--embedding-dim 100] [--relation-dim 100] [--learning-rate 0.001] " +
                    "[--margin 1] [--batches-per-epoch 100] [--transr-init-transe PATH]",
            )
            println(
                "TransH: [--threads 16] [--embedding-dim 100] [--learning-rate 0.001] [--margin 1] [--batches-per-epoch 100]",
            )
            println(
                "RESCAL and Fast RESCAL: [--embedding-dim 100] [--batch-size 1000] [--learning-rate 0.1]",
            )
            println("Fast TransE: [--threads 8] [--embedding-dim 100] [--learning-rate 0.001] [--margin 1] [--batches-per-epoch 1]")
            println(
                "TransD: [--threads 8] [--embedding-dim 100] [--relation-dim 100] [--learning-rate 0.001] " +
                    "[--margin 1] [--batches-per-epoch 100] [--transd-init-transe PATH]",
            )
            println("AdaE: [--embedding-dim 256] [--batch-size 1024] [--learning-rate 0.1] [--adae-picker-interval 2]")
            println("CustomizE: [--dimensions 64,128,256,512,768] [--batch-size 512]")
            println(
                "KGaP: --entities <path> --relations <path> --bundle <dir> " +
                    "[--graph-epochs 15] [--graph-batch-size <n>] [--clusters 2] [--batch-size 8] [--width 200] " +
                    "[--prefix-length 10] [--graph-scorer conve|transe] [--test-only true|false]. --epochs controls prompt training.",
            )
            println("CP-N3: [--embedding-rank 200] [--batch-size 100] [--learning-rate 0.1] [--n3-weight 0.05]")
            println("ComplEx: [--validation-interval <epochs>]")
            println(
                "RotatE: [--embedding-dim 200] [--gamma 12] [--temperature 1] " +
                    "[--negatives 256] [--batch-size 512] [--learning-rate 0.0001]",
            )
            println("RotatE Matryoshka: [--mrl-reuse-scores true|false] [--mrl-eval-prefix true|false]")
            println("PairRE: [--pairre-dimension <n>] [--batch-size <n>]. --epochs sets an optimizer update budget.")
            println("TripleRE: [--triplere-variant v1|v2|v3] [--triplere-dimension <n>] [--batch-size <n>]")
            println("AutoSF: [--autosf-profile fb15k|fb15k-237|wn18|wn18rr|yago3-10] [--autosf-dimension <n>] [--batch-size <n>]")
            println("HittER: [--hitter-profile fb15k-237|wn18rr]")
            println(
                "PTransE: [--ptranse-composition add|mul|rnn] [--embedding-dim 100] [--batch-size 512] [--learning-rate 0.001] [--ptranse-rerank 500]",
            )
            println("LineaRE and Fast LineaRE: [--embedding-dim 200] [--negatives 128] [--batch-size 128]")
            println("Models: ${embeddingModels.joinToString()}")
            return
        }
        val options = parseEmbeddingOptions(args)
        var dimensions = emptyMap<Int, Int>()
        val results =
            runEmbedding(
                options,
                onKGaPResult = ::printRanking,
                onCustomizEDimensions = { dimensions = it },
                onAdaEDimensions = { dimensions = it },
            )
        if (options.kgap == null) results.forEach(::printRanking)
        if (dimensions.isNotEmpty()) println("Selected dimensions $dimensions")
    }

    private fun printRanking(result: LinkPredictionResult) {
        val rank = if (result.filtered) "filtered" else "raw"
        val split = result.split.name.lowercase()
        val dimension = result.totalEmbeddingDimension?.let { " totalDim=$it" }.orEmpty()
        println("$split $rank head$dimension ${result.head}")
        println("$split $rank tail$dimension ${result.tail}")
    }
}

internal fun parseEmbeddingOptions(args: Array<String>): EmbeddingRunOptions {
    require(args.size % 2 == 0) { "Each option requires a value. See --help." }
    val shared =
        setOf(
            "--model",
            "--train",
            "--valid",
            "--test",
            "--format",
            "--epochs",
            "--device",
            "--rank",
            "--seed",
            "--parallel-eval",
            "--model-input",
            "--model-output",
        )
    val kgapOnly =
        setOf(
            "--entities",
            "--relations",
            "--bundle",
            "--output",
            "--graph-epochs",
            "--graph-batch-size",
            "--clusters",
            "--width",
            "--prefix-length",
            "--graph-scorer",
            "--test-only",
        )
    val adaeOnly = setOf("--embedding-dim", "--batch-size", "--learning-rate", "--adae-picker-interval")
    val customizEOnly = setOf("--dimensions")
    val ptranseOnly = setOf("--ptranse-composition", "--embedding-dim", "--batch-size", "--learning-rate", "--ptranse-rerank")
    val lineareOnly = setOf("--embedding-dim", "--negatives", "--batch-size")
    val cpN3Only = setOf("--embedding-rank", "--batch-size", "--learning-rate", "--n3-weight")
    val rotateOnly = setOf("--embedding-dim", "--gamma", "--temperature", "--negatives", "--batch-size", "--learning-rate")
    val complexOnly = setOf("--validation-interval")
    val mrlOnly = setOf("--mrl-reuse-scores", "--mrl-eval-prefix")
    val pairREOnly = setOf("--pairre-dimension", "--batch-size")
    val tripleREOnly = setOf("--triplere-variant", "--triplere-dimension", "--batch-size")
    val autosfOnly = setOf("--autosf-profile", "--autosf-dimension", "--batch-size")
    val fastTransROnly = setOf("--relation-dim", "--transr-init-transe")
    val fastTransEOnly = setOf("--threads", "--embedding-dim", "--learning-rate", "--margin", "--batches-per-epoch")
    val specialized =
        kgapOnly + customizEOnly + rotateOnly + complexOnly + fastTransEOnly + fastTransROnly + ptranseOnly + lineareOnly + cpN3Only +
            mrlOnly +
            pairREOnly +
            tripleREOnly +
            autosfOnly + adaeOnly +
            setOf("--batch-size", "--transd-init-transe", "--hitter-profile")
    val allowed = shared + specialized
    val values = mutableMapOf<String, String>()
    for (index in args.indices step 2) {
        val key = args[index]
        val value = args[index + 1]
        require(key in allowed) { "Unknown option $key. See --help." }
        require(key !in values) { "Duplicate option $key." }
        require(value.isNotBlank() && !value.startsWith("--")) { "Missing value for $key." }
        values[key] = value
    }
    val model = requireNotNull(values["--model"]) { "--model is required. See --help." }
    val modelName = model.lowercase()
    val modelOptions =
        when (modelName) {
            "transe", "transh" -> fastTransEOnly
            "rescal" -> setOf("--embedding-dim", "--batch-size", "--learning-rate")
            "transr" -> fastTransEOnly + fastTransROnly
            "kgap" -> kgapOnly + "--batch-size"
            "adae" -> adaeOnly
            "customize" -> customizEOnly + "--batch-size"
            "rotate" -> rotateOnly
            "complex" -> complexOnly
            "rotate-matryoshka" -> mrlOnly
            "pairre" -> pairREOnly
            "triplere" -> tripleREOnly
            "autosf" -> autosfOnly
            "cp-n3" -> cpN3Only
            "transd" -> fastTransEOnly + setOf("--relation-dim", "--transd-init-transe")
            "hitter" -> setOf("--hitter-profile")
            "ptranse" -> ptranseOnly
            "lineare" -> lineareOnly
            else -> emptySet()
        }
    require(values.keys.all { it in shared || it in modelOptions }) { "Invalid options for model $model." }

    val modelOutput = values["--model-output"]
    require(modelOutput == null || values["--output"] == null) { "Specify only one model output path." }

    fun requiredPath(key: String): Path = Path.of(requireNotNull(values[key]) { "$key is required for KGaP." })

    val kgap =
        if (modelName == "kgap") {
            KGaPRunOptions(
                entityDescriptions = requiredPath("--entities"),
                relationDescriptions = requiredPath("--relations"),
                bundle = requiredPath("--bundle"),
                output = values["--output"]?.let(Path::of),
                graphEpochs = values["--graph-epochs"]?.toInt() ?: 15,
                graphBatchSize = values["--graph-batch-size"]?.toInt()?.also { require(it > 0) },
                clusters = values["--clusters"]?.toLong() ?: 2,
                batchSize = values["--batch-size"]?.toInt() ?: 8,
                width = values["--width"]?.toLong() ?: 200,
                prefixLength = values["--prefix-length"]?.toLong() ?: 10,
                graphScorer = values["--graph-scorer"] ?: "conve",
            )
        } else {
            null
        }
    val adae =
        if (modelName == "adae") {
            val defaults = AdaERunOptions()
            AdaERunOptions(
                maxDimension = values["--embedding-dim"]?.toInt() ?: defaults.maxDimension,
                batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
                pickerInterval = values["--adae-picker-interval"]?.toInt() ?: defaults.pickerInterval,
                learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
            )
        } else {
            null
        }
    val customize =
        if (modelName == "customize") {
            val defaults = CustomizERunOptions()
            CustomizERunOptions(
                dimensions = values["--dimensions"]?.split(",")?.map(String::toInt) ?: defaults.dimensions,
                batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
            )
        } else {
            null
        }
    val cpN3 =
        if (modelName == "cp-n3") {
            val defaults = CpN3RunOptions()
            CpN3RunOptions(
                rank = values["--embedding-rank"]?.toLong() ?: defaults.rank,
                batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
                learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                regularization = values["--n3-weight"]?.toFloat() ?: defaults.regularization,
            )
        } else {
            null
        }
    val pairre =
        if (modelName == "pairre") {
            val defaults = RelationProjectionRunOptions()
            defaults.copy(
                dimension = values["--pairre-dimension"]?.toLong() ?: defaults.dimension,
                batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
            )
        } else {
            null
        }
    val triplere =
        if (modelName == "triplere") {
            val defaults = TripleRERunOptions()
            defaults.copy(
                variant = values["--triplere-variant"]?.uppercase()?.let(TripleREVariant::valueOf) ?: defaults.variant,
                training =
                    defaults.training.copy(
                        dimension = values["--triplere-dimension"]?.toLong() ?: defaults.training.dimension,
                        batchSize = values["--batch-size"]?.toInt() ?: defaults.training.batchSize,
                    ),
            )
        } else {
            null
        }
    val autosf =
        if (modelName == "autosf") {
            val name = values["--autosf-profile"]?.lowercase() ?: "fb15k"
            val profile = requireNotNull(AutoSFProfile.entries.find { it.cliName == name }) { "Unknown AutoSF profile $name." }
            AutoSFRunOptions(
                profile = profile,
                dimension = values["--autosf-dimension"]?.toInt() ?: profile.dimension,
                batchSize = values["--batch-size"]?.toInt() ?: profile.batchSize,
            )
        } else {
            null
        }
    val hitter =
        if (modelName == "hitter") {
            when (values["--hitter-profile"]?.lowercase()) {
                null, "fb15k-237" -> HittERRunOptions()
                "wn18rr" -> HittERRunOptions.wn18rr()
                else -> error("--hitter-profile must be fb15k-237 or wn18rr.")
            }
        } else {
            null
        }
    return EmbeddingRunOptions(
        model = model,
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
        epochs =
            values["--epochs"]?.toInt() ?: when (modelName) {
                "kgap" -> 15;
                "customize" -> 20;
                "hitter" -> checkNotNull(hitter).defaultEpochs
                "transr", "transd", "transh" -> 1000
                else -> NEPOCH
            },
        device = values["--device"]?.let(::parseEmbeddingDevice),
        filtered =
            when (values["--rank"]) {
                null, "filtered" -> true
                "raw" -> false
                else -> error("--rank must be raw or filtered.")
            },
        seed = values["--seed"]?.toInt(),
        parallelEvaluation = values["--parallel-eval"]?.toBooleanStrict() ?: true,
        kgap = kgap,
        customize = customize,
        adae = adae,
        cpN3 = cpN3,
        rotateMatryoshka =
            if (modelName == "rotate-matryoshka") {
                RotatEMatryoshkaOptions(
                    reuseScores = values["--mrl-reuse-scores"]?.toBooleanStrict() ?: true,
                    evaluatePrefix = values["--mrl-eval-prefix"]?.toBooleanStrict() ?: false,
                )
            } else {
                null
            },
        pairre = pairre,
        triplere = triplere,
        autosf = autosf,
        fastTransE =
            if (modelName == "transe") {
                val defaults = defaultFastTransEOptions()
                FastTransERunOptions(
                    dimension = values["--embedding-dim"]?.toInt() ?: defaults.dimension,
                    threads = values["--threads"]?.toInt() ?: defaults.threads,
                    learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                    margin = values["--margin"]?.toFloat() ?: defaults.margin,
                    batchesPerEpoch = values["--batches-per-epoch"]?.toInt() ?: defaults.batchesPerEpoch,
                )
            } else {
                null
            },
        fastTransR =
            if (modelName == "transr") {
                val defaults = FastTransRRunOptions()
                val dimension = values["--embedding-dim"]?.toInt() ?: defaults.dimension
                FastTransRRunOptions(
                    dimension = dimension,
                    relationDimension = values["--relation-dim"]?.toInt() ?: dimension,
                    threads = values["--threads"]?.toInt() ?: defaults.threads,
                    learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                    margin = values["--margin"]?.toFloat() ?: defaults.margin,
                    batchesPerEpoch = values["--batches-per-epoch"]?.toInt() ?: defaults.batchesPerEpoch,
                    initTransE = values["--transr-init-transe"]?.let(Path::of),
                )
            } else {
                null
            },
        fastTransD =
            if (modelName == "transd") {
                val defaults = FastTransDRunOptions()
                val dimension =
                    values["--embedding-dim"]?.toInt()
                        ?: if ("--transd-init-transe" in values) DIMENSION.toInt() else defaults.dimension
                FastTransDRunOptions(
                    dimension = dimension,
                    relationDimension = values["--relation-dim"]?.toInt() ?: dimension,
                    threads = values["--threads"]?.toInt() ?: defaults.threads,
                    learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                    margin = values["--margin"]?.toFloat() ?: defaults.margin,
                    batchesPerEpoch = values["--batches-per-epoch"]?.toInt() ?: defaults.batchesPerEpoch,
                )
            } else {
                null
            },
        fastTransH =
            if (modelName == "transh") {
                val defaults = FastTransHRunOptions()
                FastTransHRunOptions(
                    dimension = values["--embedding-dim"]?.toInt() ?: defaults.dimension,
                    threads = values["--threads"]?.toInt() ?: defaults.threads,
                    learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                    margin = values["--margin"]?.toFloat() ?: defaults.margin,
                    batchesPerEpoch = values["--batches-per-epoch"]?.toInt() ?: defaults.batchesPerEpoch,
                )
            } else {
                null
            },
        rescal =
            if (modelName == "rescal") {
                val defaults = RescalRunOptions()
                RescalRunOptions(
                    rank = values["--embedding-dim"]?.toLong() ?: defaults.rank,
                    batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
                    learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                )
            } else {
                null
            },
        rotate =
            if (modelName == "rotate" && rotateOnly.any { it in values }) {
                val defaults = RotatERunSettings()
                RotatERunSettings(
                    dimensions = values["--embedding-dim"]?.toLong() ?: defaults.dimensions,
                    gamma = values["--gamma"]?.toFloat() ?: defaults.gamma,
                    temperature = values["--temperature"]?.toFloat() ?: defaults.temperature,
                    negatives = values["--negatives"]?.toInt() ?: defaults.negatives,
                    batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
                    learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                )
            } else {
                null
            },
        complexValidationInterval = values["--validation-interval"]?.toInt(),
        kgapTestOnly = values["--test-only"]?.toBooleanStrict() ?: false,
        modelOutput = modelOutput?.let(Path::of),
        modelInput = values["--model-input"]?.let(Path::of),
        transdInitTransE = values["--transd-init-transe"]?.let(Path::of),
        hitter = hitter,
        ptranse =
            if (modelName == "ptranse") {
                val defaults = PTransERunOptions()
                PTransERunOptions(
                    composition = values["--ptranse-composition"]?.uppercase()?.let(PTransEComposition::valueOf) ?: defaults.composition,
                    dimension = values["--embedding-dim"]?.toLong() ?: defaults.dimension,
                    batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
                    learningRate = values["--learning-rate"]?.toFloat() ?: defaults.learningRate,
                    rerank = values["--ptranse-rerank"]?.toInt() ?: defaults.rerank,
                )
            } else {
                null
            },
        lineare =
            if (modelName == "lineare") {
                val defaults = LineaRERunOptions()
                LineaRERunOptions(
                    dimension = values["--embedding-dim"]?.toLong() ?: defaults.dimension,
                    numNegatives = values["--negatives"]?.toInt() ?: defaults.numNegatives,
                    batchSize = values["--batch-size"]?.toInt() ?: defaults.batchSize,
                )
            } else {
                null
            },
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
