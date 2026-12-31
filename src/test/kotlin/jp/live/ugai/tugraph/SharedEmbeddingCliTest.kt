package jp.live.ugai.tugraph

import ai.djl.Device
import jp.live.ugai.tugraph.demo.AdaERunOptions
import jp.live.ugai.tugraph.demo.AutoSFRunOptions
import jp.live.ugai.tugraph.demo.CompGCNRunOptions
import jp.live.ugai.tugraph.demo.CpN3RunOptions
import jp.live.ugai.tugraph.demo.CustomizERunOptions
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.FastTransERunOptions
import jp.live.ugai.tugraph.demo.HittERRunOptions
import jp.live.ugai.tugraph.demo.KGaPRunOptions
import jp.live.ugai.tugraph.demo.LineaRERunOptions
import jp.live.ugai.tugraph.demo.LinkPredictionResult
import jp.live.ugai.tugraph.demo.PTransERunOptions
import jp.live.ugai.tugraph.demo.RelationProjectionRunOptions
import jp.live.ugai.tugraph.demo.RescalRunOptions
import jp.live.ugai.tugraph.demo.TripleRERunOptions
import jp.live.ugai.tugraph.demo.TuckERRunOptions
import jp.live.ugai.tugraph.demo.runEmbedding
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import org.junit.jupiter.api.parallel.ResourceLock
import org.junit.jupiter.api.parallel.Resources
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.PrintStream
import java.nio.file.Files
import java.nio.file.Path

@ResourceLock(Resources.SYSTEM_OUT)
class SharedEmbeddingCliTest {
    @Test
    fun lineareCliTrainsAndRanksWithExplicitSettings(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val args =
            arrayOf(
                "--model",
                "lineare",
                "--train",
                train,
                "--valid",
                valid,
                "--test",
                test,
                "--epochs",
                "2",
                "--device",
                "cpu",
                "--seed",
                "42",
                "--embedding-dim",
                "8",
                "--negatives",
                "4",
                "--batch-size",
                "2",
            )
        val settings = checkNotNull(parseEmbeddingOptions(args).lineare)
        assertEquals(8L, settings.dimension)
        assertEquals(4, settings.numNegatives)
        assertEquals(2, settings.batchSize)
        val output = capture { RunEmbedding.main(args) }
        for (split in listOf("valid", "test")) {
            for (side in listOf("head", "tail")) {
                assertTrue(output.lineSequence().any { it.startsWith("$split filtered $side ") && "MRR=" in it }, output)
            }
        }
        assertTrue(capture { RunEmbedding.main(arrayOf("--help")) }.contains("LineaRE:"))
        assertThrows(IllegalArgumentException::class.java) {
            parseEmbeddingOptions(arrayOf("--model", "lineare", "--embedding-dim", "0"))
        }
        assertThrows(IllegalArgumentException::class.java) {
            runEmbedding(EmbeddingRunOptions("distmult", lineare = settings))
        }
    }

    @Test
    fun xkeTeacherCheckpointRoundTripsAndChecksModel(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val checkpoint = directory.resolve("teacher.params").toString()
        val args =
            arrayOf(
                "--train",
                train,
                "--valid",
                valid,
                "--test",
                test,
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--seed",
                "42",
                "--explain",
                "0,0,1",
            )
        val trained = capture { RunXkeTrue.main(args + arrayOf("--teacher-output", checkpoint)) }
        val loaded = capture { RunXkeTrue.main(args + arrayOf("--teacher-input", checkpoint)) }
        assertTrue(loaded.contains("Loaded XKE teacher from "), loaded)
        val outputs = listOf("XKE-TRUE test ", "XKE-TRUE explanation ")
        for (prefix in outputs) {
            assertEquals(
                trained.lineSequence().single { it.startsWith(prefix) },
                loaded.lineSequence().single { it.startsWith(prefix) },
            )
        }
        val error =
            assertThrows(IllegalArgumentException::class.java) {
                RunXkeTrue.main(args + arrayOf("--model", "distmult", "--teacher-input", checkpoint))
            }
        assertTrue(error.message.orEmpty().contains("does not match --model"))
        val predicted = capture { RunXkePred.main(args + arrayOf("--teacher-input", checkpoint, "--neighbors", "2")) }
        assertTrue(predicted.contains("XKE-PRED graph candidates="), predicted)
    }

    @Test
    fun xkeLoadsComplExFromSharedModelOutput(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val checkpoint = directory.resolve("models/complex.params")
        val args =
            arrayOf(
                "--model",
                "complex",
                "--train",
                train,
                "--valid",
                valid,
                "--test",
                test,
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--seed",
                "42",
            )
        val trained = capture { RunEmbedding.main(args + arrayOf("--model-output", checkpoint.toString())) }
        val restored = capture { RunEmbedding.main(args + arrayOf("--model-input", checkpoint.toString())) }
        assertTrue(restored.contains("Loaded model from "), restored)
        assertEquals(
            trained.lineSequence().filter { "filtered" in it }.toList(),
            restored.lineSequence().filter { "filtered" in it }.toList(),
        )
        assertTrue(Files.size(checkpoint) > 0)
        val loaded = capture { RunXkeTrue.main(args + arrayOf("--teacher-input", checkpoint.toString())) }
        assertTrue(loaded.contains("Loaded XKE teacher from "), loaded)
        assertTrue(loaded.contains("XKE-TRUE test XkeMetrics"), loaded)
    }

    @Test
    fun modelInputRestoresRankingsForSpecializedRunners(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val common = EmbeddingRunOptions("transe", train, valid, test, epochs = 1, device = Device.cpu(), seed = 42)
        val cases =
            listOf(
                common,
                common.copy(fastTransE = FastTransERunOptions(dimension = 8, threads = 2)),
                common.copy(model = "distmult-matryoshka"),
                common.copy(model = "rotate-matryoshka", rotateMatryoshka = RotatEMatryoshkaOptions(evaluatePrefix = true)),
                common.copy(model = "autosf", autosf = AutoSFRunOptions(AutoSFProfile.FB15K, dimension = 8, batchSize = 2)),
                common.copy(model = "cp-n3", cpN3 = CpN3RunOptions(rank = 8, batchSize = 2)),
                common.copy(model = "lineare", lineare = LineaRERunOptions(dimension = 8, numNegatives = 2, batchSize = 2)),
                common.copy(
                    model = "ptranse",
                    ptranse = PTransERunOptions(dimension = 8, batchSize = 2, composition = PTransEComposition.RNN),
                ),
                common.copy(model = "pairre", pairre = RelationProjectionRunOptions(dimension = 8, negatives = 2, batchSize = 2)),
                common.copy(
                    model = "triplere",
                    triplere = TripleRERunOptions(training = RelationProjectionRunOptions(dimension = 8, negatives = 2, batchSize = 2)),
                ),
                common.copy(model = "rescal", rescal = RescalRunOptions(rank = 4, batchSize = 2)),
                common.copy(model = "compgcn", compgcn = CompGCNRunOptions(dimension = 8, gridHeight = 2, batchSize = 2)),
                common.copy(model = "tucker", tucker = TuckERRunOptions(batchSize = 2)),
                common.copy(model = "adae", adae = AdaERunOptions(maxDimension = 4, batchSize = 2, pickerWidth = 8)),
                common.copy(model = "customize", customize = CustomizERunOptions(listOf(2, 4), batchSize = 2)),
                common.copy(
                    model = "hitter",
                    hitter = HittERRunOptions.wn18rr().copy(dimension = 8, heads = 2, entityLayers = 1, contextLayers = 1, batchSize = 2),
                ),
            )
        val trainingEpoch = Regex("(?i)epoch [0-9]+")
        for (options in cases) {
            val path = directory.resolve("${options.model}.params")
            val trained = runEmbedding(options.copy(modelOutput = path))
            val restored = mutableListOf<LinkPredictionResult>()
            val log = capture { restored.addAll(runEmbedding(options.copy(modelInput = path))) }
            assertTrue(log.contains("Loaded model from "), "${options.model}: $log")
            assertTrue(!trainingEpoch.containsMatchIn(log), "${options.model}: $log")
            assertEquals(trained, restored, options.model)
        }
    }

    @Test
    fun hitterRestoresNeighborhoodsWithDifferentSeedAndReorderedTrainingRows(
        @TempDir directory: Path,
    ) {
        val rows = listOf("0\t0\t1", "0\t1\t1", "0\t1\t2", "0\t0\t3", "3\t0\t0")
        val train = Files.writeString(directory.resolve("train.tsv"), rows.joinToString("\n"))
        val reordered = Files.writeString(directory.resolve("reordered.tsv"), rows.reversed().joinToString("\n"))
        val test = Files.writeString(directory.resolve("test.tsv"), "0\t0\t2\n1\t1\t3\n")
        val path = directory.resolve("hitter.params")
        val settings = HittERRunOptions().copy(dimension = 8, heads = 2, entityLayers = 1, contextLayers = 1, neighbors = 1, batchSize = 2)
        val options =
            EmbeddingRunOptions(
                "hitter",
                train.toString(),
                test = test.toString(),
                epochs = 1,
                device = Device.cpu(),
                seed = 7,
                hitter = settings,
            )
        val trained = runEmbedding(options.copy(modelOutput = path))
        val restored =
            runEmbedding(
                options.copy(
                    train = reordered.toString(),
                    seed = 333,
                    hitter = settings.copy(neighbors = 2),
                    modelInput = path,
                ),
            )
        assertEquals(trained, restored)
    }

    @Test
    fun xkeLoadsTransEFromSharedModelOutput(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val checkpoint = directory.resolve("transe.params").toString()
        val args =
            arrayOf(
                "--model",
                "transe",
                "--train",
                train,
                "--valid",
                valid,
                "--test",
                test,
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--seed",
                "42",
            )
        val options = parseEmbeddingOptions(args)

        fun tables(run: EmbeddingRunOptions): List<FloatArray> {
            val weights = mutableListOf<FloatArray>()
            capture {
                runEmbedding(run, afterTraining = { block, _ ->
                    val transe = block as TransE
                    weights.add(transe.getEntities().toFloatArray())
                    weights.add(transe.getEdges().toFloatArray())
                })
            }
            return weights
        }
        val trained = tables(options.copy(modelOutput = Path.of(checkpoint)))
        val restored = tables(options.copy(modelInput = Path.of(checkpoint), seed = 7))
        assertArrayEquals(trained[0], restored[0], 0f)
        assertArrayEquals(trained[1], restored[1], 0f)
        val loaded = capture { RunXkeTrue.main(args + arrayOf("--teacher-input", checkpoint)) }
        assertTrue(loaded.contains("Loaded XKE teacher from "), loaded)
        assertTrue(loaded.contains("XKE-TRUE test XkeMetrics"), loaded)
    }

    @Test
    fun xkePredCliBuildsGraphAndReportsTestMetrics(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val output =
            capture {
                RunXkePred.main(
                    arrayOf(
                        "--model",
                        "complex",
                        "--train",
                        train,
                        "--valid",
                        valid,
                        "--test",
                        test,
                        "--epochs",
                        "1",
                        "--device",
                        "cpu",
                        "--seed",
                        "42",
                        "--neighbors",
                        "2",
                    ),
                )
            }
        assertTrue(output.contains("XKE-PRED graph candidates="), output)
        assertTrue(output.contains("XKE-PRED test XkeMetrics"), output)
        assertTrue(output.contains("XKE-PRED timing workers=8"), output)
    }

    @Test
    fun xkeCliRunsWithDefaultAndDistanceBasedTeachers(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val args =
            arrayOf(
                "--train",
                train,
                "--valid",
                valid,
                "--test",
                test,
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--seed",
                "42",
            )
        val defaultOutput = capture { RunXkeTrue.main(args) }
        assertTrue(defaultOutput.contains("XKE-TRUE teacher complex"), defaultOutput)
        assertTrue(defaultOutput.contains("XKE-TRUE test XkeMetrics"), defaultOutput)
        assertTrue(defaultOutput.contains("XKE-TRUE timing workers=8"), defaultOutput)
        val transeOutput = capture { RunXkeTrue.main(args + arrayOf("--model", "transe", "--path-workers", "1")) }
        assertTrue(transeOutput.contains("XKE-TRUE teacher transe"), transeOutput)
        assertTrue(transeOutput.contains("XKE-TRUE test XkeMetrics"), transeOutput)
        assertTrue(transeOutput.contains("XKE-TRUE timing workers=1"), transeOutput)
        assertThrows(IllegalArgumentException::class.java) {
            RunXkeTrue.main(args + arrayOf("--model", "hitter"))
        }
    }

    @Test
    fun distMultMatryoshkaReportsFourWidthsThroughCli(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val output =
            capture {
                RunEmbedding.main(
                    arrayOf(
                        "--model",
                        "distmult-matryoshka",
                        "--train",
                        train,
                        "--valid",
                        valid,
                        "--test",
                        test,
                        "--epochs",
                        "2",
                        "--device",
                        "cpu",
                    ),
                )
            }
        for (split in listOf("valid", "test")) {
            for (side in listOf("head", "tail")) {
                for (dimension in listOf(16, 32, 64, 128)) {
                    val result = output.lineSequence().single { it.startsWith("$split filtered $side totalDim=$dimension ") }
                    assertTrue(result.contains("MRR=") && result.contains("HIT@10="), result)
                }
            }
        }
    }

    @Test
    fun kotlinApiRejectsNonPositiveGraphBatchSize(
        @TempDir directory: Path,
    ) {
        val options =
            EmbeddingRunOptions(
                model = "kgap",
                train = splits(directory)[0],
                device = Device.cpu(),
                kgap =
                    KGaPRunOptions(
                        entityDescriptions = directory.resolve("entities.tsv"),
                        relationDescriptions = directory.resolve("relations.tsv"),
                        bundle = directory,
                        graphBatchSize = 0,
                    ),
            )
        val error = assertThrows(IllegalArgumentException::class.java) { runEmbedding(options) }
        assertEquals("KGaP graph batch size must be positive.", error.message)
    }

    @Test
    fun transeCheckpointCanInitializeTransDThroughCli(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n1\t0\t2\n")
        val changed = Files.writeString(directory.resolve("changed.tsv"), "1\t0\t0\n0\t0\t2\n")
        val checkpoint = directory.resolve("transe.params")

        fun arguments(
            model: String,
            path: Path,
            option: String,
        ) = arrayOf("--model", model, "--train", path.toString(), "--epochs", "1", "--device", "cpu", option, checkpoint.toString())

        capture { RunEmbedding.main(arguments("transe", train, "--model-output")) }
        val result = capture { RunEmbedding.main(arguments("transd", train, "--transd-init-transe")) }
        assertTrue(result.contains("train filtered head") && result.contains("train filtered tail"), result)
        val failure =
            assertThrows(IllegalArgumentException::class.java) {
                RunEmbedding.main(arguments("transd", changed, "--transd-init-transe"))
            }
        assertTrue(failure.message.orEmpty().contains("different training split or ID mapping"))
    }

    @Test
    fun kgapCliTrainsRanksAndExports(
        @TempDir directory: Path,
    ) {
        val splits = splits(directory)
        val entities = Files.writeString(directory.resolve("entities.tsv"), "0\talpha\n1\tbeta\n2\tgamma\n3\tdelta\n")
        val relations = Files.writeString(directory.resolve("relations.tsv"), "0\tjoins\n1\tlinked\n")
        val bundle = Path.of(requireNotNull(javaClass.getResource("/kgap-tiny/encoder/config.json")).toURI()).parent.parent
        val output = Files.writeString(directory.resolve("graph.params"), "previous export")

        val args =
            arrayOf(
                "--model",
                "kgap",
                "--train",
                splits[0],
                "--valid",
                splits[1],
                "--test",
                splits[2],
                "--entities",
                entities.toString(),
                "--relations",
                relations.toString(),
                "--bundle",
                bundle.toString(),
                "--graph-epochs",
                "1",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--graph-batch-size",
                "3",
                "--width",
                "4",
                "--prefix-length",
                "1",
                "--graph-scorer",
                "transe",
                "--device",
                "cpu",
                "--rank",
                "raw",
                "--seed",
                "42",
            )
        val raw = capture { RunEmbedding.main(args + arrayOf("--model-output", output.toString())) }
        val restored = capture { RunEmbedding.main(args + arrayOf("--model-input", output.toString())) }
        assertTrue(restored.contains("Loaded model from "), restored)
        assertTrue(!restored.contains("DKGL epoch") && !restored.contains("Prompt epoch"), restored)
        assertEquals(
            raw.lineSequence().filter { " raw " in it }.toList(),
            restored.lineSequence().filter { " raw " in it }.toList(),
        )
        val originalDescriptions = Files.readString(entities)
        Files.writeString(entities, originalDescriptions.replace("alpha", "epsilon"))
        try {
            val incompatible =
                assertThrows(IllegalArgumentException::class.java) {
                    RunEmbedding.main(args + arrayOf("--model-input", output.toString()))
                }
            assertTrue(incompatible.message.orEmpty().contains("descriptions, decoder files or prefix length differ"))
        } finally {
            Files.writeString(entities, originalDescriptions)
        }
        val changedBundle = directory.resolve("changed-backbones")
        val changedDecoder = Files.createDirectories(changedBundle.resolve("decoder"))
        Files.list(bundle.resolve("decoder")).use { paths ->
            paths.forEach { path -> Files.copy(path, changedDecoder.resolve(path.fileName)) }
        }
        val decoderConfig = changedDecoder.resolve("config.json")
        Files.writeString(decoderConfig, Files.readString(decoderConfig) + "\n")
        val changedDecoderArgs = args.copyOf().also { it[it.indexOf("--bundle") + 1] = changedBundle.toString() }
        val incompatibleDecoder =
            assertThrows(IllegalArgumentException::class.java) {
                RunEmbedding.main(changedDecoderArgs + arrayOf("--model-input", output.toString()))
            }
        assertTrue(incompatibleDecoder.message.orEmpty().contains("descriptions, decoder files or prefix length differ"))
        val indexedBundle = directory.resolve("indexed-backbones")
        val indexedDecoder = Files.createDirectories(indexedBundle.resolve("decoder"))
        val indexedEncoder = Files.createDirectories(indexedBundle.resolve("encoder"))
        for ((source, target) in listOf(bundle.resolve("encoder") to indexedEncoder, bundle.resolve("decoder") to indexedDecoder)) {
            Files.list(source).use { paths -> paths.forEach { path -> Files.copy(path, target.resolve(path.fileName)) } }
        }
        val shard = Files.move(indexedDecoder.resolve("model.safetensors"), indexedDecoder.resolve("decoder.weights"))
        Files.writeString(
            indexedDecoder.resolve("model.safetensors.index.json"),
            """{"weight_map":{"model.embed_tokens.weight":"decoder.weights"}}""",
        )
        val indexedArgs = args.copyOf().also { it[it.indexOf("--bundle") + 1] = indexedBundle.toString() }
        val indexedOutput = directory.resolve("indexed.params").toString()
        capture { RunEmbedding.main(indexedArgs + arrayOf("--model-output", indexedOutput)) }
        capture { RunEmbedding.main(indexedArgs + arrayOf("--model-input", indexedOutput)) }
        val shardBytes = Files.readAllBytes(shard)
        shardBytes[shardBytes.lastIndex] = (shardBytes.last().toInt() xor 1).toByte()
        Files.write(shard, shardBytes)
        val incompatibleShard =
            assertThrows(IllegalArgumentException::class.java) {
                RunEmbedding.main(indexedArgs + arrayOf("--model-input", indexedOutput))
            }
        assertTrue(incompatibleShard.message.orEmpty().contains("descriptions, decoder files or prefix length differ"))
        assertTrue(raw.contains("valid raw head {MRR="), raw)
        assertTrue(raw.contains("test raw tail {MRR="), raw)
        assertTrue(Files.size(output) > "previous export".length)

        val promptOutput = directory.resolve("prompt.params")
        val testOnlyArgs =
            args.copyOf().also { it[it.indexOf("--rank") + 1] = "filtered" } + arrayOf("--test-only", "true")
        val filtered = capture { RunEmbedding.main(testOnlyArgs + arrayOf("--output", promptOutput.toString())) }
        assertTrue(filtered.contains("test filtered head {MRR="), filtered)
        assertTrue(!filtered.contains("valid filtered"), filtered)
        assertTrue(Files.size(promptOutput) > 0)

        val exportFailure =
            capture {
                assertThrows(IOException::class.java) {
                    RunEmbedding.main(testOnlyArgs + arrayOf("--output", directory.toString()))
                }
            }
        assertTrue(exportFailure.contains("test filtered head {MRR="), exportFailure)
        Files.list(directory).use { paths ->
            assertTrue(paths.noneMatch { it.fileName.toString().startsWith(".kgap-") })
        }
    }

    @Test
    fun commonCliPreservesCustomizEAndRotatESettings(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val data = arrayOf("--train", train, "--valid", valid, "--test", test, "--device", "cpu")
        val customize =
            capture {
                RunEmbedding.main(data + arrayOf("--model", "customize", "--epochs", "1", "--dimensions", "2,4", "--batch-size", "2"))
            }
        assertTrue(customize.contains("valid filtered head {MRR="), customize)
        assertTrue(customize.contains("test filtered tail {MRR="), customize)
        assertTrue(customize.contains("Selected dimensions"), customize)

        val adae =
            capture {
                RunEmbedding.main(data + arrayOf("--model", "adae", "--epochs", "1", "--embedding-dim", "4", "--batch-size", "2"))
            }
        assertTrue(adae.contains("valid filtered head {MRR="), adae)
        assertTrue(adae.contains("test filtered tail {MRR="), adae)
        assertTrue(adae.contains("Selected dimensions"), adae)

        val rotate =
            capture {
                RunEmbedding.main(
                    data +
                        arrayOf(
                            "--model",
                            "rotate",
                            "--epochs",
                            "2",
                            "--embedding-dim",
                            "4",
                            "--gamma",
                            "12",
                            "--temperature",
                            "1",
                            "--negatives",
                            "4",
                            "--batch-size",
                            "2",
                            "--learning-rate",
                            "0.001",
                        ),
                )
            }
        assertTrue(rotate.contains("Validation epoch 2 filtered MRR"), rotate)
        assertTrue(rotate.lineSequence().any { it.startsWith("test filtered head ") && "MR=" in it }, rotate)
    }

    @Test
    fun matryoshkaCliReportsIdenticalRanksWithSharedOrSeparateScoring(
        @TempDir directory: Path,
    ) {
        val (train, valid, test) = splits(directory)
        val args =
            arrayOf(
                "--model",
                "rotate-matryoshka",
                "--device",
                "cpu",
                "--epochs",
                "2",
                "--seed",
                "42",
                "--train",
                train,
                "--valid",
                valid,
                "--test",
                test,
                "--mrl-eval-prefix",
                "true",
            )
        val reused = capture { RunEmbedding.main(args + arrayOf("--mrl-reuse-scores", "true")) }
        val separate = capture { RunEmbedding.main(args + arrayOf("--mrl-reuse-scores", "false")) }
        val metrics = reused.lines().filter { it.startsWith("test filtered ") || it.startsWith("valid filtered ") }
        assertEquals(8, metrics.size)
        for (width in listOf(200, 400)) {
            assertTrue(metrics.any { it.startsWith("test filtered head totalDim=$width ") }, reused)
            assertTrue(metrics.any { it.startsWith("test filtered tail totalDim=$width ") }, reused)
        }
        assertEquals(metrics, separate.lines().filter { it.startsWith("test filtered ") || it.startsWith("valid filtered ") })
        val fullOnly = capture { RunEmbedding.main(args.dropLast(2).toTypedArray()) }
        assertTrue(fullOnly.lines().any { it.startsWith("test filtered head {") }, fullOnly)
        assertThrows(IllegalArgumentException::class.java) {
            parseEmbeddingOptions(arrayOf("--model", "rotate", "--mrl-eval-prefix", "true"))
        }
    }

    @Test
    fun helpAndMalformedModelOptions() {
        val help = capture { RunEmbedding.main(arrayOf("--help")) }
        assertTrue(help.contains("KGaP: --entities") && help.contains("CustomizE: [--dimensions"), help)
        for (removedModel in listOf("fast-transe", "fast-rescal", "fast-lineare")) {
            val error =
                assertThrows(IllegalArgumentException::class.java) {
                    RunEmbedding.main(arrayOf("--model", removedModel))
                }
            assertTrue(error.message.orEmpty().startsWith("Unknown model $removedModel."), error.message)
        }
        for (args in listOf(
            arrayOf("--model"),
            arrayOf("--model", "kgap"),
            arrayOf("--model", "transe", "--dimensions", "2,4"),
            arrayOf("--model", "transe", "--model", "transe"),
            arrayOf("--model", "--epochs"),
        )) {
            assertThrows(IllegalArgumentException::class.java) { parseEmbeddingOptions(args) }
        }
    }

    private fun splits(directory: Path): Array<String> =
        arrayOf(
            Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n1\t1\t2\n").toString(),
            Files.writeString(directory.resolve("valid.tsv"), "0\t0\t2\n").toString(),
            Files.writeString(directory.resolve("test.tsv"), "1\t1\t3\n").toString(),
        )

    private fun capture(action: () -> Unit): String {
        val original = System.out
        val output = ByteArrayOutputStream()
        PrintStream(output, true, Charsets.UTF_8).use { stream ->
            try {
                System.setOut(stream)
                action()
            } finally {
                System.setOut(original)
            }
        }
        return output.toString(Charsets.UTF_8)
    }
}
