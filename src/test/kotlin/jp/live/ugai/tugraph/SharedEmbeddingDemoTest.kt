package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import jp.live.ugai.tugraph.demo.EmbeddingDataset
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.buildTriplesInfo
import jp.live.ugai.tugraph.demo.embeddingEvaluator
import jp.live.ugai.tugraph.demo.embeddingModels
import jp.live.ugai.tugraph.demo.embeddingOptimizer
import jp.live.ugai.tugraph.demo.evaluateEmbeddingSplits
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Files
import java.nio.file.Path

class SharedEmbeddingDemoTest {
    @Test
    fun distMultMatryoshkaUpdatesWeightsAndMatchesParallelEvaluation() {
        val options = EmbeddingRunOptions("distmult-matryoshka", epochs = 1, device = Device.cpu(), seed = 42)
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val triples = manager.create(longArrayOf(0, 0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 0), Shape(4, TRIPLE))
            val block = DistMult(4, 1, 128)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            val initialRelations = block.getEdges().toFloatArray()
            Model.newInstance("distmult-matryoshka", manager.device).use { model ->
                model.block = block
                val config =
                    DefaultTrainingConfig(Loss.l1Loss())
                        .optOptimizer(embeddingOptimizer(block))
                        .optDevices(arrayOf(manager.device))
                newTrainer(model, config, Shape(1, TRIPLE)).use { trainer ->
                    EmbeddingTrainer(manager.newSubManager(), triples, 4, trainer, 1, enableMatryoshka = true).use {
                        it.training(1)
                    }
                }
                assertTrue(!initialRelations.contentEquals(block.getEdges().toFloatArray()))
            }
        }

        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val train = (0L until 16L).flatMap { listOf(it, 0L, 0L) }.toLongArray()
            val test = (0L until 16L).flatMap { listOf(it, 0L, 1L) }.toLongArray()
            val data =
                EmbeddingDataset(
                    buildTriplesInfo(manager.create(train, Shape(16, TRIPLE))),
                    null,
                    buildTriplesInfo(manager.create(test, Shape(16, TRIPLE))),
                )
            val block = DistMult(data.numEntities, data.numRelations, 128)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            Model.newInstance("distmult-matryoshka", manager.device).use { model ->
                model.block = block
                TriplePredictor(model).use { predictor ->
                    for (dimension in block.matryoshkaDimensions) {
                        val parallel = evaluateEmbeddingSplits(model, manager, predictor, data, data.evaluationSplits(), options, dimension)
                        val sequential =
                            evaluateEmbeddingSplits(
                                model,
                                manager,
                                predictor,
                                data,
                                data.evaluationSplits(),
                                options.copy(parallelEvaluation = false),
                                dimension,
                            )
                        assertEquals(sequential, parallel, "embedding width $dimension")
                    }
                }
            }
        }
    }

    @Test
    fun parsesDocumentedGpuDeviceWithoutInitializingCuda() {
        assertEquals(Device.gpu(0), parseEmbeddingOptions(arrayOf("--model", "rotate", "--device", "gpu:0")).device)
        assertThrows(IllegalArgumentException::class.java) {
            parseEmbeddingOptions(arrayOf("--model", "rotate", "--device", "gpu:-1"))
        }
    }

    @Test
    fun modelsWithoutExtraAssetsCanTrainAndRank() {
        assertEquals(32, embeddingModels.size)
        for (model in embeddingModels - setOf("kgap", "customize", "pairre", "rescal", "hitter", "autosf")) {
            val options = EmbeddingRunOptions(model, epochs = 1, device = Device.cpu())
            val result =
                runEmbedding(options, afterTraining = { block, _ ->
                    assertTrue(block.parameters.values().isNotEmpty(), model)
                    if (model == "distmult-128" || model == "distmult-matryoshka") {
                        assertEquals(128L, (block as DistMult).dim, model)
                    }
                    for (parameter in block.parameters.values()) {
                        assertEquals(DataType.FLOAT32, parameter.array.dataType, "$model ${parameter.name}")
                    }
                })
            val dimensions = if (model == "distmult-matryoshka") listOf(16L, 32L, 64L, 128L) else listOf(null)
            assertEquals(dimensions, result.map { it.totalEmbeddingDimension }, model)
            for (ranking in result) {
                assertEquals(EvaluationSplit.TRAIN, ranking.split, model)
                assertTrue(ranking.head.getValue("MRR").isFinite() && ranking.tail.getValue("MRR").isFinite(), model)
            }
        }
    }

    @Test
    fun customizEUsesCommonSplitsAndRawRanking(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.csv"), "0,0,1\n1,0,2\n")
        val valid = Files.writeString(directory.resolve("valid.tsv"), "0\t0\t2\n")
        val test = Files.writeString(directory.resolve("test.tsv"), "1\t0\t3\n")
        val options =
            parseEmbeddingOptions(
                arrayOf(
                    "--model",
                    "customize",
                    "--train",
                    train.toString(),
                    "--valid",
                    valid.toString(),
                    "--test",
                    test.toString(),
                    "--device",
                    "cpu",
                    "--epochs",
                    "1",
                    "--dimensions",
                    "2,4",
                    "--batch-size",
                    "2",
                    "--rank",
                    "raw",
                ),
            )
        val results = runEmbedding(options)
        assertEquals(listOf(EvaluationSplit.VALID, EvaluationSplit.TEST), results.map { it.split })
        assertTrue(results.all { !it.filtered && it.head.getValue("MRR").isFinite() && it.tail.getValue("HIT@3").isFinite() })
    }

    @Test
    fun parsesKGaPAssetsAndStageSettings() {
        val args =
            arrayOf(
                "--model",
                "kgap",
                "--entities",
                "entities.tsv",
                "--relations",
                "relations.tsv",
                "--bundle",
                "backbones",
                "--output",
                "model.params",
                "--graph-epochs",
                "3",
                "--epochs",
                "2",
            )
        val options = parseEmbeddingOptions(args)
        val kgap = requireNotNull(options.kgap)
        assertEquals(Path.of("backbones"), kgap.bundle)
        assertEquals(Path.of("model.params"), kgap.output)
        assertEquals(3, kgap.graphEpochs)
        assertEquals(2, options.epochs)
        assertEquals(null, options.kgap?.graphBatchSize)
        val tuned = requireNotNull(parseEmbeddingOptions(args + arrayOf("--graph-batch-size", "512")).kgap)
        assertEquals(512, tuned.graphBatchSize)
        assertEquals(options.kgap?.batchSize, tuned.batchSize)
        assertThrows(IllegalArgumentException::class.java) { parseEmbeddingOptions(args + arrayOf("--graph-batch-size", "0")) }
        assertThrows(IllegalArgumentException::class.java) { parseEmbeddingOptions(args + arrayOf("--dimensions", "2,4")) }
    }

    @Test
    fun optimizedAndGenericRankersUseTheSameExternalFilter() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            manager.create(floatArrayOf(0f, 1f, 2f), Shape(3, 1)).use { it.copyTo(block.getEntities()) }
            manager.zeros(Shape(1, 1)).use { it.copyTo(block.getEdges()) }
            val queries = listOf(longArrayOf(0, 0, 2))
            val known = listOf(longArrayOf(0, 0, 1))
            Model.newInstance("transe", manager.device).use { model ->
                model.block = block
                TriplePredictor(model).use { predictor ->
                    for ((filtered, expected) in listOf(false to (1f / 3f), true to 0.5f)) {
                        val generic =
                            ResultEval(
                                queries,
                                manager.newSubManager(),
                                predictor,
                                3,
                                filtered = filtered,
                                knownTriples = known,
                            ).use { it.getTailResult() }
                        embeddingEvaluator(queries, manager.newSubManager(), predictor, 3, block, filtered, known).use {
                            assertEquals(expected, it.getTailResult().getValue("MRR"), 1e-6f)
                            assertEquals(generic, it.getTailResult())
                        }
                    }
                }
            }
        }
    }

    @Test
    fun splitsSupportMixedFileFormatsAndSeparateEvaluation(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.csv"), "0,0,1\n1,0,2\n").toString()
        val valid = Files.writeString(directory.resolve("valid.tsv"), "0\t0\t3\n").toString()
        val test = Files.writeString(directory.resolve("test.tsv"), "3\t1\t1\n").toString()
        val options = EmbeddingRunOptions("transd", train, valid, test, epochs = 1, device = Device.cpu())
        val results = runEmbedding(options)
        assertEquals(listOf(EvaluationSplit.VALID, EvaluationSplit.TEST), results.map { it.split })
        assertTrue(results.all { it.filtered && it.head.getValue("MRR").isFinite() && it.tail.getValue("MRR").isFinite() })
        assertThrows(IllegalArgumentException::class.java) { runEmbedding(options.copy(test = valid)) }
    }
}
