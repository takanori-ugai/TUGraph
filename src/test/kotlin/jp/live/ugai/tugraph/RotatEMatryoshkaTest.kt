package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.eval.ResultEvalRotatE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.rotateLoss
import jp.live.ugai.tugraph.train.rotateReusedMatryoshkaLoss
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class RotatEMatryoshkaTest {
    @Test
    fun reusedDistancesMatchSeparateScoresLossAndGradients() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = RotatE(4, 1, DIMENSION, matryoshka = RotatEMatryoshkaOptions())
            val positive = manager.create(longArrayOf(0, 0, 1, 2, 0, 3), Shape(2, TRIPLE))
            val negative = manager.create(longArrayOf(0, 0, 2, 0, 0, 3, 1, 0, 3, 0, 0, 3), Shape(4, TRIPLE))
            block.initialize(manager, DataType.FLOAT32, positive.shape)
            val store = ParameterStore(manager, false)
            val parameters = listOf(block.getEntities(), block.getEdges())
            val inputs = listOf(positive, negative, positive, negative)
            val dims = listOf(400L, 400L, 200L, 200L)
            val expected =
                manager.engine.newGradientCollector().use { collector ->
                    NDList(inputs.zip(dims).map { (input, dim) -> block.score(input, parameters[0], parameters[1], dim) }).use { scores ->
                        val prefix = rotateLoss(block, scores[2], scores[3].reshape(2, 2)).mul(0.3f)
                        val full = rotateLoss(block, scores[0], scores[1].reshape(2, 2)).mul(0.7f)
                        val loss = prefix.add(full).mean()
                        collector.backward(loss)
                        scores.map { it.toFloatArray() } to loss.getFloat()
                    }
                }
            val gradients =
                parameters.map { parameter ->
                    parameter.gradient.use {
                        val values = it.toFloatArray()
                        it.muli(0f)
                        values
                    }
                }
            manager.engine.newGradientCollector().use { collector ->
                block.forward(store, NDList(positive, negative), true).use { scores ->
                    assertEquals(scores.map { it.shape }, block.getOutputShapes(arrayOf(positive.shape, negative.shape)).toList())
                    for ((reference, actual) in expected.first.zip(scores)) assertArrayEquals(reference, actual.toFloatArray(), 1e-5f)
                    rotateReusedMatryoshkaLoss(block, scores, 2).mean().use { loss ->
                        assertEquals(expected.second, loss.getFloat(), 1e-5f)
                        collector.backward(loss)
                    }
                }
            }
            for ((parameter, reference) in parameters.zip(gradients)) {
                parameter.gradient.use { assertArrayEquals(reference, it.toFloatArray(), 1e-5f) }
            }
        }
    }

    @Test
    fun filteredPrefixRanksUsePrefixScoresForOtherKnownAnswers() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = RotatE(4, 1, 2)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            block.getEntities().set(floatArrayOf(0f, 0f, 0f, 0f, 2f, 0f, 0f, 0f, 1f, 100f, 0f, 0f, 3f, 0f, 0f, 0f))
            block.getEdges().set(floatArrayOf(0f, 0f))
            Model.newInstance("rotate", Device.cpu()).use { model ->
                model.block = block
                TriplePredictor(model).use { predictor ->
                    val queries = listOf(longArrayOf(0, 0, 1))
                    ResultEvalRotatE(
                        queries,
                        manager.newSubManager(),
                        predictor,
                        4,
                        block,
                        filtered = true,
                        knownTriples = queries + listOf(longArrayOf(0, 0, 2)),
                        totalDimension = 2,
                    ).use { assertEquals(0.5f, it.getTailResult()["MRR"]) }
                }
            }
        }
    }

    @Test
    fun commonRunnerEvaluatesBothWidths() {
        val settings =
            parseEmbeddingOptions(
                arrayOf(
                    "--model",
                    "rotate-matryoshka",
                    "--device",
                    "cpu",
                    "--epochs",
                    "1",
                    "--seed",
                    "42",
                    "--mrl-eval-prefix",
                    "true",
                ),
            )
        val results = runEmbedding(settings)
        assertEquals(listOf(200L, 400L), results.map { it.totalEmbeddingDimension })
        assertTrue(results.all { it.split == EvaluationSplit.TRAIN && it.filtered })
        for (result in results) {
            assertTrue(result.head.getValue("MRR") in 0f..1f)
            assertTrue(result.tail.getValue("MRR") in 0f..1f)
        }
    }
}
