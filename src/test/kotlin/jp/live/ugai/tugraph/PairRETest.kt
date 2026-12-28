package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.runEmbedding
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class PairRETest {
    @Test
    fun matchesAuthorPairScores() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = PairRE(2, 1, 2)
            val actual = score(manager, block, floatArrayOf(3f, 0f, 0f, 4f), floatArrayOf(2f, 4f, 5f, 3f))
            assertEquals(1f, actual, 1e-6f)
        }
    }

    @Test
    fun trainsAndRanksThroughCommonRunner() {
        val model = "pairre"
        val args =
            arrayOf(
                "--model",
                model,
                "--$model-dimension",
                "8",
                "--batch-size",
                "2",
                "--epochs",
                "2",
                "--device",
                "cpu",
                "--seed",
                "42",
            )
        val options = parseEmbeddingOptions(args)
        val result =
            runEmbedding(options, afterTraining = { block, _ ->
                val weights = block.parameters.values()
                assertEquals(2, weights.size)
                assertTrue(weights.all { it.array.dataType == DataType.FLOAT32 })
            }).single()
        assertEquals(EvaluationSplit.TRAIN, result.split)
        assertTrue(result.filtered)
        for (metrics in listOf(result.head, result.tail)) {
            assertTrue(metrics.getValue("MRR") in 0f..1f)
            assertTrue(metrics.getValue("HIT@10") in 0f..1f)
        }
    }

    private fun score(
        manager: NDManager,
        model: TripleScoringBlock,
        entityWeights: FloatArray,
        relationWeights: FloatArray,
    ): Float {
        val shape = Shape(1, TRIPLE)
        model.initialize(manager, DataType.FLOAT32, shape)
        model.directParameters
            .get("entities")
            .array
            .set(entityWeights)
        model.directParameters
            .get("relations")
            .array
            .set(relationWeights)
        val input = manager.create(longArrayOf(0, 0, 1), shape)
        return model.forward(ParameterStore(manager, false), NDList(input), false).use { it.head().getFloat(0) }
    }
}
