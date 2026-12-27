package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.RescalRunOptions
import jp.live.ugai.tugraph.demo.rescalRank
import jp.live.ugai.tugraph.demo.runEmbedding
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class RescalTest {
    @Test
    fun asymmetricRelationScoresAllThreeQueryTypes() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = Rescal(2, 2, 2)
            val shape = Shape(1, TRIPLE)
            block.initialize(manager, DataType.FLOAT32, shape)
            block.directParameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 3f, 4f))
            block.directParameters
                .get("relations")
                .array
                .set(floatArrayOf(1f, 2f, 3f, 4f, 1f, 0f, 0f, 1f))
            val triple = manager.create(longArrayOf(0, 0, 1), shape)
            val store = ParameterStore(manager, false)
            block.forward(store, NDList(triple), false).use {
                assertArrayEquals(floatArrayOf(61f), it.head().toFloatArray())
            }
            val expected =
                mapOf(
                    RescalTarget.HEAD to floatArrayOf(61f, 133f),
                    RescalTarget.RELATION to floatArrayOf(61f, 11f),
                    RescalTarget.TAIL to floatArrayOf(27f, 61f),
                )
            for ((target, values) in expected) {
                block.candidates(store, triple, target).use { assertArrayEquals(values, it.toFloatArray()) }
            }
        }
    }

    @Test
    fun ranksTiesAndFiltersOtherKnownFacts() {
        val scores = floatArrayOf(3f, 2f, 2f, 1f)
        assertEquals(3, rescalRank(scores, 0, 4, 1, emptySet()))
        assertEquals(2, rescalRank(scores, 0, 4, 1, setOf(0L, 1L)))
    }

    @Test
    fun trainsAllConditionalsAndEvaluatesWithTheCommonRunner() {
        val result =
            runEmbedding(
                EmbeddingRunOptions(
                    "rescal",
                    epochs = 2,
                    seed = 42,
                    device = Device.cpu(),
                    rescal = RescalRunOptions(rank = 4, batchSize = 2, targets = RescalTarget.entries.toSet(), regularization = 0.01f),
                ),
            ).single()
        assertEquals(EvaluationSplit.TRAIN, result.split)
        assertTrue(result.filtered)
        for (metrics in listOf(result.head, result.tail)) assertTrue(metrics.getValue("MRR") in 0f..1f)
    }
}
