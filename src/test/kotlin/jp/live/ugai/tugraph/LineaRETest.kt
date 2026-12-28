package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.LineaRERunOptions
import jp.live.ugai.tugraph.demo.runEmbedding
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class LineaRETest {
    @Test
    fun seededTrainingUpdatesBothSlopesAndClearsGradients() {
        val options =
            EmbeddingRunOptions(
                "lineare",
                epochs = 2,
                device = Device.cpu(),
                seed = 42,
                lineare = LineaRERunOptions(dimension = 8, numNegatives = 2, batchSize = 2),
            )

        fun slopes(): List<FloatArray> {
            val result = mutableListOf<FloatArray>()
            runEmbedding(options, afterTraining = { block, _ ->
                for (name in listOf("headSlopes", "tailSlopes")) {
                    val weight = block.parameters.get(name).array
                    assertTrue(weight.gradient.use { gradient -> gradient.toFloatArray().all { it == 0f } })
                    result.add(weight.toFloatArray())
                }
            })
            return result
        }
        val first = slopes()
        val second = slopes()
        for ((initial, repeated) in first.zip(second)) {
            assertTrue(initial.any { it != 0f })
            assertArrayEquals(initial, repeated, 1e-6f)
        }
    }

    @Test
    fun scoresIndependentHeadAndTailSlopesWithRelationBias() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val input = manager.create(longArrayOf(0, 0, 1), Shape(1, 3))
            val model = LineaRE(2, 1, 2)
            model.initialize(manager, DataType.FLOAT32, input.shape)
            model.parameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 3f, 4f))
            model.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0.5f, 1f))
            model.parameters
                .get("headSlopes")
                .array
                .set(floatArrayOf(2f, -1f))
            model.parameters
                .get("tailSlopes")
                .array
                .set(floatArrayOf(-1f, 0.5f))
            model.forward(ParameterStore(manager, false), NDList(input), false).use { outputs ->
                assertEquals(8.5f, outputs.singletonOrThrow().getFloat(0), 1e-6f)
            }
        }
    }
}
