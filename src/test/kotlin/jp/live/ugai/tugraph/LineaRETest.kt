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
import jp.live.ugai.tugraph.train.LineaREDirectionalBatch
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class LineaRETest {
    @Test
    fun fastTrainingMatchesStandardSlopesAndClearsGradients() {
        val options =
            EmbeddingRunOptions(
                "lineare",
                epochs = 2,
                device = Device.cpu(),
                seed = 42,
                lineare = LineaRERunOptions(dimension = 8, numNegatives = 2, batchSize = 2),
            )

        fun slopes(model: String): List<FloatArray> {
            val result = mutableListOf<FloatArray>()
            runEmbedding(options.copy(model = model), afterTraining = { block, _ ->
                for (name in listOf("headSlopes", "tailSlopes")) {
                    val weight = block.parameters.get(name).array
                    assertTrue(weight.gradient.use { gradient -> gradient.toFloatArray().all { it == 0f } })
                    result.add(weight.toFloatArray())
                }
            })
            return result
        }
        val first = slopes("lineare")
        val second = slopes("fast-lineare")
        for ((initial, repeated) in first.zip(second)) {
            assertTrue(initial.any { it != 0f })
            assertArrayEquals(initial, repeated, 1e-6f)
        }
    }

    @Test
    fun compactBatchesMatchOrdinaryScoringOnEitherSide() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val positive = longArrayOf(0, 0, 1, 1, 0, 2)
            val shape = Shape(2, 3)
            val block = LineaRE(3, 1, 2).also { it.reuseDirectionalScores = true }
            block.initialize(manager, DataType.FLOAT32, shape)
            block.parameters
                .get("headSlopes")
                .array
                .set(floatArrayOf(2f, -1f))
            block.parameters
                .get("tailSlopes")
                .array
                .set(floatArrayOf(-1f, 0.5f))
            val sample = manager.create(positive, shape)
            val store = ParameterStore(manager, false)
            val headCorruptions = longArrayOf(2, 0, 1, 0, 0, 2)
            val tailCorruptions = longArrayOf(0, 0, 2, 1, 0, 0)
            for (negatives in listOf(headCorruptions, tailCorruptions)) {
                val packed = checkNotNull(LineaREDirectionalBatch.pack(positive, negatives, 1))
                block.forward(store, NDList(sample, manager.create(negatives, shape)), true).use { full ->
                    block.forward(store, packed.inputs(manager), true).use { compact ->
                        assertArrayEquals(full[0].toFloatArray(), compact[0].toFloatArray(), 1e-6f)
                        assertArrayEquals(full[1].toFloatArray(), compact[1].toFloatArray(), 1e-6f)
                    }
                }
            }
            assertNull(LineaREDirectionalBatch.pack(positive, longArrayOf(2, 0, 1, 1, 0, 0), 1))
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
