package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ConvKBScoreTest {
    @Test
    fun initializesEveryWeightWithinTheUniformBound() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val dimension = 32L
            val bound = 1f / kotlin.math.sqrt(dimension.toFloat())
            val block = ConvKB(32, 8, dimension)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            for (name in listOf("entities", "relations", "kernel", "outputWeights")) {
                val weights =
                    block.parameters
                        .get(name)
                        .array
                        .toFloatArray()
                assertTrue(weights.all { it in -bound..bound }, "$name must be initialized within ±$bound")
            }
        }
    }

    @Test
    fun matchesHandCalculatedScore() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = ConvKB(2, 1, 2, filters = 2)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 5f, 6f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(3f, 4f))
            block.parameters
                .get("kernel")
                .array
                .set(floatArrayOf(1f, 2f, 3f, -1f, 0f, 1f))
            block.parameters
                .get("outputWeights")
                .array
                .set(floatArrayOf(2f, 3f, 7f, 11f))
            block.parameters
                .get("bias")
                .array
                .set(floatArrayOf(-23f, 1f))
            val score = block.forward(ParameterStore(manager, false), NDList(input), false).singletonOrThrow()
            assertEquals(105f, score.getFloat(0), 1e-5f)
        }
    }

    @Test
    fun logisticLossUsesPointwiseLabels() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = ConvKB(2, 1, 2, filters = 2)
            val positive = manager.create(floatArrayOf(2f))
            val negative = manager.create(floatArrayOf(-2f, 0f), Shape(1, 2))
            val expected = ((2 * kotlin.math.ln1p(kotlin.math.exp(-2.0)) + kotlin.math.ln(2.0)) / 3).toFloat()
            block.trainingLoss(positive, negative).use { assertEquals(expected, it.getFloat(0), 1e-6f) }
        }
    }
}
