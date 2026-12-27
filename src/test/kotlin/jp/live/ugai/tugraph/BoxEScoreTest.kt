package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import kotlin.math.tanh

class BoxEScoreTest {
    @Test
    fun scoresTheOppositeBumpsUsingTheInsideAndOutsideDistance() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = BoxE(2, 1, dimension = 1)
            val shape = Shape(1, TRIPLE)
            block.initialize(manager, DataType.FLOAT32, shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(0f, 0f))
            block.parameters
                .get("bumps")
                .array
                .set(floatArrayOf(0.7f, 0.2f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0f))
            block.parameters
                .get("tailCenter")
                .array
                .set(floatArrayOf(0.1f))
            block.parameters
                .get("headScale")
                .array
                .set(floatArrayOf(0f))
            block.parameters
                .get("tailScale")
                .array
                .set(floatArrayOf(0f))

            val headWidth = 1 + 2 * tanh(0.5)
            val headDistance = tanh(0.2) / headWidth
            val tailLower = tanh(-0.4)
            val tailUpper = tanh(0.6)
            val tailWidth = 1 + tailUpper - tailLower
            val tailCenter = (tailLower + tailUpper) / 2
            val correction = (tailWidth - 1) / 2 * (tailWidth - 1 / tailWidth)
            val tailDistance = (tanh(0.7) - tailCenter) * tailWidth - correction
            val triples = manager.create(longArrayOf(0, 0, 1), shape)
            block.forward(ParameterStore(manager, false), NDList(triples), false).use { scores ->
                assertEquals((headDistance + tailDistance).toFloat(), scores.head().getFloat(0), 1e-6f)
            }
        }
    }
}
