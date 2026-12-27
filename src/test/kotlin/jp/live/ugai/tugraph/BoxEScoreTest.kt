package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.train.distanceNegativeSamplingLoss
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln1p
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

    @Test
    fun normalizesUnequalShapesAndDistinguishesDistanceOrders() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val shape = Shape(1, TRIPLE)
            val triples = manager.create(longArrayOf(0, 0, 1), shape)
            // Both points are inside. Geometric normalization yields extents (0.25, 1) and (1, 0.25).
            val headX = tanh(0.1) / (1 + 2 * tanh(0.25))
            val headY = tanh(0.2) / (1 + 2 * tanh(1.0))
            val tailX = tanh(0.3) / (1 + 2 * tanh(1.0))
            val tailY = tanh(0.15) / (1 + 2 * tanh(0.25))
            val expected = listOf(headX + headY + tailX + tailY, hypot(headX, headY) + hypot(tailX, tailY))
            for ((index, order) in listOf(1, 2).withIndex()) {
                val block = BoxE(2, 1, dimension = 2, distanceOrder = order)
                block.initialize(manager, DataType.FLOAT32, shape)
                for (name in listOf("entities", "relations", "tailCenter", "headScale", "tailScale")) {
                    val array = block.parameters.get(name).array
                    array.set(FloatArray(array.size().toInt()))
                }
                block.parameters
                    .get("bumps")
                    .array
                    .set(floatArrayOf(0.3f, 0.15f, 0.1f, 0.2f))
                block.parameters
                    .get("headShape")
                    .array
                    .set(floatArrayOf(1f, 4f))
                block.parameters
                    .get("tailShape")
                    .array
                    .set(floatArrayOf(9f, 2.25f))
                block.forward(ParameterStore(manager, false), NDList(triples), false).use { scores ->
                    assertEquals(expected[index].toFloat(), scores.head().getFloat(0), 1e-6f)
                }
            }
        }
    }

    @Test
    fun distanceLossWeightsNearerNegativesAtPositiveTemperature() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val positive = manager.create(floatArrayOf(1f))
            val negatives = manager.create(floatArrayOf(2f, 4f), Shape(1, 2))
            val positiveLoss = ln1p(exp(-2.0))
            val nearLoss = ln1p(exp(1.0))
            val farLoss = ln1p(exp(-1.0))
            val nearWeight = 1.0 / (1.0 + exp(-2.0))
            distanceNegativeSamplingLoss(3f, 0f, positive, negatives).use { loss ->
                assertEquals((positiveLoss + (nearLoss + farLoss) / 2.0).toFloat(), loss.getFloat(0), 1e-6f)
            }
            distanceNegativeSamplingLoss(3f, 1f, positive, negatives).use { loss ->
                val expected = positiveLoss + nearWeight * nearLoss + (1 - nearWeight) * farLoss
                assertEquals(expected.toFloat(), loss.getFloat(0), 1e-6f)
            }
        }
    }
}
