package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class LineaRETest {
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
