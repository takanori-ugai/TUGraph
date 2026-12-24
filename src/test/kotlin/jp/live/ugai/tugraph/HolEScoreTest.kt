package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class HolEScoreTest {
    @Test
    fun matchesHandCalculatedScore() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = HolE(2, 1, 3)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 3f, 4f, 7f, 6f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0f, 1f, 0f))
            val score = block.forward(ParameterStore(manager, false), NDList(input), false).singletonOrThrow()
            assertEquals(31f, score.getFloat(0), 1e-5f)
        }
    }
}
