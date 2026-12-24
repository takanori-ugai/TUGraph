package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class ConvEScoreTest {
    @Test
    fun batchAndIndividualPredictionsAgree() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = ConvE(2, 1, 6, gridHeight = 2, filters = 1)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            val second = manager.create(longArrayOf(0, 0, 0)).reshape(1, 3)
            val candidates = input.concat(second)
            val store = ParameterStore(manager, false)
            val scores = block.forward(store, NDList(candidates, input), false)
            val secondScore = block.forward(store, NDList(second), false).singletonOrThrow()
            assertEquals(Shape(2), scores[0].shape)
            assertEquals(Shape(1), scores[1].shape)
            assertEquals(scores[1].getFloat(0), scores[0].getFloat(0), 1e-5f)
            assertEquals(secondScore.getFloat(0), scores[0].getFloat(1), 1e-5f)
        }
    }
}
