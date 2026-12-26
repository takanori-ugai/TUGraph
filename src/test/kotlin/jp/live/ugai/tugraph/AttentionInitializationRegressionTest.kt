package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test

class AttentionInitializationRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = HyperComplEx(3, 1, 2)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            block.getAttention().set(NDIndex(":, :"), 0.25f)
            val before = block.getAttention().toFloatArray()
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            assertArrayEquals(before, block.getAttention().toFloatArray())
        }
    }
}
