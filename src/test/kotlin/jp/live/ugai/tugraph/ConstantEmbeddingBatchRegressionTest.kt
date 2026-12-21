package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class ConstantEmbeddingBatchRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val value = manager.create(floatArrayOf(1f, 2f))
            val block = ConstantEmbedding2(value)
            block.embed(manager, arrayOf("a", "b", "c")).use {
                assertEquals(Shape(3, 2), it.shape)
                assertArrayEquals(floatArrayOf(1f, 2f, 1f, 2f, 1f, 2f), it.toFloatArray())
            }
        }
    }
}
