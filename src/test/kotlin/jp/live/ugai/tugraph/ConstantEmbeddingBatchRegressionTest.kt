package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream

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

    @Test
    fun exposesConstantIndexAndHasNoSerializedParameters() {
        NDManager.newBaseManager().use { manager ->
            val block = ConstantEmbedding2(manager.create(floatArrayOf(1f, 2f)))
            assertTrue(block.hasItem("x"))
            assertEquals(0L, block.embed("x"))
            assertTrue(block.unembed(0).isEmpty)
            assertArrayEquals(byteArrayOf(), block.encode("x"))
            assertNull(block.decode(byteArrayOf()))
            assertArrayEquals(arrayOf(Shape(3, 4, 2)), block.getOutputShapes(arrayOf(Shape(3, 4))))
            val bytes = ByteArrayOutputStream()
            DataOutputStream(bytes).use(block::saveParameters)
            assertEquals(0, bytes.size())
            DataInputStream(ByteArrayInputStream(bytes.toByteArray())).use { block.loadParameters(manager, it) }
        }
    }

    @Test
    fun runsMigratedExamples() {
        Class.forName("jp.live.ugai.tugraph.ConstantEmbedding2Kt").getMethod("main").invoke(null)
        Class.forName("jp.live.ugai.tugraph.TransformerEncoderExampleKt").getMethod("main").invoke(null)
    }
}
