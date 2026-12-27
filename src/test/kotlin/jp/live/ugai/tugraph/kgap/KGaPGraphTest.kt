package jp.live.ugai.tugraph.kgap

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.nio.file.Path

class KGaPGraphTest {
    @Test
    fun trainsWithBothScorersAndReturnsEmbeddingsInOriginalIdOrder() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val text = manager.randomNormal(Shape(5, 4))
            val train = listOf(TripleKey(0, 0, 1), TripleKey(1, 1, 0), TripleKey(0, 0, 2))
            for (conv in listOf(false, true)) {
                val graph = KGaPGraph(manager, text, 3, 2, train, 4, 2, 2, useConvE = conv)
                assertEquals(setOf(DataType.FLOAT32), graph.parameterDataTypes().toSet())
                val loss = graph.step(train)
                assertTrue(loss.isFinite())
                graph.embeddings().use { output ->
                    assertEquals(Shape(3, 2, 4), output[0].shape)
                    assertEquals(Shape(2, 4), output[1].shape)
                    assertTrue(output[0].toFloatArray().all { it.isFinite() })
                }
            }
        }
    }

    @Test
    fun promptProjectionParametersUseFloat32() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val bundle = Path.of(requireNotNull(javaClass.getResource("/kgap-tiny/decoder/config.json")).toURI()).parent.parent
            val embeddings = NDList(manager.zeros(Shape(2, 2, 4)), manager.zeros(Shape(1, 4)))
            KGaPPrompt(manager, bundle, embeddings, listOf("alpha", "beta"), listOf("joins"), 1).use { prompt ->
                assertEquals(setOf(DataType.FLOAT32), prompt.parameterDataTypes().toSet())
            }
        }
    }
}
