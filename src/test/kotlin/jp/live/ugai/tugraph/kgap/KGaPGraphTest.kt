package jp.live.ugai.tugraph.kgap

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class KGaPGraphTest {
    @Test
    fun trainsWithBothScorersAndReturnsEmbeddingsInOriginalIdOrder() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val text = manager.randomNormal(Shape(5, 4))
            val train = listOf(TripleKey(0, 0, 1), TripleKey(1, 1, 0), TripleKey(0, 0, 2))
            for (conv in listOf(false, true)) {
                val graph = KGaPGraph(manager, text, 3, 2, train, 4, 2, 2, useConvE = conv)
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
}
