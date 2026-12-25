package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class QuatENestedScoreRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = QuatE(2, 1, 1)
            val entities = manager.create(floatArrayOf(0f, 1f, 0f, 0f, 1f, 0f, 0f, 0f), Shape(2, 4))
            val edges = manager.create(floatArrayOf(0f, 1f, 0f, 0f), Shape(1, 4))
            val input = manager.create(longArrayOf(0, 0, 1), Shape(1, 3))
            block.model(input, entities, edges).use { full ->
                matryoshkaQuatEScore(input, entities, edges, 1, 1).use {
                    assertEquals(-1f, full.getFloat(0))
                    assertEquals(full.getFloat(0), it.getFloat(0))
                }
            }
        }
    }
}
