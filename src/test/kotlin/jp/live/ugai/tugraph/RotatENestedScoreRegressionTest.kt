package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import kotlin.math.sqrt

class RotatENestedScoreRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = RotatE(2, 1, 2)
            val entities = manager.create(floatArrayOf(1f, 2f, 3f, 4f, 0f, 0f, 0f, 0f), Shape(2, 4))
            val edges = manager.zeros(Shape(1, 2))
            val input = manager.create(longArrayOf(0, 0, 1), Shape(1, 3))
            block.score(input, entities, edges, 2).use { assertEquals(sqrt(10f), it.getFloat(0), 1e-6f) }
            block.score(input, entities, edges, 4).use { assertEquals(sqrt(10f) + sqrt(20f), it.getFloat(0), 1e-6f) }
        }
    }
}
