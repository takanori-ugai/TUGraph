package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class TripleIdRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val model = TransE(2, 1, 1)
            model.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            for (triple in listOf(
                longArrayOf(-1, 0, 0),
                longArrayOf(0, -1, 0),
                longArrayOf(0, 0, -1),
                longArrayOf(2, 0, 0),
                longArrayOf(0, 1, 0),
            )) {
                manager.create(triple).use {
                    assertThrows<IllegalArgumentException> { model.model(it, model.getEntities(), model.getEdges()) }
                }
            }
            manager.create(longArrayOf(0, 0, 1)).use {
                model.model(it, model.getEntities(), model.getEdges()).use { score -> assertTrue(score.getFloat(0).isFinite()) }
            }
        }
    }
}
