package jp.live.ugai.tugraph.customize

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class CustomizETest {
    @Test
    fun selectsOneDimensionPerBucketAndUpdatesComplExScores() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            manager.engine.setRandomSeed(42)
            val model = CustomizE(manager, intArrayOf(0, 1, 3, 3), 2, listOf(2, 4), 8)
            assertEquals(setOf(DataType.FLOAT32), model.parameterDataTypes().toSet())
            val before = model.selectedDimensions()
            assertEquals(4, before.size)
            assertEquals(before[2], before[3])
            assertTrue(before.all { it == 2 || it == 4 })
            val triples = listOf(longArrayOf(0, 0, 1), longArrayOf(1, 1, 3))
            val startingScores = manager.newSubManager().use { model.scoreTriples(it, triples) }
            val bucketIds = manager.create(longArrayOf(0, 1, 2))
            val startingLogits = model.bucketLogits(bucketIds).use { it.toFloatArray() }
            val trainer = model.BilevelTrainer(learningRate = 0.05f, regularization = 0.001f)
            val inner = CustomizE.TrainingBatch(longArrayOf(0, 0, 1, 0, 0, 2), floatArrayOf(1f, -1f))
            val outer = CustomizE.TrainingBatch(longArrayOf(1, 1, 3, 1, 1, 2), floatArrayOf(1f, -1f))
            val (innerLoss, outerLoss) = trainer.step(inner, outer)
            assertTrue(innerLoss.isFinite() && outerLoss.isFinite())
            val updatedLogits = model.bucketLogits(bucketIds).use { it.toFloatArray() }
            assertTrue(updatedLogits.all { it.isFinite() })
            assertTrue(!updatedLogits.contentEquals(startingLogits), "The outer update must change the selector logits.")
            val updatedScores = manager.newSubManager().use { model.scoreTriples(it, triples) }
            assertTrue(updatedScores.all { it.isFinite() })
            assertTrue(!updatedScores.contentEquals(startingScores))
        }
    }
}
