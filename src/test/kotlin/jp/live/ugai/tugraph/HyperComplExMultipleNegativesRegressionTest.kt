package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import jp.live.ugai.tugraph.train.EmbeddingLosses
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class HyperComplExMultipleNegativesRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = HyperComplEx(3, 1, 1, 1, 1, entityShards = 1, relationShards = 1, mixedPrecision = false)
            Model.newInstance("hyper").use { model ->
                model.block = block
                model.newTrainer(DefaultTrainingConfig(Loss.l1Loss())).use { trainer ->
                    trainer.initialize(Shape(2, 3))
                    val pos = manager.create(longArrayOf(0, 0, 1, 1, 0, 2), Shape(2, 3))
                    val neg = manager.create(longArrayOf(1, 0, 1, 0, 0, 2, 2, 0, 2, 1, 0, 0), Shape(4, 3))
                    EmbeddingLosses(trainer).computeHyperComplExLoss(block, pos, neg, 2, false).use {
                        assertEquals(Shape(2), it.shape)
                        assertTrue(it.toFloatArray().all { value -> value.isFinite() })
                    }
                }
            }
        }
    }
}
