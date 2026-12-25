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

class SimilarityLossRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            Model.newInstance("loss").use { model ->
                model.block = DistMult(2, 1, 1)
                model.newTrainer(DefaultTrainingConfig(Loss.l1Loss())).use { trainer ->
                    val pos = manager.create(floatArrayOf(-100f, 100f))
                    val neg = manager.create(floatArrayOf(100f, -100f), Shape(2, 1))
                    EmbeddingLosses(trainer).computeLossFromScores(pos, neg, true, false, true).use {
                        assertTrue(it.toFloatArray().all { value -> value.isFinite() })
                        assertEquals(200f, it.getFloat(0), 1e-4f)
                        assertEquals(0f, it.getFloat(1), 1e-4f)
                    }
                }
            }
        }
    }
}
