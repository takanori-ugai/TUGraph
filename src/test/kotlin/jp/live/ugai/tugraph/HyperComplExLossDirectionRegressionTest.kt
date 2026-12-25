package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import jp.live.ugai.tugraph.train.EmbeddingLosses
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class HyperComplExLossDirectionRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            Model.newInstance("loss").use { model ->
                model.block = HyperComplEx(2, 1, 1)
                model.newTrainer(DefaultTrainingConfig(Loss.l1Loss())).use { trainer ->
                    val losses = EmbeddingLosses(trainer)
                    val low = manager.create(floatArrayOf(8f))
                    val high = manager.create(floatArrayOf(16f))
                    val negLow = low.reshape(1, 1)
                    val negHigh = high.reshape(1, 1)
                    val original = losses.computeHyperComplExRankingLoss(low, negHigh).use { it.getFloat(0) }
                    assertTrue(losses.computeHyperComplExRankingLoss(high, negHigh).use { it.getFloat(0) } < original)
                    assertTrue(losses.computeHyperComplExRankingLoss(low, negLow).use { it.getFloat(0) } < original)
                }
            }
        }
    }
}
