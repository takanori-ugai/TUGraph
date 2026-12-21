package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class HyperComplExScatterRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = HyperComplEx(3, 1, 2, 2, 2, entityShards = 2, relationShards = 1, mixedPrecision = false)
            Model.newInstance("hyper").use { model ->
                model.block = block
                val data = manager.create(longArrayOf(0, 0, 1, 1, 0, 2), Shape(2, 3))
                model.newTrainer(DefaultTrainingConfig(Loss.l1Loss())).use { trainer ->
                    trainer.initialize(Shape(2, 3))
                    EmbeddingTrainer(manager.newSubManager(), data, 3, trainer, 1).use { embeddingTrainer ->
                        embeddingTrainer.training()
                        assertTrue(embeddingTrainer.lossList.single().isFinite())
                    }
                }
            }
        }
    }
}
