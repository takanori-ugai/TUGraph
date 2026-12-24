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

    @Test
    fun gathersAllColumnsAndAccumulatesRepeatedGradients() {
        NDManager.newBaseManager().use { manager ->
            val block = HyperComplEx(3, 1, 2, 2, 2, entityShards = 2, relationShards = 1, mixedPrecision = false)
            val first = manager.create(floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f), Shape(2, 3))
            val second = manager.create(floatArrayOf(7f, 8f, 9f), Shape(1, 3))
            first.setRequiresGradient(true)
            second.setRequiresGradient(true)
            val shards =
                listOf(first, second).mapIndexed { i, array ->
                    ai.djl.nn.Parameter
                        .builder()
                        .setName("shard$i")
                        .setType(ai.djl.nn.Parameter.Type.WEIGHT)
                        .optShape(array.shape)
                        .optArray(array)
                        .build()
                }
            val ids = manager.create(longArrayOf(2, 0, 2, 1))
            manager.engine.newGradientCollector().use { collector ->
                block
                    .gatherSharded(
                        ids,
                        shards,
                        longArrayOf(0, 2),
                        longArrayOf(2, 1),
                        ai.djl.training.ParameterStore(manager, false),
                        manager.device,
                        true,
                    ).use { gathered ->
                        org.junit.jupiter.api.Assertions
                            .assertArrayEquals(floatArrayOf(7f, 8f, 9f, 1f, 2f, 3f, 7f, 8f, 9f, 4f, 5f, 6f), gathered.toFloatArray())
                        gathered.sum().use { collector.backward(it) }
                    }
            }
            org.junit.jupiter.api.Assertions
                .assertArrayEquals(FloatArray(6) { 1f }, first.gradient.toFloatArray())
            org.junit.jupiter.api.Assertions
                .assertArrayEquals(FloatArray(3) { 2f }, second.gradient.toFloatArray())
        }
    }
}
