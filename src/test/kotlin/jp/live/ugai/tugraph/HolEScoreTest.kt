package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.engine.Engine
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import jp.live.ugai.tugraph.train.ModelAdapter
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class HolEScoreTest {
    @Test
    fun matchesHandCalculatedScore() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = HolE(2, 1, 3)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 3f, 4f, 7f, 6f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0f, 1f, 0f))
            val score = block.forward(ParameterStore(manager, false), NDList(input), false).singletonOrThrow()
            assertEquals(31f, score.getFloat(0), 1e-5f)
        }
    }

    @Test
    fun backpropagatesThroughCorrelationToHeadAndTail() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = HolE(2, 1, 3)
            val input = manager.create(longArrayOf(0, 0, 1), Shape(1, 3))
            block.initialize(manager, DataType.FLOAT32, input.shape)
            val entities = block.parameters.get("entities").array
            entities.set(floatArrayOf(1f, 2f, 3f, 4f, 7f, 6f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0f, 1f, 0f))
            Engine.getInstance().newGradientCollector().use { collector ->
                block.forward(ParameterStore(manager, false), NDList(input), true).use { scores ->
                    scores.head().sum().use { collector.backward(it) }
                }
            }
            assertArrayEquals(floatArrayOf(7f, 6f, 4f, 3f, 1f, 2f), entities.gradient.toFloatArray(), 1e-5f)
        }
    }

    @Test
    fun postUpdateClipsOnlyRowsOutsideUnitBall() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = HolE(3, 1, 2)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            val entities = block.parameters.get("entities").array
            entities.set(floatArrayOf(3f, 4f, 0.3f, 0.4f, 0f, 0f))

            ModelAdapter.from(block).postUpdateHook()

            assertArrayEquals(floatArrayOf(0.6f, 0.8f, 0.3f, 0.4f, 0f, 0f), entities.toFloatArray(), 1e-6f)
        }
    }

    @Test
    fun trainingStepProjectsEntityRowsOntoUnitBall() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val shape = Shape(1, TRIPLE)
            val triples = manager.create(longArrayOf(0, 0, 1), shape)
            val block = HolE(2, 1, 2)
            block.initialize(manager, DataType.FLOAT32, shape)
            val entities = block.parameters.get("entities").array
            entities.set(floatArrayOf(2f, 0f, 3f, 0f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0.1f, 0f))
            Model.newInstance("hole", device).use { model ->
                model.block = block
                val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(block.optimizer()).optDevices(arrayOf(device))
                model.newTrainer(config).use { trainer ->
                    trainer.initialize(shape)
                    EmbeddingTrainer(manager.newSubManager(), triples, 2, trainer, 1).use { it.training(1) }
                }
                entities.norm(intArrayOf(1), false).use { norms ->
                    assertTrue(norms.toFloatArray().all { it in 0.99999f..1.00001f })
                }
            }
        }
    }

    @Test
    fun marginUsesProbabilitiesRatherThanLogitGaps() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = HolE(2, 1, 3)
            val positive = manager.create(floatArrayOf(9f, 1f))
            val negative = manager.create(floatArrayOf(8f, 0f), Shape(2, 1))
            block.trainingLoss(positive, negative).use {
                assertEquals(0.1997881f, it.getFloat(0), 1e-5f)
                assertEquals(0f, it.getFloat(1), 1e-5f)
            }
        }
    }
}
