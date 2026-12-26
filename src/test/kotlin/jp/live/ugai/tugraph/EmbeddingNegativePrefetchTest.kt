package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test

class EmbeddingNegativePrefetchTest {
    @Test
    fun matchesSequentialTrainingAcrossBatchesAndEpochs() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            // Each usable training row has exactly one possible negative, (1, 0, 1).
            val prefix = listOf(0L, 0L, 1L)
            val suffix = listOf(1L, 0L, 0L)
            val flat = List(BATCH_SIZE) { prefix }.flatten() + suffix + listOf(0L, 0L, 0L)
            val triples = manager.create(flat.toLongArray(), Shape(flat.size / TRIPLE, TRIPLE))

            fun train(prefetch: Boolean): Pair<FloatArray, FloatArray> {
                Model.newInstance("transr", manager.device).use { model ->
                    val block = TransR(2, 1, 2)
                    model.block = block
                    val config =
                        DefaultTrainingConfig(Loss.l1Loss())
                            .optDevices(arrayOf(manager.device))
                            .optOptimizer(Optimizer.sgd().setLearningRateTracker(Tracker.fixed(0.01f)).build())
                    newTrainer(model, config, Shape(BATCH_SIZE.toLong(), TRIPLE)).use { trainer ->
                        manager.create(floatArrayOf(0.8f, 0.6f, 0.6f, 0.8f), Shape(2, 2)).use { it.copyTo(block.getEntities()) }
                        manager.create(floatArrayOf(0.3f, 0.4f), Shape(1, 2)).use { it.copyTo(block.getEdges()) }
                        manager.create(floatArrayOf(1f, 0f, 0f, 1f), Shape(1, 2, 2)).use { it.copyTo(block.getMatrix()) }
                        EmbeddingTrainer(
                            manager.newSubManager(),
                            triples,
                            2,
                            trainer,
                            2,
                            prefetchNegatives = prefetch,
                        ).use { training ->
                            training.training()
                            return training.lossList.toFloatArray() to
                                (block.getEntities().toFloatArray() + block.getEdges().toFloatArray() + block.getMatrix().toFloatArray())
                        }
                    }
                }
            }
            val (serialLoss, serialWeights) = train(false)
            val (prefetchedLoss, prefetchedWeights) = train(true)
            assertArrayEquals(serialLoss, prefetchedLoss, 1e-6f)
            assertArrayEquals(serialWeights, prefetchedWeights, 1e-6f)
        }
    }
}
