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
import jp.live.ugai.tugraph.demo.convEBinaryCrossEntropy
import jp.live.ugai.tugraph.demo.groupConvEQueries
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ConvEScoreTest {
    @Test
    fun batchAndIndividualPredictionsAgree() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = ConvE(2, 1, 6, gridHeight = 2, filters = 1)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(FloatArray(12) { (it + 1) * 0.1f })
            block.parameters
                .get("relations")
                .array
                .set(FloatArray(6) { 0.2f })
            block.parameters
                .get("kernel")
                .array
                .set(FloatArray(9) { 0.5f })
            block.parameters
                .get("projection")
                .array
                .set(FloatArray(12) { 0.2f })
            val second = manager.create(longArrayOf(0, 0, 0)).reshape(1, 3)
            val otherHead = manager.create(longArrayOf(1, 0, 0)).reshape(1, 3)
            val candidates = input.concat(otherHead).concat(second)
            val store = ParameterStore(manager, false)
            val scores = block.forward(store, NDList(candidates, input), false)
            val secondScore = block.forward(store, NDList(second), false).singletonOrThrow()
            assertEquals(Shape(3), scores[0].shape)
            assertEquals(Shape(1), scores[1].shape)
            assertEquals(scores[1].getFloat(0), scores[0].getFloat(0), 1e-5f)
            assertEquals(secondScore.getFloat(0), scores[0].getFloat(2), 1e-5f)
            assertTrue(scores[0].getFloat(0) > scores[0].getFloat(2))
            val allTails = block.allTailScoringBlock()
            val query = manager.create(longArrayOf(0, 0), Shape(1, 2))
            allTails.initialize(manager, DataType.FLOAT32, query.shape)
            allTails.forward(store, NDList(query), false).use {
                assertEquals(Shape(1, 2), it.head().shape)
                assertArrayEquals(floatArrayOf(scores[0].getFloat(2), scores[0].getFloat(0)), it.head().toFloatArray(), 1e-5f)
            }
        }
    }

    @Test
    fun evalIsDeterministicAndTrainingAppliesDropout() {
        Engine.getInstance().setRandomSeed(42)
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = ConvE(2, 1, 6, gridHeight = 2, filters = 1, dropout = 0.5f, hiddenDropout = 0.5f)
            val triples = LongArray(96) { if (it % 3 == 1) 0 else ((it / 3) % 2).toLong() }
            val input = manager.create(triples, Shape(32, 3))
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(FloatArray(12) { (it + 1) * 0.1f })
            block.parameters
                .get("relations")
                .array
                .set(FloatArray(6) { 0.2f })
            block.parameters
                .get("kernel")
                .array
                .set(FloatArray(9) { 0.5f })
            block.parameters
                .get("projection")
                .array
                .set(FloatArray(12) { 0.2f })
            val store = ParameterStore(manager, false)

            fun scores(training: Boolean): FloatArray = block.forward(store, NDList(input), training).use { it.head().toFloatArray() }

            assertArrayEquals(scores(false), scores(false), 1e-6f)
            assertTrue(!scores(true).contentEquals(scores(true)))
        }
    }

    @Test
    fun trainsOnPositiveAndNegativeTriplesThroughEmbeddingTrainer() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = ConvE(3, 1, 6, gridHeight = 2, filters = 1)
            val triples = manager.create(longArrayOf(0, 0, 1, 1, 0, 2), Shape(2, TRIPLE))
            Model.newInstance("conve", manager.device).use { model ->
                model.block = block
                val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(block.optimizer()).optDevices(arrayOf(manager.device))
                model.newTrainer(config).use { trainer ->
                    trainer.initialize(triples.shape)
                    EmbeddingTrainer(manager.newSubManager(), triples, 3, trainer, 1).use {
                        it.training()
                        assertTrue(it.lossList.single().isFinite())
                    }
                }
            }
        }
    }

    @Test
    fun oneToManyTrainingKeepsAllKnownTailsPositive() {
        val triples = listOf(longArrayOf(0, 1, 0), longArrayOf(0, 1, 2), longArrayOf(0, 1, 2), longArrayOf(1, 1, 0))
        val queries = groupConvEQueries(triples)
        assertEquals(mapOf((0L to 1L) to setOf(0, 2), (1L to 1L) to setOf(0)), queries)
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val logits = manager.create(floatArrayOf(2f, -2f, 2f), Shape(1, 3))
            val labels = manager.create(floatArrayOf(1f, 0f, 1f), Shape(1, 3))
            convEBinaryCrossEntropy(logits, labels).use { assertEquals(0.126928f, it.getFloat(), 1e-6f) }
        }
    }
}
