package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.train.NegativeSampler
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class NegativeSamplerRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val known =
                setOf(
                    TripleKey(0, 0, 0),
                    TripleKey(0, 0, 1),
                    TripleKey(1, 0, 0),
                    TripleKey(1, 0, 1),
                    TripleKey(0, 1, 0),
                )
            val sampler = NegativeSampler(2, emptyMap(), known, maxResample = 0)
            assertFalse(sampler.hasNegative(longArrayOf(0, 0, 0)))
            assertTrue(sampler.hasNegative(longArrayOf(0, 1, 0)))
            val input = manager.create(longArrayOf(0, 1, 0), Shape(1, 3))
            sampler.sample(manager, input, 100, false).use { negatives ->
                for (row in negatives.toLongArray().asList().chunked(3)) {
                    assertFalse(TripleKey(row[0], row[1], row[2]) in known)
                }
            }
        }
    }

    @Test
    fun transECorruptsOneEndpointEvenWhenAllReplacementsAreKnown() {
        NDManager.newBaseManager().use { manager ->
            val known =
                setOf(TripleKey(0, 0, 0), TripleKey(1, 0, 0), TripleKey(0, 0, 1))
            val sampler = NegativeSampler(2, mapOf(0L to 1f), known)
            val input = manager.create(LongArray(32 * 3), Shape(32, 3))
            sampler.sampleTransECorruptions(manager, input).use { negatives ->
                assertEquals(input.shape, negatives.shape)
                for (row in negatives.toLongArray().asList().chunked(3)) {
                    val triple = TripleKey(row[0], row[1], row[2])
                    assertTrue(triple in known && triple != TripleKey(0, 0, 0))
                }
            }
        }
    }

    @Test
    fun trainerSkipsSaturatedRows() {
        NDManager.newBaseManager().use { manager ->
            ai.djl.Model.newInstance("transr").use { model ->
                model.block = TransR(2, 2, 2)
                model
                    .newTrainer(
                        ai.djl.training.DefaultTrainingConfig(
                            ai.djl.training.loss.Loss
                                .l1Loss(),
                        ),
                    ).use { trainer ->
                        trainer.initialize(Shape(1, 3))
                        val saturated = longArrayOf(0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1)
                        val mixed = manager.create(saturated + longArrayOf(0, 1, 0), Shape(5, 3))
                        jp.live.ugai.tugraph.train.EmbeddingTrainer(manager.newSubManager(), mixed, 2, trainer, 1).use {
                            it.training()
                            assertTrue(it.lossList.single().isFinite())
                        }
                        val all = manager.create(saturated, Shape(4, 3))
                        jp.live.ugai.tugraph.train.EmbeddingTrainer(manager.newSubManager(), all, 2, trainer, 1).use {
                            org.junit.jupiter.api.Assertions
                                .assertThrows(IllegalArgumentException::class.java) { it.training() }
                        }
                    }
            }
        }
    }
}
