package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.train.NegativeSampler
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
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
    fun bernoulliFallbackKeepsTheChosenEndpointWhenPossible() {
        NDManager.newBaseManager().use { manager ->
            val sampler = NegativeSampler(2, mapOf(0L to 0f), setOf(TripleKey(0, 0, 0)), maxResample = 0)
            manager.create(longArrayOf(0, 0, 0), Shape(1, 3)).use { input ->
                sampler.sample(manager, input, 1, useBernoulli = true, keepBernoulliSide = true).use { negative ->
                    assertEquals(listOf(0L, 0L, 1L), negative.toLongArray().toList())
                }
            }
        }
    }

    @Test
    fun bernoulliFallbackSamplesValidIdsAcrossUnevenGaps() {
        NDManager.newBaseManager().use { manager ->
            val known = setOf(TripleKey(0, 0, 0), TripleKey(0, 0, 3), TripleKey(0, 0, 4))
            val sampler = NegativeSampler(5, mapOf(0L to 0f), known, maxResample = 0)
            manager.create(longArrayOf(0, 0, 0), Shape(1, 3)).use { input ->
                sampler.sample(manager, input, 2_000, useBernoulli = true, keepBernoulliSide = true).use { negatives ->
                    val tails =
                        negatives.toLongArray().asList().chunked(3).map { row ->
                            assertEquals(0L, row[0])
                            assertEquals(0L, row[1])
                            row[2]
                        }
                    assertEquals(setOf(1L, 2L), tails.toSet())
                    assertTrue(tails.count { it == 1L } in 800..1_200)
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

    @Test
    fun pairedCorruptionExcludesKnownFactsInBothDirections() {
        NDManager.newBaseManager().use { manager ->
            val known = setOf(TripleKey(0, 0, 0), TripleKey(1, 0, 0), TripleKey(0, 0, 2))
            val sampler = NegativeSampler(3, emptyMap(), known, maxResample = 0)
            val triple = longArrayOf(0, 0, 0)
            assertTrue(sampler.hasBothCorruptions(triple))
            manager.create(triple, Shape(1, 3)).use { input ->
                sampler.samplePaired(manager, input).use { negatives ->
                    assertArrayEquals(longArrayOf(2, 0, 0, 0, 0, 1), negatives.toLongArray())
                }
            }
        }
    }

    @Test
    fun largeIndexesPreserveCandidateAvailabilityAndFallback() {
        val known =
            buildSet {
                for (entity in 0L..2L) {
                    for (tail in 0L..2L) add(TripleKey(entity, 0, tail))
                    add(TripleKey(entity, 1, 0))
                }
                add(TripleKey(0, 2, 0))
                add(TripleKey(1, 2, 0))
                add(TripleKey(0, 2, 2))
                for (rel in 3L..70_000L) add(TripleKey(0, rel, 0))
            }
        for (processors in listOf(1, 2)) {
            val sampler = NegativeSampler(3, emptyMap(), known, maxResample = 0, availableProcessors = processors)
            assertFalse(sampler.hasNegative(longArrayOf(0, 0, 0)))
            assertTrue(sampler.hasNegative(longArrayOf(0, 1, 0)))
            assertFalse(sampler.hasBothCorruptions(longArrayOf(0, 1, 0)))
            assertTrue(sampler.hasBothCorruptions(longArrayOf(0, 2, 0)))
            assertArrayEquals(longArrayOf(2, 2, 0, 0, 2, 1), sampler.samplePairedHost(longArrayOf(0, 2, 0)))
        }
    }

    @Test
    fun transECorruptsOneEndpointEvenWhenAllReplacementsAreKnown() {
        NDManager.newBaseManager().use { manager ->
            val known =
                setOf(TripleKey(0, 0, 0), TripleKey(1, 0, 0), TripleKey(0, 0, 1))
            val sampler = NegativeSampler(2, emptyMap(), known, filteredCorruptions = false)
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
}
