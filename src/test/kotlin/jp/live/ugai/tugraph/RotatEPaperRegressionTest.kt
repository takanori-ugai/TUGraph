package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.eval.NonFiniteRankingScore
import jp.live.ugai.tugraph.eval.ResultEvalRotatE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.NegativeSampler
import jp.live.ugai.tugraph.train.TripleKey
import jp.live.ugai.tugraph.train.rotateLoss
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.math.sqrt

class RotatEPaperRegressionTest {
    @Test
    fun complexDistanceAndFilteredRankingUseTheSameScores() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = RotatE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            manager.create(floatArrayOf(0f, 0f, 1f, 1f, 1.5f, 0f), Shape(3, 2)).use { it.copyTo(block.getEntities()) }
            manager.zeros(Shape(1, 1)).use { it.copyTo(block.getEdges()) }
            val query = longArrayOf(0, 0, 2)
            val competitor = longArrayOf(0, 0, 1)
            val input = manager.create(competitor + query, Shape(2, 3))
            block.model(input, block.getEntities(), block.getEdges()).use { scores ->
                assertEquals(sqrt(2f), scores.getFloat(0), 1e-6f)
                assertEquals(1.5f, scores.getFloat(1), 1e-6f)
            }
            Model.newInstance("rotate", manager.device).use { model ->
                model.block = block
                TriplePredictor(model).use { predictor ->
                    ResultEvalRotatE(listOf(query), manager.newSubManager(), predictor, 3, block).use {
                        assertEquals(3f, it.getTailResult().getValue("MR"))
                    }
                    ResultEvalRotatE(
                        listOf(query),
                        manager.newSubManager(),
                        predictor,
                        3,
                        block,
                        filtered = true,
                        knownTriples = listOf(competitor),
                    ).use {
                        assertEquals(2f, it.getTailResult().getValue("MR"))
                    }
                }
            }
        }
    }

    @Test
    fun samplerKeepsTheBatchCorruptionSideAndExcludesTrainingFacts() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val observed = setOf(TripleKey(0, 0, 1), TripleKey(1, 0, 1), TripleKey(0, 0, 2))
            val sampler = NegativeSampler(3, emptyMap(), observed, maxResample = 0)
            val source = longArrayOf(0, 0, 1)
            sampler.sample(manager, source, 8, useBernoulli = false, corruptHead = true).use {
                assertTrue(
                    it
                        .toLongArray()
                        .toList()
                        .chunked(3)
                        .all { row -> row == listOf(2L, 0L, 1L) },
                )
            }
            sampler.sample(manager, source, 8, useBernoulli = false, corruptHead = false).use {
                assertTrue(
                    it
                        .toLongArray()
                        .toList()
                        .chunked(3)
                        .all { row -> row == listOf(0L, 0L, 0L) },
                )
            }
        }
    }

    @Test
    fun samplerUsesOtherSideWhenPreferredSideIsSaturated() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val known = setOf(TripleKey(0, 0, 0), TripleKey(1, 0, 0))
            for (retries in listOf(0, 10)) {
                val sampler = NegativeSampler(2, emptyMap(), known, maxResample = retries)
                sampler.sample(manager, longArrayOf(0, 0, 0), 32, false, corruptHead = true).use {
                    assertTrue(
                        it
                            .toLongArray()
                            .toList()
                            .chunked(3)
                            .all { row -> row == listOf(0L, 0L, 1L) },
                    )
                }
            }
        }
    }

    @Test
    fun rejectsNonFiniteScoresBeforeReportingMetrics() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = RotatE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            manager.create(floatArrayOf(Float.NaN, 0f, 1f, 0f, 2f, 0f), Shape(3, 2)).use {
                it.copyTo(block.getEntities())
            }
            Model.newInstance("rotate", manager.device).use { model ->
                model.block = block
                TriplePredictor(model).use { predictor ->
                    ResultEvalRotatE(
                        listOf(longArrayOf(1, 0, 2)),
                        manager.newSubManager(),
                        predictor,
                        3,
                        block,
                    ).use { evaluator ->
                        assertThrows(NonFiniteRankingScore::class.java) { evaluator.getHeadResult() }
                        assertThrows(NonFiniteRankingScore::class.java) { evaluator.getTailResult() }
                    }
                }
            }
        }
    }

    @Test
    fun adversarialLossUsesDetachedWeightsAndNormHasFiniteZeroGradient() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = RotatE(3, 1, 1, gamma = 2f, adversarialTemperature = 1f)
            val positive = manager.create(floatArrayOf(1f))
            val negative = manager.create(floatArrayOf(1f, 3f), Shape(1, 2))
            val zero = manager.zeros(Shape(1, 1))
            positive.setRequiresGradient(true)
            negative.setRequiresGradient(true)
            zero.setRequiresGradient(true)
            val hardWeight = 1.0 / (1.0 + exp(-2.0))
            val expected = ln1p(exp(-1.0)) + hardWeight * ln1p(exp(1.0)) + (1 - hardWeight) * ln1p(exp(-1.0))
            manager.engine.newGradientCollector().use { collector ->
                val loss = rotateLoss(block, positive, negative)
                assertEquals(expected.toFloat(), loss.getFloat(0), 1e-6f)
                collector.backward(loss.add(rotateDistance(zero, zero, intArrayOf(1))).sum())
            }
            assertEquals((-hardWeight / (1 + exp(-1.0))).toFloat(), negative.gradient.getFloat(0, 0), 1e-6f)
            assertEquals((-(1 - hardWeight) / (1 + exp(1.0))).toFloat(), negative.gradient.getFloat(0, 1), 1e-6f)
            assertTrue(zero.gradient.toFloatArray().all { it == 0f })
        }
    }
}
