package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import jp.live.ugai.tugraph.eval.TriplePredictor
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class SharedRankComparisonTest {
    @Test
    fun excludesTargetsByExactIdEvenWhenTheirChunkScoresAreStrictlyBetter() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            Model.newInstance("ranking", manager.device).use { model ->
                model.block = TransE(2, 1, 1)
                TriplePredictor(model).use { predictor ->
                    for (higherIsBetter in listOf(false, true)) {
                        val evaluator =
                            object : ResultEval(
                                emptyList(),
                                manager.newSubManager(),
                                predictor,
                                16_777_223,
                                higherIsBetter,
                            ) {
                                fun compareChunks(): LongArray {
                                    val chunkStart = 16_777_217
                                    val targets =
                                        this.manager.create(
                                            longArrayOf(chunkStart + 1L, chunkStart + 4L),
                                            Shape(2, 1),
                                        )
                                    val references = this.manager.zeros(Shape(2, 1))
                                    val scores = floatArrayOf(1f, 2f, 0f, 1f, -1f, 0f)
                                    val sign = if (higherIsBetter) 1f else -1f
                                    val first = this.manager.create(FloatArray(scores.size) { scores[it] * sign }, Shape(2, 3))
                                    val later = this.manager.create(floatArrayOf(0f, 0f, 0f, 3f * sign), Shape(2, 2))
                                    val counts = this.manager.zeros(Shape(2), DataType.INT64)
                                    val hostTargets = intArrayOf(chunkStart + 1, chunkStart + 4)
                                    accumulateBetter(counts, first, references, targets, hostTargets, chunkStart)
                                    accumulateBetter(counts, later, references, targets, hostTargets, chunkStart + 3)
                                    accumulateBetter(counts, first, references, targets, hostTargets, chunkStart + 8)
                                    return counts.toLongArray()
                                }
                            }
                        evaluator.use { assertArrayEquals(longArrayOf(3, 2), it.compareChunks()) }
                    }
                }
            }
        }
    }

    @Test
    fun specializedAndGenericEvaluatorsShareTheKnownFacts() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            manager.create(floatArrayOf(0f, 1f, 2f), Shape(3, 1)).use { it.copyTo(block.getEntities()) }
            manager.zeros(Shape(1, 1)).use { it.copyTo(block.getEdges()) }
            val query = listOf(longArrayOf(0, 0, 2))
            val known = listOf(longArrayOf(0, 0, 1))
            Model.newInstance("transe", manager.device).use { model ->
                model.block = block
                TriplePredictor(model).use { predictor ->
                    val generic =
                        ResultEval(
                            query,
                            manager.newSubManager(),
                            predictor,
                            3,
                            filtered = true,
                            knownTriples = known,
                        ).use { it.getTailResult() }
                    ResultEvalTransE(
                        query,
                        manager.newSubManager(),
                        predictor,
                        3,
                        block,
                        filtered = true,
                        knownTriples = known,
                    ).use {
                        assertEquals(0.5f, it.getTailResult().getValue("MRR"))
                        assertEquals(generic, it.getTailResult())
                    }
                }
            }
        }
    }
}
