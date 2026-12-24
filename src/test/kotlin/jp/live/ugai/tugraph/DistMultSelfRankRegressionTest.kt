package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.ResultEvalDistMult
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class DistMultSelfRankRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = DistMult(1, 1, 200)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            manager.engine.setRandomSeed(42)
            Model.newInstance("distmult").use { model ->
                model.block = block
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val triples = listOf(longArrayOf(0, 0, 0))
                    ResultEvalDistMult(triples, manager.newSubManager(), predictor, 1, block).use { eval ->
                        repeat(20) {
                            manager.randomNormal(Shape(1, 200)).use { it.copyTo(block.getEntities()) }
                            manager.randomNormal(Shape(1, 200)).use { it.copyTo(block.getEdges()) }
                            assertEquals(1f, eval.getHeadResult().getValue("MRR"))
                            assertEquals(1f, eval.getTailResult().getValue("MRR"))
                        }
                    }
                }
            }
        }
    }

    @Test
    fun targetInLaterChunk() {
        NDManager.newBaseManager().use { manager ->
            val count = RESULT_EVAL_ENTITY_CHUNK_SIZE + 2
            val block = DistMult(count.toLong(), 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            val values = FloatArray(count)
            values[0] = 3f
            values[1] = 1f
            values[count - 1] = 2f
            manager.create(values, Shape(count.toLong(), 1)).use { it.copyTo(block.getEntities()) }
            block.getEdges().set(
                ai.djl.ndarray.index
                    .NDIndex(":"),
                1f,
            )
            Model.newInstance("distmult").use { model ->
                model.block = block
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val triples = listOf(longArrayOf(1, 0, (count - 1).toLong()))
                    ResultEval(triples, manager.newSubManager(), predictor, count.toLong(), higherIsBetter = true).use { generic ->
                        ResultEvalDistMult(triples, manager.newSubManager(), predictor, count.toLong(), block).use { optimized ->
                            assertEquals(0.5f, optimized.getTailResult().getValue("MRR"))
                            assertEquals(generic.getTailResult(), optimized.getTailResult())
                            assertEquals(generic.getHeadResult(), optimized.getHeadResult())
                        }
                    }
                }
            }
        }
    }
}
