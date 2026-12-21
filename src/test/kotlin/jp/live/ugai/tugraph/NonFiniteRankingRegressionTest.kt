package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class NonFiniteRankingRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = TransE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            manager.create(floatArrayOf(0f, 1f, 2f), Shape(3, 1)).copyTo(block.getEntities())
            block.getEdges().set(NDIndex(":, :"), 1f)
            Model.newInstance("transe").use { model ->
                model.block = block
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val triples = listOf(longArrayOf(0, 0, 2))
                    for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY)) {
                        block.getEdges().set(NDIndex(":, :"), bad)
                        ResultEval(triples, manager.newSubManager(), predictor, 3).use {
                            assertThrows<IllegalArgumentException> { it.getTailResult() }
                        }
                        ResultEvalTransE(triples, manager.newSubManager(), predictor, 3, block).use {
                            assertThrows<IllegalArgumentException> { it.getHeadResult() }
                        }
                    }
                    block.getEdges().set(NDIndex(":, :"), 1f)
                    block.getEntities().set(NDIndex("2, :"), Float.NaN)
                    val finiteTarget = listOf(longArrayOf(0, 0, 1))
                    ResultEval(finiteTarget, manager.newSubManager(), predictor, 3).use {
                        assertThrows<IllegalArgumentException> { it.getTailResult() }
                    }
                    ResultEvalTransE(finiteTarget, manager.newSubManager(), predictor, 3, block).use {
                        assertThrows<IllegalArgumentException> { it.getTailResult() }
                    }
                }
            }
        }
    }
}
