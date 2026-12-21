package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.eval.ResultEval
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class EvaluationResourceRegressionTest {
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
                    val triples = listOf(longArrayOf(0, 0, 2), longArrayOf(1, 0, 0))
                    val evalManager = manager.newSubManager()
                    ResultEval(triples, evalManager, predictor, 3).use { eval ->
                        eval.getHeadResult()
                        eval.getTailResult()
                        val before = evalManager.managedArrays.size
                        repeat(10) {
                            eval.getHeadResult()
                            eval.getTailResult()
                        }
                        assertEquals(before, evalManager.managedArrays.size)
                    }
                }
            }
        }
    }
}
