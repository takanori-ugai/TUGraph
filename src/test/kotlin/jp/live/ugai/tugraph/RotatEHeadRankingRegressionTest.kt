package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.ResultEvalRotatE
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class RotatEHeadRankingRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = RotatE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            manager.create(floatArrayOf(1f, 0f, 0.6f, 0.6f, 0f, 0f), Shape(3, 2)).copyTo(block.getEntities())
            block.getEdges().set(NDIndex(":, :"), (Math.PI / 4).toFloat())
            Model.newInstance("rotate").use { model ->
                model.block = block
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val triples = listOf(longArrayOf(0, 0, 2))
                    val baseline = ResultEval(triples, manager.newSubManager(), predictor, 3).use { it.getHeadResult() }
                    assertEquals(1f / 3f, baseline.getValue("MRR"), 1e-6f)
                    ResultEvalRotatE(triples, manager.newSubManager(), predictor, 3, block).use {
                        val metrics = it.getHeadResult()
                        assertEquals(baseline, metrics.filterKeys { key -> key in baseline })
                        assertEquals(3f, metrics.getValue("MR"))
                        assertEquals(1f, metrics.getValue("HIT@3"))
                    }
                }
            }
        }
    }
}
