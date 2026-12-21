package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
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
}
