package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.eval.ResultEval
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class LongEntityIdRegressionTest {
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
                    for (bad in listOf(-1L, 4294967296L)) {
                        val triples = listOf(longArrayOf(bad, 0, 1))
                        ResultEval(triples, manager.newSubManager(), predictor, 3).use {
                            assertThrows<IllegalArgumentException> { it.getTailResult() }
                            assertThrows<IllegalArgumentException> { it.getHeadResult() }
                        }
                    }
                }
            }
        }
    }
}
