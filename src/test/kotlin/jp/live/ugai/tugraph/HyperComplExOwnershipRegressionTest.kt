package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.eval.ResultEvalHyperComplEx
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class HyperComplExOwnershipRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = HyperComplEx(3, 1, 1, 1, 1, entityShards = 1, relationShards = 1, mixedPrecision = false)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            Model.newInstance("hyper").use { model ->
                model.block = block
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val triples = listOf(longArrayOf(0, 0, 1))
                    ResultEvalHyperComplEx(triples, manager.newSubManager(), predictor, 3, block).use { eval ->
                        repeat(2) {
                            assertTrue(eval.getHeadResult().getValue("MRR").isFinite())
                            assertTrue(eval.getTailResult().getValue("MRR").isFinite())
                        }
                    }
                    block.getEdgesH().use { assertEquals(1L, it.shape[0]) }
                    assertTrue(block.getAttention().toFloatArray().all { it.isFinite() })
                }
            }
        }
    }
}
