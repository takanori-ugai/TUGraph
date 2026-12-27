package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.demo.embeddingOptimizer
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.eval.ResultEvalHyperComplEx
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class HyperComplExOwnershipRegressionTest {
    @Test
    fun explicitlyEnabledMixedPrecisionCanTrainAndEvaluate() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val block = HyperComplEx(3, 1, 1, 1, 1, entityShards = 1, mixedPrecision = true)
            val shape = Shape(2, TRIPLE)
            block.initialize(manager, DataType.FLOAT32, shape)
            val hyperbolic = block.parameters.get("entH-0").array
            hyperbolic.set(floatArrayOf(0.1f, 0.3f, 0.55f))
            block.parameters
                .get("relH-0")
                .array
                .set(floatArrayOf(0.08f))
            val initial = hyperbolic.toFloatArray()
            val input = manager.create(longArrayOf(0, 0, 1, 1, 0, 2), shape)

            Model.newInstance("hyper-mixed", device).use { model ->
                model.block = block
                val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(embeddingOptimizer(block)).optDevices(arrayOf(device))
                newTrainer(model, config, shape).use { trainer ->
                    EmbeddingTrainer(manager.newSubManager(), input, 3, trainer, 1).use { loop ->
                        loop.training(2)
                        assertTrue(loop.lossList.single().isFinite())
                    }
                }
                val updated = hyperbolic.toFloatArray()
                assertTrue(updated.all { it.isFinite() } && !updated.contentEquals(initial))
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val rows = listOf(longArrayOf(0, 0, 1), longArrayOf(1, 0, 2))
                    ResultEvalHyperComplEx(rows, manager.newSubManager(), predictor, 3, block).use { evaluation ->
                        assertTrue(evaluation.getHeadResult().getValue("MRR") in 0f..1f)
                        assertTrue(evaluation.getTailResult().getValue("MRR") in 0f..1f)
                    }
                }
            }
        }
    }

    @Test
    fun defaultEvaluatorRanksSmallHyperbolicDistances() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val block = HyperComplEx(3, 1, 1, 1, 1, entityShards = 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            block.parameters
                .get("entH-0")
                .array
                .set(floatArrayOf(0f, 0.005f, 0.01f))
            block.parameters
                .get("relH-0")
                .array
                .set(floatArrayOf(0f))
            block.getAttention().set(floatArrayOf(100f, 0f, 0f))
            for (name in listOf("entC-0", "relC-0", "entE-0", "relE-0")) {
                val array = block.parameters.get(name).array
                array.set(FloatArray(array.size().toInt()))
            }
            Model.newInstance("hyper-fp32", device).use { model ->
                model.block = block
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val rows = listOf(longArrayOf(0, 0, 2))
                    ResultEvalHyperComplEx(rows, manager.newSubManager(), predictor, 3, block).use { evaluation ->
                        assertEquals(1f / 3f, evaluation.getHeadResult().getValue("MRR"), 1e-6f)
                        assertEquals(1f / 3f, evaluation.getTailResult().getValue("MRR"), 1e-6f)
                    }
                }
            }
        }
    }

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
