package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import jp.live.ugai.tugraph.demo.EmbeddingDataset
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.buildTriplesInfo
import jp.live.ugai.tugraph.demo.evaluateEmbeddingSplits
import jp.live.ugai.tugraph.eval.TriplePredictor
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test

class ParallelEmbeddingEvaluationTest {
    @Test
    fun parallelAndSequentialResultsMatchOnCpu() = compareEvaluation(Device.cpu())

    @Test
    fun parallelAndSequentialResultsMatchOnGpu() {
        NDManager.newBaseManager(Device.cpu()).use {
            assumeTrue(it.engine.gpuCount > 0)
        }
        compareEvaluation(Device.gpu())
    }

    @Test
    fun cliCanDisableParallelEvaluation() {
        assertEquals(false, parseEmbeddingOptions(arrayOf("--model", "distmult", "--parallel-eval", "false")).parallelEvaluation)
        assertEquals(true, parseEmbeddingOptions(arrayOf("--model", "distmult", "--parallel-eval", "true")).parallelEvaluation)
        assertEquals(null, parseEmbeddingOptions(arrayOf("--model", "distmult", "--device", "gpu:0")).parallelEvaluation)
    }

    private fun compareEvaluation(device: Device) {
        NDManager.newBaseManager(device).use { manager ->
            fun split(rows: List<LongArray>) =
                buildTriplesInfo(manager.create(rows.flatMap { it.asIterable() }.toLongArray(), Shape(rows.size.toLong(), TRIPLE)))

            val train = split(List(20) { longArrayOf(it.toLong(), 0, (it + 1L) % 20) })
            val valid = split(listOf(longArrayOf(0, 0, 3)))
            val test = split(List(20) { longArrayOf(it.toLong(), 0, (it + 2L) % 20) })
            val data = EmbeddingDataset(train, valid, test)
            val blocks: Map<String, Block> = mapOf("transe" to TransE(20, 1, 8), "distmult" to DistMult(20, 1, 8))
            for ((name, block) in blocks) {
                Model.newInstance(name, device).use { model ->
                    model.block = block
                    block.initialize(manager, DataType.FLOAT32, Shape(8, TRIPLE))
                    TriplePredictor(model).use { predictor ->
                        for (filtered in listOf(false, true)) {
                            val options = EmbeddingRunOptions(name, device = device, filtered = filtered, parallelEvaluation = true)
                            val splits = data.evaluationSplits()
                            val serial =
                                evaluateEmbeddingSplits(model, manager, predictor, data, splits, options.copy(parallelEvaluation = false))
                            val parallel = evaluateEmbeddingSplits(model, manager, predictor, data, splits, options)
                            assertEquals(listOf(EvaluationSplit.VALID, EvaluationSplit.TEST), parallel.map { it.split })
                            assertEquals(serial, parallel, "$name on $device filtered=$filtered")
                        }
                    }
                }
            }
        }
    }
}
