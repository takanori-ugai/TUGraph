package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.TripleLinks
import jp.live.ugai.tugraph.demo.TuckERRunOptions
import jp.live.ugai.tugraph.demo.backwardTuckERCrossEntropy
import jp.live.ugai.tugraph.demo.convEBinaryCrossEntropy
import jp.live.ugai.tugraph.demo.effectiveBatchSize
import jp.live.ugai.tugraph.demo.rankAllCandidates
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class TuckERTest {
    @Test
    fun explicitSparseBinaryCrossEntropyMatchesDenseLossAndGradient() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val shape = Shape(2, 3)
            val values = floatArrayOf(-8f, 1f, 0.3f, 2f, -0.5f, 20f)
            val positions = longArrayOf(1, 3, 5)
            val positives = manager.create(positions)
            for (smoothing in listOf(0f, 0.15f)) {
                val denseLogits = manager.create(values, shape).also { it.setRequiresGradient(true) }
                val sparseLogits = manager.create(values, shape).also { it.setRequiresGradient(true) }
                val labels = FloatArray(values.size) { smoothing / shape[1] }
                for (position in positions) labels[position.toInt()] += 1f - smoothing
                val target = manager.create(labels, shape)
                val expected =
                    manager.engine.newGradientCollector().use { collector ->
                        convEBinaryCrossEntropy(denseLogits, target).use { dense ->
                            collector.backward(dense)
                            dense.getFloat()
                        }
                    }
                manager.engine.newGradientCollector().use { collector ->
                    backwardTuckERCrossEntropy(collector, sparseLogits, positives, smoothing).use { loss ->
                        assertEquals(expected, loss.getFloat(), 1e-6f)
                    }
                }
                assertArrayEquals(denseLogits.gradient.toFloatArray(), sparseLogits.gradient.toFloatArray(), 1e-6f)
            }
        }
    }

    @Test
    fun limitsCandidateAndRelationMatrixMemoryIndependently() {
        val defaults = TuckERRunOptions()
        assertEquals(128, defaults.effectiveBatchSize(3))
        assertEquals(66, defaults.effectiveBatchSize(14_951))
        assertEquals(7, defaults.copy(entityDimension = 1024).effectiveBatchSize(3))
        assertEquals(1, defaults.copy(entityDimension = 4096).effectiveBatchSize(3))
    }

    @Test
    fun contractsAnAsymmetricCoreWithDistinctEntityAndRelationDimensions() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TuckER(2, 1, 2, 3)
            val shape = Shape(1, 2)
            block.initialize(manager, DataType.FLOAT32, shape)
            block.directParameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 3f, 4f))
            block.directParameters
                .get("relations")
                .array
                .set(floatArrayOf(0f, 1f, 0f, 0f, 0f, 1f))
            block.directParameters
                .get("core")
                .array
                .set(floatArrayOf(0f, 0f, 0f, 0f, 1f, 2f, 3f, 4f, 0f, 0f, 0f, 0f))
            val queries = manager.create(longArrayOf(0, 0), shape)
            block.forward(ParameterStore(manager, false), NDList(queries), false).use { scores ->
                assertArrayEquals(floatArrayOf(27f, 61f), scores.head().toFloatArray(), 0.01f)
            }
        }
    }

    @Test
    fun filtersOtherKnownAnswersInBothDirections() {
        val target = TripleKey(0, 0, 1)
        val known = TripleLinks(listOf(target, TripleKey(2, 0, 1), TripleKey(0, 0, 2)))
        val score = { head: Boolean, _: List<TripleKey> ->
            if (head) floatArrayOf(1f, 0f, 2f) else floatArrayOf(0f, 1f, 2f)
        }
        val raw = rankAllCandidates(EvaluationSplit.TEST, listOf(target), null, 3, 1, score = score)
        val filtered = rankAllCandidates(EvaluationSplit.TEST, listOf(target), known, 3, 1, score = score)
        for (metrics in listOf(raw.head, raw.tail)) assertEquals(0.5f, metrics["MRR"])
        for (metrics in listOf(filtered.head, filtered.tail)) assertEquals(1f, metrics["MRR"])
    }
}
