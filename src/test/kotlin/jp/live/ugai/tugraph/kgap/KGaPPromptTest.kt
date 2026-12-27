package jp.live.ugai.tugraph.kgap

import ai.djl.Device
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.nio.file.Path

class KGaPPromptTest {
    @Test
    fun compactTrainingMatchesBatchedScoringForPaddedAnswersAndEos() = compareTrainingAndScoring(Device.cpu())

    @Test
    fun compactTrainingMatchesBatchedScoringOnGpu() {
        NDManager.newBaseManager(Device.cpu()).use {
            assumeTrue(it.engine.gpuCount > 0)
        }
        compareTrainingAndScoring(Device.gpu())
    }

    private fun compareTrainingAndScoring(device: Device) {
        val bundle = Path.of(requireNotNull(javaClass.getResource("/kgap-tiny/decoder/config.json")).toURI()).parent.parent
        val entities = listOf("alpha", "beta gamma", "delta alpha beta")
        val rows = listOf(TripleKey(0, 0, 1), TripleKey(1, 0, 2), TripleKey(2, 0, 0))
        val tokenCount =
            HuggingFaceTokenizer.newInstance(bundle.resolve("decoder/tokenizer.json")).use { tokenizer ->
                rows.sumOf { tokenizer.encode(" ${entities[it.tail.toInt()]}", false, false).ids.size + 1 }
            }
        NDManager.newBaseManager(device).use { manager ->
            val graph =
                NDList(
                    manager.create(floatArrayOf(.1f, .2f, .3f, .4f, .5f, .6f), Shape(3, 1, 2)),
                    manager.create(floatArrayOf(.15f, .3f), Shape(1, 2)),
                )
            KGaPPrompt(manager, bundle, graph, entities, listOf("joins"), prefixLength = 1).use { prompt ->
                val before = prompt.scores(rows)
                for ((index, row) in rows.withIndex()) {
                    assertEquals(prompt.scores(listOf(row)).single(), before[index], 2e-5f)
                }
                assertEquals(0, prompt.scores(emptyList()).size)
                val expected = -before.sum() / tokenCount
                assertEquals(expected, prompt.step(rows), 2e-5f)
                assertFalse(before.contentEquals(prompt.scores(rows)))
            }
        }
    }
}
