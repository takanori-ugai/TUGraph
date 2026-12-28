package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.autoSFCrossEntropy
import jp.live.ugai.tugraph.demo.runEmbedding
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import kotlin.math.exp
import kotlin.math.ln

class AutoSFTest {
    @Test
    fun matchesAuthorCandidateScoresForEachStructure() {
        // Reference scores from the authors' KGEModule with four one-dimensional blocks.
        val reference =
            mapOf(
                AutoSFProfile.FB15K to (floatArrayOf(356f, 936f) to floatArrayOf(100f, 356f)),
                AutoSFProfile.FB15K_237 to (floatArrayOf(310f, 738f) to floatArrayOf(106f, 310f)),
                AutoSFProfile.WN18 to (floatArrayOf(16f, 152f) to floatArrayOf(-32f, 16f)),
                AutoSFProfile.WN18RR to (floatArrayOf(258f, 750f) to floatArrayOf(102f, 258f)),
                AutoSFProfile.YAGO3_10 to (floatArrayOf(223f, 467f) to floatArrayOf(107f, 223f)),
            )
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            for ((profile, scores) in reference) {
                val block = AutoSF(2, 1, profile, 4)
                val shape = Shape(1, TRIPLE)
                block.initialize(manager, DataType.FLOAT32, shape)
                block.directParameters
                    .get("entities")
                    .array
                    .set(floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f))
                block.directParameters
                    .get("relations")
                    .array
                    .set(floatArrayOf(2f, 3f, 5f, 7f))
                val triples = manager.create(longArrayOf(0, 0, 1), shape)
                val store = ParameterStore(manager, false)
                block.forward(store, NDList(triples), false).use { actual ->
                    assertArrayEquals(scores.first, actual[0].toFloatArray(), 1e-5f)
                    assertArrayEquals(scores.second, actual[1].toFloatArray(), 1e-5f)
                    assertEquals(87f, actual[2].getFloat())
                }
                block.candidates(store, triples, true).use { assertArrayEquals(scores.first, it.toFloatArray(), 1e-5f) }
                block.candidates(store, triples, false).use { assertArrayEquals(scores.second, it.toFloatArray(), 1e-5f) }
            }
        }
    }

    @Test
    fun scoresTwoRowsAcrossBothCoordinatesOfEachBlock() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = AutoSF(2, 2, AutoSFProfile.FB15K_237, 8)
            val shape = Shape(2, TRIPLE)
            block.initialize(manager, DataType.FLOAT32, shape)
            block.directParameters
                .get("entities")
                .array
                .set(FloatArray(16) { (it + 1).toFloat() })
            block.directParameters
                .get("relations")
                .array
                .set(FloatArray(16) { (it / 8 + 1).toFloat() })
            val triples = manager.create(longArrayOf(0, 0, 1, 1, 1, 0), shape)
            val store = ParameterStore(manager, false)
            val expectedHeads = floatArrayOf(436f, 1236f, 296f, 872f)
            val expectedTails = floatArrayOf(148f, 436f, 872f, 2472f)
            block.forward(store, NDList(triples), false).use { outputs ->
                assertArrayEquals(expectedHeads, outputs[0].toFloatArray(), 1e-5f)
                assertArrayEquals(expectedTails, outputs[1].toFloatArray(), 1e-5f)
            }
            block.candidates(store, triples, true).use { assertArrayEquals(expectedHeads, it.toFloatArray(), 1e-5f) }
            block.candidates(store, triples, false).use { assertArrayEquals(expectedTails, it.toFloatArray(), 1e-5f) }
        }
    }

    @Test
    fun sumsCrossEntropyOverMatchingRows() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val scores = manager.create(floatArrayOf(0f, 1f, 2f, 0f), Shape(2, 2))
            val triples = manager.create(longArrayOf(0, 0, 1, 1, 0, 0), Shape(2, TRIPLE))
            val expected = (ln(1 + exp(-1.0)) + ln(1 + exp(-2.0))).toFloat()
            autoSFCrossEntropy(scores, triples, 2).use { assertEquals(expected, it.getFloat(), 1e-6f) }
        }
    }

    @Test
    fun trainsAndRanksThroughCommonRunner() {
        val args =
            arrayOf(
                "--model",
                "autosf",
                "--autosf-profile",
                "wn18rr",
                "--autosf-dimension",
                "8",
                "--batch-size",
                "2",
                "--epochs",
                "2",
                "--device",
                "cpu",
                "--seed",
                "42",
            )
        val options = parseEmbeddingOptions(args)
        assertEquals(AutoSFProfile.WN18RR, options.autosf?.profile)
        assertThrows<IllegalArgumentException> {
            parseEmbeddingOptions(arrayOf("--model", "autosf", "--autosf-dimension", "5"))
        }
        val result =
            runEmbedding(options, afterTraining = { block, _ ->
                val weights = block.parameters.values().map { it.array }
                assertTrue(weights.all { it.dataType == DataType.FLOAT32 })
                block.parameters.values().first { it.name == "entities" }.array.norm(intArrayOf(1), false).use { norms ->
                    assertTrue(norms.toFloatArray().all { it <= 1.00001f })
                }
            }).single()
        assertEquals(EvaluationSplit.TRAIN, result.split)
        assertTrue(result.filtered)
        for (metrics in listOf(result.head, result.tail)) {
            assertTrue(metrics.getValue("MRR") in 0f..1f)
            assertTrue(metrics.getValue("HIT@10") in 0f..1f)
        }
    }
}
