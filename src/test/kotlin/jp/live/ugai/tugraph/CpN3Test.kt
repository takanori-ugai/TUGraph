package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.TripleLinks
import jp.live.ugai.tugraph.demo.rankCpN3
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Files
import java.nio.file.Path

class CpN3Test {
    @Test
    fun exactRanksUseReciprocalRelationsAndFilterKnownCandidates() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = CpN3(3, 1, 1, 0.001f, 0.5f)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            // The query endpoints select subject factors with opposite signs.
            block.parameters
                .get("subjects")
                .array
                .set(floatArrayOf(-1f, 2f, 3f))
            block.parameters
                .get("predicates")
                .array
                .set(floatArrayOf(1f, -1f))
            block.parameters
                .get("objects")
                .array
                .set(floatArrayOf(2f, 1f, 3f))
            val query = TripleKey(1, 0, 0)
            val known = TripleLinks(listOf(query, query.copy(head = 0), query.copy(tail = 2)))
            val split = EvaluationSplit.TEST
            val raw = rankCpN3(manager, block, split, listOf(query), null, 3, 1, 1)
            val filtered = rankCpN3(manager, block, split, listOf(query), known, 3, 1, 1)
            assertEquals(1f / 3f, raw.head.getValue("MRR"))
            assertEquals(0.5f, raw.tail.getValue("MRR"))
            assertEquals(0.5f, filtered.head.getValue("MRR"))
            assertEquals(1f, filtered.tail.getValue("MRR"))
        }
    }

    @Test
    fun scoresIndependentFactorsAndPenalizesOnlyObservedFactors() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val input = manager.create(longArrayOf(0, 0, 1, 1, 1, 0), Shape(2, 3))
            val block = CpN3(2, 1, 2, 0.001f, 0.5f)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("subjects")
                .array
                .set(floatArrayOf(1f, -2f, 3f, 1f))
            block.parameters
                .get("predicates")
                .array
                .set(floatArrayOf(2f, 1f, -1f, 2f))
            block.parameters
                .get("objects")
                .array
                .set(floatArrayOf(1f, 3f, 4f, 2f))
            block.forward(ParameterStore(manager, false), NDList(input), true).use { output ->
                assertArrayEquals(floatArrayOf(-4f, 4f, 3f, -8f), output[0].toFloatArray(), 1e-6f)
                // Each row regularizes its observed subject, predicate and object vectors.
                assertEquals(38.75f, output[1].getFloat(), 1e-6f)
            }
        }
    }

    @Test
    fun trainsAndReportsFilteredRanksThroughCommonOptions(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n2\t0\t1\n")
        val test = Files.writeString(directory.resolve("test.tsv"), "1\t0\t2\n")
        val options =
            parseEmbeddingOptions(
                arrayOf(
                    "--model",
                    "cp-n3",
                    "--train",
                    train.toString(),
                    "--test",
                    test.toString(),
                    "--device",
                    "cpu",
                    "--epochs",
                    "2",
                    "--seed",
                    "42",
                    "--embedding-rank",
                    "8",
                    "--batch-size",
                    "3",
                ),
            )
        assertEquals(8L, options.cpN3?.rank)
        val result = runEmbedding(options).single()
        assertTrue(result.filtered)
        for (side in listOf(result.head, result.tail)) {
            assertTrue(side.getValue("MRR") in (1f / 3f)..1f)
            assertEquals(1f, side.getValue("HIT@10"))
        }
    }
}
