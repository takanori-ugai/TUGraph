package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.PTransEPaths
import jp.live.ugai.tugraph.demo.RelationPath
import jp.live.ugai.tugraph.demo.pTransEShortlist
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Files
import java.nio.file.Path

class PTransETest {
    @Test
    fun knownAlternativeDoesNotDisplaceTargetInFilteredShortlist() {
        val distances = floatArrayOf(0f, 1f, 2f)
        assertEquals(listOf(0), pTransEShortlist(distances, 0, 3, 1, 1, emptySet()).toList())
        assertEquals(listOf(1), pTransEShortlist(distances, 0, 3, 1, 1, setOf(0L, 1L)).toList())
    }

    @Test
    fun pcraNormalizesResourceAndCountsEachWalkForConfidence() {
        val graph =
            PTransEPaths(
                listOf(
                    TripleKey(0, 0, 1),
                    TripleKey(0, 0, 2),
                    TripleKey(1, 1, 3),
                    TripleKey(1, 1, 4),
                    TripleKey(2, 1, 3),
                    TripleKey(0, 2, 3),
                ),
                3,
            )
        val path = RelationPath(0, 1)
        val evidence = graph.paths(0, 3).single { it.path == path }
        assertEquals(2L, evidence.walks)
        assertEquals(0.75 / 1.75, evidence.reliability, 1e-12)
        assertEquals(2.0 / 3.0, graph.confidence(path, 2), 1e-12)
        assertEquals(TripleKey(3, 5, 0), graph.inverse(TripleKey(0, 2, 3)))
        assertEquals(2L, graph.paths(3, 0).single { it.path == RelationPath(4, 3) }.walks)
    }

    @Test
    fun allCompositionsTrainAndRankThroughCommonCliOptions(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n1\t1\t2\n0\t1\t2\n2\t0\t3\n")
        val test = Files.writeString(directory.resolve("test.tsv"), "0\t0\t3\n")
        for (composition in PTransEComposition.entries) {
            val options =
                parseEmbeddingOptions(
                    arrayOf(
                        "--model",
                        "ptranse",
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
                        "--ptranse-composition",
                        composition.name,
                        "--embedding-dim",
                        "8",
                        "--batch-size",
                        "3",
                        "--ptranse-rerank",
                        "10",
                    ),
                )
            assertEquals(composition, options.ptranse?.composition)
            var callbackCalled = false
            val result =
                runEmbedding(options, afterTraining = { block, data ->
                    assertTrue(block is PTransE)
                    assertEquals(4, data.numTriples)
                    callbackCalled = true
                }).single()
            assertTrue(callbackCalled)
            assertTrue(result.filtered)
            for (metrics in listOf(result.head, result.tail)) {
                assertTrue(metrics.getValue("MRR") in 0.25f..1f)
                assertEquals(1f, metrics.getValue("HIT@10"))
            }
        }
    }
}
