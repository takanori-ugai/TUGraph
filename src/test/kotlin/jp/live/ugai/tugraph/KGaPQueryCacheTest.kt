package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.TripleLinks
import jp.live.ugai.tugraph.demo.rankCandidates
import jp.live.ugai.tugraph.demo.rankLinkPredictions
import jp.live.ugai.tugraph.demo.rankScoredTriples
import jp.live.ugai.tugraph.kgap.KGaPPrompt
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.nio.file.Path

class KGaPQueryCacheTest {
    @Test
    fun cachedQueriesMatchFullScoringOnCpu() = compareQueries(Device.cpu())

    @Test
    fun cachedQueriesMatchFullScoringOnGpu() {
        NDManager.newBaseManager(Device.cpu()).use {
            assumeTrue(it.engine.gpuCount > 0)
        }
        compareQueries(Device.gpu())
    }

    private fun compareQueries(device: Device) {
        val bundle = Path.of(requireNotNull(javaClass.getResource("/kgap-tiny/decoder/config.json")).toURI()).parent.parent
        val entities = listOf("alpha", "beta gamma", "delta alpha beta", "", "alpha beta gamma delta")
        val relations = listOf("joins", "reverse joins")
        NDManager.newBaseManager(device).use { manager ->
            val graph =
                NDList(
                    manager.create(FloatArray(entities.size * 2) { it / 10f }, Shape(entities.size.toLong(), 1, 2)),
                    manager.create(floatArrayOf(0.6f, 0.7f, 0.9f, 0.8f), Shape(2, 2)),
                )
            KGaPPrompt(manager, bundle, graph, entities, relations, prefixLength = 1).use { prompt ->
                val queries = listOf(TripleKey(0, 0, 1), TripleKey(2, 0, 4))
                prompt.step(queries)

                fun inverse(row: TripleKey) = TripleKey(row.tail, row.rel + 1, row.head)

                for (query in queries + queries.map(::inverse)) {
                    prompt.withQueryScorer(query.head, query.rel) { score ->
                        for (ids in listOf(listOf(query.tail), listOf(3L), listOf(2L, 3L, 4L), listOf(0L, 1L))) {
                            assertArrayEquals(
                                prompt.scores(ids.map { query.copy(tail = it) }),
                                score(ids),
                                2e-5f,
                            )
                        }
                    }
                }
                val known = TripleLinks(queries + TripleKey(0, 0, 4))
                for (filter in listOf(null, known)) {
                    val expected =
                        rankScoredTriples(EvaluationSplit.TEST, queries, filter, entities.size, 2) { head, rows ->
                            prompt.scores(if (head) rows.map(::inverse) else rows)
                        }
                    val cached =
                        rankLinkPredictions(EvaluationSplit.TEST, queries, filter, entities.size) { head, row, candidates ->
                            val query = if (head) inverse(row) else row
                            prompt.withQueryScorer(query.head, query.rel) { score ->
                                rankCandidates(row, query.tail, candidates, 2, score)
                            }
                        }
                    assertEquals(expected, cached)
                }
            }
        }
    }
}
