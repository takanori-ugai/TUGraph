package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.xke.XkePaths
import jp.live.ugai.tugraph.xke.XkeStep
import jp.live.ugai.tugraph.xke.XkeTriple
import jp.live.ugai.tugraph.xke.XkeTrueOptions
import jp.live.ugai.tugraph.xke.runXkeTrue
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class XkeTrueTest {
    @Test
    fun reportsActualClassCountsWhenNoCorruptionIsAvailable() {
        val result =
            runXkeTrue(
                train = listOf(XkeTriple(0, 0, 1), XkeTriple(1, 0, 0)),
                validation = listOf(XkeTriple(1, 0, 1)),
                test = listOf(XkeTriple(0, 0, 0)),
                numEntities = 2,
            ) { rows -> FloatArray(rows.size) }
        assertEquals(1, result.test.examples)
        assertEquals(1, result.test.positiveExamples)
        assertEquals(0, result.test.negativeExamples)
    }

    @Test
    fun featuresExcludeQueryEdgesAndPreserveReverseSteps() {
        val query = XkeTriple(0, 9, 4)
        val edges = listOf(query, XkeTriple(0, 1, 1), XkeTriple(2, 2, 1), XkeTriple(2, 3, 3), XkeTriple(3, 4, 4))
        val graph = XkePaths(edges, 4, 128, 32)
        assertEquals(setOf(listOf(XkeStep(1), XkeStep(2, inverse = true), XkeStep(3), XkeStep(4))), graph.features(query))
    }

    @Test
    fun calibrationAndRulesAreLearnedWithoutTestEdgesOrRepeatedNegatives() {
        val direct = (0L..6L).map { XkeTriple(3 * it, 2, 3 * it + 2) }
        val paths = (0L..6L).flatMap { listOf(XkeTriple(3 * it, 0, 3 * it + 1), XkeTriple(3 * it + 1, 1, 3 * it + 2)) }
        val train = paths + direct.take(5)
        val valid = listOf(direct[5])
        val test = listOf(direct[6], XkeTriple(1, 2, 4))
        val facts = (train + valid + test).toSet()
        val scored = HashSet<XkeTriple>()
        val result =
            runXkeTrue(train, valid, test, 21, XkeTrueOptions(minimumSupport = 1, epochs = 100)) { rows ->
                assertTrue(rows.all(scored::add))
                FloatArray(rows.size) { if (rows[it] in facts) 2f else -2f }
            }
        assertEquals(1.0, result.test.teacherAccuracy, 1e-6)
        assertTrue(result.test.fidelity > 0.0)
        val rule =
            result.model
                .explain(direct.last())
                .rules
                .single { it.path == listOf(XkeStep(0), XkeStep(1)) }
        assertTrue(rule.weight > 0)
        assertTrue(
            result.model
                .explain(test.last())
                .rules
                .isEmpty(),
        )
        assertFalse(
            result.model
                .explain(direct.last())
                .rules
                .any { it.path == listOf(XkeStep(2)) },
        )
    }

    @Test
    fun parallelSearchPreservesReportsAndExplanations() {
        val facts = (0L until 40).map { XkeTriple(3 * it, 2, 3 * it + 2) }
        val paths =
            (0L until 40).flatMap {
                listOf(XkeTriple(3 * it, 0, 3 * it + 1), XkeTriple(3 * it + 1, 1, 3 * it + 2))
            }
        val known = (facts + paths).toSet()

        fun run(workers: Int) =
            runXkeTrue(
                paths + facts.take(24),
                facts.subList(24, 26),
                facts.drop(26),
                120,
                XkeTrueOptions(pathWorkers = workers),
            ) { rows -> FloatArray(rows.size) { if (rows[it] in known) 1f else -1f } }

        val sequential = run(1)
        val parallel = run(4)
        assertEquals(sequential.test, parallel.test)
        for (query in facts) assertEquals(sequential.model.explain(query), parallel.model.explain(query))
    }
}
