package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.FastTransERunOptions
import jp.live.ugai.tugraph.train.FastTransETrainer
import jp.live.ugai.tugraph.train.TripleKey
import jp.live.ugai.tugraph.train.complementEntity
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.abs

class FastTransETrainerTest {
    @Test
    fun selectsEveryUnblockedEntityExactlyOnceByRank() {
        val blocked = intArrayOf(0, 1, 3, 5, 6, 7, 9)
        assertEquals(listOf(2, 4, 8, 10), (0..3).map { complementEntity(blocked, it) })
    }

    @Test
    fun usesTheFastTransXInclusiveWorkerUpdateBudget() {
        val rows = (0L until 17).map { TripleKey(it, 0, (it + 1) % 17) }
        val options = FastTransERunOptions(dimension = 4, threads = 2, batchesPerEpoch = 3)
        assertEquals(18L, FastTransETrainer(rows, 17, 1, options, 42).updatesPerEpoch)
    }

    @Test
    fun initializesWithTheFastTransXDistributionAndProjectsOnlyEntityRows() {
        val rows = listOf(TripleKey(0, 0, 1))
        val settings = FastTransERunOptions(dimension = 1, threads = 1)
        val trainer = FastTransETrainer(rows, 8, 1, settings, 42)
        val random = java.util.Random(42)

        fun draw(): Float {
            var sample: Double
            do {
                sample = random.nextGaussian()
            } while (abs(sample) > 6.0)
            return sample.toFloat()
        }

        val relation = draw()
        val entityDraws = FloatArray(8) { draw() }
        assertTrue(abs(relation) > 1f)
        assertTrue(entityDraws.any { abs(it) > 1f })
        assertArrayEquals(floatArrayOf(relation), trainer.relations, 0f)
        assertArrayEquals(FloatArray(8) { entityDraws[it].coerceIn(-1f, 1f) }, trainer.entities, 1e-6f)
    }

    @Test
    fun updatesSharedRowsAndKeepsTheirNormsBounded() {
        val rows = (0L until 16).map { TripleKey(it, it % 2, (it + 1) % 16) }
        val settings = FastTransERunOptions(dimension = 8, threads = 4, learningRate = 0.05f, margin = 10f)
        val trainer = FastTransETrainer(rows, 16, 2, settings, 42)
        val originalEntities = trainer.entities.copyOf()
        val originalRelations = trainer.relations.copyOf()
        trainer.train(5)
        assertTrue(!trainer.entities.contentEquals(originalEntities))
        assertTrue(!trainer.relations.contentEquals(originalRelations))
        for (table in listOf(trainer.entities, trainer.relations)) {
            for (offset in table.indices step settings.dimension) {
                val normSquared = (offset until offset + settings.dimension).sumOf { (table[it] * table[it]).toDouble() }
                assertTrue(normSquared <= 1.00001)
            }
        }
    }

    @Test
    fun fallsBackToTheAvailableCorruptionDirectionAndRepeatsWithOneWorker() {
        val rows = listOf(TripleKey(0, 0, 0), TripleKey(1, 0, 0))
        val settings = FastTransERunOptions(dimension = 4, threads = 1)
        val first = FastTransETrainer(rows, 2, 1, settings, 42)
        val second = FastTransETrainer(rows, 2, 1, settings, 42)
        first.train(3)
        second.train(3)
        assertArrayEquals(first.entities, second.entities, 0f)
        assertArrayEquals(first.relations, second.relations, 0f)
        assertThrows(IllegalArgumentException::class.java) {
            val complete = rows + listOf(TripleKey(0, 0, 1), TripleKey(1, 0, 1))
            FastTransETrainer(complete, 2, 1, settings, 42)
        }
    }
}
