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
import kotlin.math.sqrt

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
    fun initializesBothTablesFromUniformRowsAndNormalizesThem() {
        val rows = listOf(TripleKey(0, 0, 1))
        val settings = FastTransERunOptions(dimension = 4, threads = 1)
        val trainer = FastTransETrainer(rows, 2, 1, settings, 42)
        val random = java.util.Random(42)
        val bound = 6.0 / sqrt(settings.dimension.toDouble())
        for (table in listOf(trainer.relations, trainer.entities)) {
            for (offset in table.indices step settings.dimension) {
                val uniform = FloatArray(settings.dimension) { ((2.0 * random.nextDouble() - 1.0) * bound).toFloat() }
                val uniformNorm = sqrt(uniform.sumOf { it.toDouble() * it })
                val actual = table.copyOfRange(offset, offset + settings.dimension)
                assertEquals(1.0, actual.sumOf { it.toDouble() * it }, 1e-6)
                assertArrayEquals(FloatArray(uniform.size) { (uniform[it] / uniformNorm).toFloat() }, actual, 1e-6f)
            }
        }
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
