package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.FastTransERunOptions
import jp.live.ugai.tugraph.train.FastTransETrainer
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class FastTransETrainerTest {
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
