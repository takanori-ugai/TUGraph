package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.FastRescalRunOptions
import jp.live.ugai.tugraph.train.FastRescalTrainer
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.random.Random

class FastRescalTrainerTest {
    @Test
    fun updatesTheBilinearMatrixFromTheBatchSnapshot() {
        val triple = TripleKey(0, 0, 1)
        val options = FastRescalRunOptions(dimension = 2, threads = 1, batchesPerEpoch = 1, margin = 100f)
        val directions = mutableSetOf<Boolean>()
        for (seed in 0..3) {
            val trainer = FastRescalTrainer(listOf(triple), 2, 1, options, seed)
            val initial = trainer.entities.copyOf()
            val expected = trainer.relations.copyOf()
            val random = Random(Random(seed).nextLong())
            repeat(2) {
                assertEquals(0, random.nextInt(1))
                val corruptHead = random.nextBoolean()
                directions.add(corruptHead)
                assertEquals(0, random.nextInt(1))
                val negativeHead = if (corruptHead) 1 else 0
                val negativeTail = if (corruptHead) 1 else 0
                for (row in 0..1) {
                    for (column in 0..1) {
                        val positive = initial[row] * initial[2 + column]
                        val negative = initial[2 * negativeHead + row] * initial[2 * negativeTail + column]
                        expected[row * 2 + column] += options.learningRate * (positive - negative)
                    }
                }
            }
            trainer.train(1)
            assertArrayEquals(expected, trainer.relations, 1e-6f)
            assertTrue(!initial.contentEquals(trainer.entities))
        }
        assertEquals(setOf(false, true), directions)
    }

    @Test
    fun exposesTheFastTrainingOptionsThroughTheCli() {
        val options =
            parseEmbeddingOptions(
                "--model fast-rescal --embedding-dim 4 --threads 2 --batches-per-epoch 3 --learning-rate 0.02 --margin 0.5"
                    .split(' ')
                    .toTypedArray(),
            )
        assertEquals(FastRescalRunOptions(4, 2, 0.02f, 0.5f, 3), options.fastRescal)
    }
}
