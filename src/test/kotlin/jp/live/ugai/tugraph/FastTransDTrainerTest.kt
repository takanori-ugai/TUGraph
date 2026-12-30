package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.FastTransDRunOptions
import jp.live.ugai.tugraph.train.FastTransDTrainer
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test

class FastTransDTrainerTest {
    @Test
    fun matchesReferenceUpdatesAcrossTwoBatches() {
        val trainer =
            FastTransDTrainer(
                listOf(TripleKey(0, 0, 1)),
                entityCount = 2,
                relationCount = 1,
                FastTransDRunOptions(dimension = 1, threads = 1, batchesPerEpoch = 2),
                seed = 42,
                warmStart = floatArrayOf(0f, 0.25f) to floatArrayOf(0f),
            )

        trainer.train(1)

        // Fast-TransX binary output with the same initial weights and two one-sample batches.
        assertArrayEquals(floatArrayOf(0.0019997703f, 0.2480002f), trainer.entities, 1e-7f)
        assertArrayEquals(floatArrayOf(0.004f), trainer.relations, 1e-7f)
        assertArrayEquals(floatArrayOf(-0.00045778457f), trainer.relationDirections, 1e-7f)
        assertArrayEquals(floatArrayOf(1f, 0.91940802f), trainer.entityDirections, 1e-7f)
    }
}
