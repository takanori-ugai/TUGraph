package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.FastTransHRunOptions
import jp.live.ugai.tugraph.train.FastTransHTrainer
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test

class FastTransHTrainerTest {
    @Test
    fun matchesReferenceUpdatesAcrossTwoBatches() {
        val trainer =
            FastTransHTrainer(
                listOf(TripleKey(0, 0, 1)),
                entityCount = 2,
                relationCount = 1,
                FastTransHRunOptions(dimension = 2, threads = 1, batchesPerEpoch = 2),
                seed = 42,
            )

        trainer.train(1)

        // Fast-TransX binary output using the same initial weights and two one-sample batches.
        assertArrayEquals(floatArrayOf(-0.47693330f, -0.55549514f, 0.14248882f, 0.34431139f), trainer.entities, 1e-7f)
        assertArrayEquals(floatArrayOf(0.57095265f, 0.45970398f), trainer.relations, 1e-7f)
        assertArrayEquals(floatArrayOf(-0.50416738f, -0.86360598f), trainer.normals, 1e-7f)
    }
}
