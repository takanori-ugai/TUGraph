package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.FastTransRRunOptions
import jp.live.ugai.tugraph.train.FastTransRTrainer
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test

class FastTransRTrainerTest {
    @Test
    fun publishesL1UpdatesToTheNextBatch() {
        val trainer =
            FastTransRTrainer(
                listOf(TripleKey(0, 0, 1)),
                entityCount = 2,
                relationCount = 1,
                FastTransRRunOptions(dimension = 1, threads = 1, batchesPerEpoch = 2),
                seed = 42,
                warmStart = floatArrayOf(0f, 0.25f) to floatArrayOf(0f),
            )

        trainer.train(1)

        // Either false triple is a self-loop. It changes the relation but not the entities or projection.
        assertArrayEquals(floatArrayOf(0.00199975f, 0.24800025f), trainer.entities, 1e-7f)
        assertArrayEquals(floatArrayOf(0.004f), trainer.relations, 1e-7f)
        assertArrayEquals(floatArrayOf(0.999502f), trainer.matrices, 1e-7f)
    }
}
