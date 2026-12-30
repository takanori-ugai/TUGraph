package jp.live.ugai.tugraph

import ai.djl.Device
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.RescalRunOptions
import jp.live.ugai.tugraph.demo.runEmbedding
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Files
import java.nio.file.Path

class FastRescalTrainerTest {
    @Test
    fun compactRelationUpdatesMatchFullVocabularyTraining(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n1\t1\t2\n1\t0\t2\n2\t0\t0\n")
        val test = Files.writeString(directory.resolve("test.tsv"), "0\t2\t2\n")
        val settings = RescalRunOptions(rank = 4, batchSize = 2, regularization = 0.01f)
        val options =
            EmbeddingRunOptions(
                "rescal",
                train.toString(),
                test = test.toString(),
                device = Device.cpu(),
                epochs = 2,
                seed = 42,
                rescal = settings,
            )
        val weights = mutableListOf<List<FloatArray>>()

        fun train(model: String) =
            runEmbedding(options.copy(model = model), afterTraining = { block, _ ->
                weights.add(
                    listOf("entities", "relations").map {
                        block.parameters
                            .get(it)
                            .array
                            .toFloatArray()
                    },
                )
            })

        val reference = train("rescal")
        val optimized = train("fast-rescal")

        assertArrayEquals(weights[0][0], weights[1][0], 1e-6f)
        assertArrayEquals(weights[0][1], weights[1][1], 1e-6f)
        assertEquals(reference, optimized)
    }

    @Test
    fun bothCliVariantsUseTheSameTrainingSettings() {
        fun parse(model: String) =
            parseEmbeddingOptions(
                "--model $model --embedding-dim 4 --batch-size 3 --learning-rate 0.02"
                    .split(' ')
                    .toTypedArray(),
            ).rescal

        assertEquals(RescalRunOptions(rank = 4, batchSize = 3, learningRate = 0.02f), parse("fast-rescal"))
        assertEquals(parse("rescal"), parse("fast-rescal"))
    }
}
