package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.runEmbedding
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.sqrt

class TripleRETest {
    @Test
    fun matchesAuthorTripleScores() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val v1 = TripleRE(2, 1, 2, TripleREVariant.V1)
            val v2 = TripleRE(2, 1, 2, TripleREVariant.V2)
            val cases =
                listOf(
                    Triple(v1, floatArrayOf(2f, 4f, 1f, -2f, 5f, 3f), -2f),
                    Triple(v2, floatArrayOf(2f, 4f, 1f, -2f, 5f, 3f), -4f),
                )
            for ((block, relation, expected) in cases) {
                val score = score(manager, block, floatArrayOf(3f, 0f, 0f, 4f), relation)
                assertEquals(expected, score, 1e-6f)
            }
        }
    }

    @Test
    fun tripleV3UsesBothEntityInteractionsAndRelationProjections() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TripleRE(2, 1, 1, TripleREVariant.V3)
            val actual = score(manager, block, floatArrayOf(1f, 0f, 1f, 0f, 2f, 2f), floatArrayOf(3f, 1f, 2f))
            assertEquals(6f - (1.5f + 1f / sqrt(2f)), actual, 1e-6f)
        }
    }

    @Test
    fun trainsAndRanksThroughCommonRunner() {
        val model = "triplere"
        val args =
            arrayOf(
                "--model",
                model,
                "--$model-dimension",
                "8",
                "--batch-size",
                "2",
                "--epochs",
                "2",
                "--device",
                "cpu",
                "--seed",
                "42",
            )
        val options = parseEmbeddingOptions(args)
        val snapshots = mutableListOf<FloatArray>()

        fun evaluate(epochs: Int) =
            runEmbedding(options.copy(epochs = epochs), afterTraining = { block, _ ->
                val weights = block.parameters.values()
                assertEquals(2, weights.size)
                assertTrue(weights.all { it.array.dataType == DataType.FLOAT32 })
                snapshots.add(weights.first { it.name == "entities" }.array.toFloatArray())
            }).single()
        evaluate(1)
        val result = evaluate(2)
        assertTrue(!snapshots[0].contentEquals(snapshots[1]), "A second epoch must update the entity embeddings")
        assertEquals(EvaluationSplit.TRAIN, result.split)
        assertTrue(result.filtered)
        for (metrics in listOf(result.head, result.tail)) {
            assertTrue(metrics.getValue("MRR") in 0f..1f)
            assertTrue(metrics.getValue("HIT@10") in 0f..1f)
        }
    }

    private fun score(
        manager: NDManager,
        model: TripleScoringBlock,
        entityWeights: FloatArray,
        relationWeights: FloatArray,
    ): Float {
        val shape = Shape(1, TRIPLE)
        model.initialize(manager, DataType.FLOAT32, shape)
        model.directParameters
            .get("entities")
            .array
            .set(entityWeights)
        model.directParameters
            .get("relations")
            .array
            .set(relationWeights)
        val input = manager.create(longArrayOf(0, 0, 1), shape)
        return model.forward(ParameterStore(manager, false), NDList(input), false).use { it.head().getFloat(0) }
    }
}
