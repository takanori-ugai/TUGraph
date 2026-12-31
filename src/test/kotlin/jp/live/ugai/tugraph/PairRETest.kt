package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class PairRETest {
    @Test
    fun matchesAuthorPairScores() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = PairRE(2, 1, 2)
            val actual = score(manager, block, floatArrayOf(3f, 0f, 0f, 4f), floatArrayOf(2f, 4f, 5f, 3f))
            assertEquals(1f, actual, 1e-6f)
        }
    }

    @Test
    fun sharedBatchMatchesExpandedScoresAndGradientsWithDenseNormalization() {
        assertSharedBatchMatchesExpandedScoresAndGradients(3)
    }

    @Test
    fun sharedBatchMatchesExpandedScoresAndGradientsWithSparseNormalization() {
        assertSharedBatchMatchesExpandedScoresAndGradients(12)
    }

    private fun assertSharedBatchMatchesExpandedScoresAndGradients(entityCount: Long) {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = PairRE(entityCount, 2, 2)
            val shape = Shape(2, TRIPLE)
            block.initialize(manager, DataType.FLOAT32, shape)
            val parameters = block.parameters.values().map { it.array }
            block.directParameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 3f, -1f, 2f, 4f).copyOf(entityCount.toInt() * 2))
            block.directParameters
                .get("relations")
                .array
                .set(floatArrayOf(2f, 1f, 3f, 1f, -2f, 2f, 1f, 3f))
            val triples = listOf(TripleKey(0, 0, 1), TripleKey(1, 1, 2))
            val ids = longArrayOf(2, 0, 0, 1)
            val expandedIds =
                listOf(
                    longArrayOf(0, 0, 1, 1, 1, 2, 0, 0, 2, 0, 0, 0, 1, 1, 0, 1, 1, 1),
                    longArrayOf(0, 0, 1, 1, 1, 2, 2, 0, 1, 0, 0, 1, 0, 1, 2, 1, 1, 2),
                )
            for ((direction, expanded) in expandedIds.withIndex()) {
                val store = ParameterStore(manager, false)
                val expected =
                    manager.engine.newGradientCollector().use { collector ->
                        val input = manager.create(expanded, Shape(6, TRIPLE))
                        block.forward(store, NDList(input), true).use { output ->
                            collector.backward(output.head().sum())
                            output.head().toFloatArray()
                        }
                    }
                val gradients =
                    parameters.map { weight ->
                        weight.gradient.use {
                            val values = it.toFloatArray()
                            it.muli(0f)
                            values
                        }
                    }
                manager.engine.newGradientCollector().use { collector ->
                    block.scoreTrainingBatch(manager, store, triples, ids, 2, direction == 1).use { scores ->
                        collector.backward(scores[0].sum().add(scores[1].sum()))
                        assertArrayEquals(expected.copyOfRange(0, 2), scores[0].toFloatArray(), 1e-6f)
                        assertArrayEquals(expected.copyOfRange(2, 6), scores[1].toFloatArray(), 1e-6f)
                    }
                }
                for ((parameter, gradient) in parameters.zip(gradients)) {
                    parameter.gradient.use {
                        assertArrayEquals(gradient, it.toFloatArray(), 1e-6f)
                        it.muli(0f)
                    }
                }
            }
        }
    }

    @Test
    fun trainsAndRanksThroughCommonRunner() {
        val model = "pairre"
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
        val result =
            runEmbedding(options, afterTraining = { block, _ ->
                val weights = block.parameters.values()
                assertEquals(2, weights.size)
                assertTrue(weights.all { it.array.dataType == DataType.FLOAT32 })
            }).single()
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
