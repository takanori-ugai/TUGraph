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
    fun directionalBatchesMatchExpandedScoresAndGradientsForAllVariants() {
        for (variant in TripleREVariant.entries) {
            NDManager.newBaseManager(Device.cpu()).use { manager ->
                val block = TripleRE(4, 2, 2, variant)
                val triples = listOf(TripleKey(0, 0, 1), TripleKey(2, 1, 3))
                val negatives = longArrayOf(2, 0, 1, 2)
                block.initialize(manager, DataType.FLOAT32, Shape(2, TRIPLE))
                val weights = block.parameters.values().map { it.array }
                val store = ParameterStore(manager, false)
                for (corruptHead in listOf(false, true)) {
                    val expanded =
                        triples
                            .flatMapIndexed { index, row ->
                                listOf(row) +
                                    (0 until 2).map {
                                        val candidate = negatives[index * 2 + it]
                                        if (corruptHead) row.copy(head = candidate) else row.copy(tail = candidate)
                                    }
                            }.flatMap { listOf(it.head, it.rel, it.tail) }
                            .toLongArray()
                    val expected =
                        manager.engine.newGradientCollector().use { collector ->
                            val input = manager.create(expanded, Shape(6, TRIPLE))
                            block.forward(store, NDList(input), true).use { scores ->
                                collector.backward(scores.head().sum())
                                scores.head().toFloatArray()
                            }
                        }
                    val gradients =
                        weights.map { weight ->
                            weight.gradient.use {
                                val values = it.toFloatArray()
                                it.muli(0f)
                                values
                            }
                        }
                    manager.engine.newGradientCollector().use { collector ->
                        block.scoreTrainingBatch(manager, store, triples, negatives, 2, corruptHead).use { scores ->
                            collector.backward(scores[0].sum().add(scores[1].sum()))
                            assertArrayEquals(floatArrayOf(expected[0], expected[3]), scores[0].toFloatArray(), 1e-6f)
                            assertArrayEquals(
                                floatArrayOf(expected[1], expected[2], expected[4], expected[5]),
                                scores[1].toFloatArray(),
                                1e-6f,
                            )
                        }
                    }
                    for ((weight, gradient) in weights.zip(gradients)) {
                        weight.gradient.use {
                            assertArrayEquals(gradient, it.toFloatArray(), 1e-5f)
                            it.muli(0f)
                        }
                    }
                }
            }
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
