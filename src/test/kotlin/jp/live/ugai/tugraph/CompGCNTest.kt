package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.demo.CompGCNRunOptions
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.sqrt

class CompGCNTest {
    @Test
    fun aggregatesNormalizedComposedMessagesInEntityOrder() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val graph =
                CompGCNAdjacency(
                    manager,
                    4,
                    listOf(TripleKey(1, 0, 0), TripleKey(0, 0, 1), TripleKey(0, 1, 2), TripleKey(2, 1, 1)),
                )
            val entities = manager.create(floatArrayOf(2f, 3f, 4f, 5f), Shape(4, 1))
            val relations = manager.create(floatArrayOf(0.5f, 2f), Shape(2, 1))
            val messages = graph.aggregate(manager, entities, relations, CompGCNComposition.MULTIPLICATION)
            assertArrayEquals(floatArrayOf(0.75f + 8f / sqrt(2f), 1f, 6f / sqrt(2f), 0f), messages.toFloatArray(), 1e-6f)
        }
    }

    @Test
    fun singleDirectedEdgePassesItsMessageInEachDirection() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val entities = manager.create(floatArrayOf(2f, 3f), Shape(2, 1))
            val relations = manager.create(floatArrayOf(1f), Shape(1, 1))
            val forward = CompGCNAdjacency(manager, 2, listOf(TripleKey(0, 0, 1)))
            val inverse = CompGCNAdjacency(manager, 2, listOf(TripleKey(1, 0, 0)))
            assertArrayEquals(
                floatArrayOf(3f, 0f),
                forward.aggregate(manager, entities, relations, CompGCNComposition.MULTIPLICATION).toFloatArray(),
                1e-6f,
            )
            assertArrayEquals(
                floatArrayOf(0f, 2f),
                inverse.aggregate(manager, entities, relations, CompGCNComposition.MULTIPLICATION).toFloatArray(),
                1e-6f,
            )
        }
    }

    @Test
    fun sharedCorrelationMatchesEdgewiseOutputsAndGradients() {
        for (width in listOf(4L, 5L)) checkSharedCorrelation(width)
    }

    private fun checkSharedCorrelation(width: Long) {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val graph =
                CompGCNAdjacency(
                    manager,
                    4,
                    listOf(TripleKey(0, 0, 2), TripleKey(0, 1, 1), TripleKey(1, 0, 0), TripleKey(2, 1, 0)),
                )
            val weights = manager.create(FloatArray(4 * width.toInt()) { it * 0.05f - 0.3f }, Shape(4, width))

            fun run(shared: Boolean): List<FloatArray> =
                manager.newSubManager().use { scope ->
                    val entities = scope.create(FloatArray(4 * width.toInt()) { it * 0.04f - 0.24f }, Shape(4, width))
                    val relations = scope.create(FloatArray(2 * width.toInt()) { 0.33f - it * 0.09f }, Shape(2, width))
                    entities.setRequiresGradient(true)
                    relations.setRequiresGradient(true)
                    scope.engine.newGradientCollector().use { collector ->
                        val output =
                            if (shared) {
                                graph.aggregateCorrelation(scope, entities.rfft(width, 1).conj(), relations.rfft(width, 1), width)
                            } else {
                                graph.aggregate(scope, entities, relations, CompGCNComposition.CORRELATION)
                            }
                        collector.backward(output.mul(weights).sum())
                        listOf(output.toFloatArray(), entities.gradient.toFloatArray(), relations.gradient.toFloatArray())
                    }
                }
            val edgewise = run(false)
            val shared = run(true)
            for ((expected, actual) in edgewise.zip(shared)) assertArrayEquals(expected, actual, 1e-6f)
        }
    }

    @Test
    fun trainsAndEvaluatesWithEachDecoder(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n1\t0\t2\n2\t1\t3\n3\t1\t0\n")
        val test = Files.writeString(directory.resolve("test.tsv"), "1\t1\t3\n")
        for (decoder in CompGCNDecoder.entries) {
            val result =
                runEmbedding(
                    EmbeddingRunOptions(
                        "compgcn",
                        train = train.toString(),
                        test = test.toString(),
                        device = Device.cpu(),
                        epochs = 1,
                        seed = 42,
                        compgcn = CompGCNRunOptions(dimension = 8, layers = 2, bases = 2, decoder = decoder, gridHeight = 2, batchSize = 4),
                    ),
                ).single()
            assertEquals(EvaluationSplit.TEST, result.split)
            assertTrue(result.filtered)
            assertTrue(result.head.getValue("MRR") in 0f..1f && result.tail.getValue("MRR") in 0f..1f, decoder.name)
        }
    }

    @Test
    fun trainsRawTransEWithSubtractionAndWithoutRelationBases(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n1\t0\t2\n")
        val result =
            runEmbedding(
                EmbeddingRunOptions(
                    "compgcn",
                    train = train.toString(),
                    device = Device.cpu(),
                    epochs = 1,
                    filtered = false,
                    seed = 42,
                    compgcn =
                        CompGCNRunOptions(
                            dimension = 4,
                            bases = 0,
                            composition = CompGCNComposition.SUBTRACTION,
                            decoder = CompGCNDecoder.TRANSE,
                        ),
                ),
            ).single()
        assertEquals(EvaluationSplit.TRAIN, result.split)
        assertEquals(false, result.filtered)
        assertTrue(result.head.getValue("MRR") in (1f / 3f)..1f)
        assertTrue(result.tail.getValue("MRR") in (1f / 3f)..1f)
    }
}
