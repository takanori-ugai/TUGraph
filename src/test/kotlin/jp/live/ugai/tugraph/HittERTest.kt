package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.EvaluationSplit
import jp.live.ugai.tugraph.demo.HittERNeighborhoods
import jp.live.ugai.tugraph.demo.HittERRunOptions
import jp.live.ugai.tugraph.demo.hitterCrossEntropy
import jp.live.ugai.tugraph.demo.hitterRank
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.train.HittERAdamax
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Files
import java.nio.file.Path
import kotlin.random.Random

class HittERTest {
    @Test
    fun neighborhoodUsesDirectionalRelationIdsAndLatestEdgePerPair() {
        val direct = TripleKey(0, 0, 1)
        val other = TripleKey(0, 1, 1)
        val remaining = TripleKey(0, 1, 2)
        val graph = HittERNeighborhoods(listOf(direct, other, remaining, direct), 3, 2, 42)
        assertEquals(listOf(TripleKey(1, 0, 0)), graph.sample(1, 8, null))
        assertEquals(setOf(graph.targetEdge(direct), graph.targetEdge(remaining)), graph.sample(0, 8, Random(42)).toSet())
        assertEquals(listOf(TripleKey(2, 1, 0)), graph.sample(2, 8, null))
    }

    @Test
    fun adamaxUsesWarmupAndClippedGradient() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val weight = manager.create(floatArrayOf(2f))
            val grad = manager.create(floatArrayOf(3f))
            val optimizer = HittERAdamax(totalSteps = 10, peakLearningRate = 0.01f)
            optimizer.update("weight", weight, grad)
            assertEquals(2f, weight.getFloat(0), 1e-7f)
            optimizer.update("weight", weight, grad)
            assertEquals(1.9979f, weight.getFloat(0), 1e-6f)
        }
    }

    @Test
    fun authorProfilesUseDatasetSpecificTrainingSettings() {
        val default = parseEmbeddingOptions(arrayOf("--model", "hitter"))
        assertEquals(300, default.epochs)
        assertEquals(HittERRunOptions(), default.hitter)
        val wn18rr = parseEmbeddingOptions(arrayOf("--model", "hitter", "--hitter-profile", "wn18rr"))
        assertEquals(500, wn18rr.epochs)
        assertEquals(HittERRunOptions.wn18rr(), wn18rr.hitter)
    }

    @Test
    fun rankingUsesRoundedMeanRankAndSeparatelyScoredTarget() {
        val scores = floatArrayOf(100f, 3f, 9f, 1f, 1f)
        assertEquals(3, hitterRank(scores, 0, scores.size, 2, 1f, setOf(0L)))
        assertEquals(2, hitterRank(scores, 0, scores.size, 2, 1f, setOf(0L, 3L, 4L)))
    }

    @Test
    fun wn18rrLossUsesOffTargetLabelSmoothing() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val logits = manager.zeros(Shape(1, 3))
            val labels = manager.create(longArrayOf(1), Shape(1, 1))
            val expected = kotlin.math.ln(3.0) + 0.9 * kotlin.math.ln(0.9) + 0.1 * kotlin.math.ln(0.05)
            assertEquals(expected.toFloat(), hitterCrossEntropy(logits, labels, 0.1f).getFloat(0), 1e-6f)
        }
    }

    @Test
    fun trainsAndReportsFilteredHeadAndTailMetrics(
        @TempDir directory: Path,
    ) {
        val train = Files.writeString(directory.resolve("train.tsv"), "0\t0\t1\n1\t0\t2\n2\t1\t3\n3\t1\t0\n")
        val valid = Files.writeString(directory.resolve("valid.tsv"), "0\t1\t2\n")
        val test = Files.writeString(directory.resolve("test.tsv"), "1\t1\t3\n")
        val results =
            runEmbedding(
                EmbeddingRunOptions(
                    "hitter",
                    train = train.toString(),
                    valid = valid.toString(),
                    test = test.toString(),
                    device = Device.cpu(),
                    epochs = 5,
                    seed = 42,
                    hitter =
                        HittERRunOptions.wn18rr().copy(
                            dimension = 8,
                            heads = 2,
                            entityLayers = 1,
                            contextLayers = 1,
                            neighbors = 2,
                            batchSize = 4,
                        ),
                ),
            )
        assertEquals(listOf(EvaluationSplit.VALID, EvaluationSplit.TEST), results.map { it.split })
        for (result in results) {
            assertTrue(result.filtered)
            for (direction in listOf(result.head, result.tail)) {
                assertEquals(setOf("MRR", "HIT@1", "HIT@3", "HIT@10", "HIT@100"), direction.keys)
                assertTrue(direction.values.all { it in 0f..1f })
            }
        }
    }
}
