package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.HittER
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

/** Architecture and neighborhood settings for HittER link prediction. */
data class HittERRunOptions(
    val dimension: Int = 320,
    val heads: Int = 8,
    val entityLayers: Int = 3,
    val contextLayers: Int = 6,
    val neighbors: Int = 12,
    val batchSize: Int = 32,
    val recoverMaskedEntities: Boolean = true,
) {
    init {
        require(dimension > 0 && heads > 0 && dimension % heads == 0)
        require(entityLayers > 0 && contextLayers > 0)
        require(neighbors >= 0 && batchSize > 0)
    }
}

internal class HittERNeighborhoods(
    train: List<TripleKey>,
    entities: Int,
    private val relationCount: Long,
    seed: Int,
) {
    private val adjacent = Array(entities) { mutableListOf<TripleKey>() }

    init {
        for (edge in train.distinct()) {
            adjacent[edge.head.toInt()].add(edge)
            val inverse = inverse(edge)
            adjacent[inverse.head.toInt()].add(inverse)
        }
        val random = Random(seed)
        adjacent.forEach { it.shuffle(random) }
    }

    fun inverse(edge: TripleKey): TripleKey = TripleKey(edge.tail, edge.rel + relationCount, edge.head)

    fun sample(
        source: Long,
        excluded: Long?,
        limit: Int,
        random: Random?,
    ): List<TripleKey> {
        val edges = adjacent[source.toInt()]
        if (random == null) {
            return edges
                .asSequence()
                .filter { it.tail != excluded }
                .take(limit)
                .toList()
        }
        // Partial Fisher–Yates sampling with sparse swaps, leaving the adjacency immutable.
        val swaps = HashMap<Int, Int>()
        val selected = ArrayList<TripleKey>(minOf(limit, edges.size))
        var index = 0
        while (index < edges.size && selected.size < limit) {
            val swap = random.nextInt(index, edges.size)
            val edge = edges[swaps[swap] ?: swap]
            swaps[swap] = swaps.remove(index) ?: index
            index++
            if (edge.tail != excluded) selected.add(edge)
        }
        return selected
    }
}

internal fun runHittER(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
): List<LinkPredictionResult> {
    val settings = options.hitter ?: HittERRunOptions()
    val entityCount = Math.toIntExact(data.numEntities)
    val seed = options.seed ?: 42
    manager.engine.setRandomSeed(seed)
    val random = Random(seed)
    val train = data.train.keys()
    val graph = HittERNeighborhoods(train, entityCount, data.numRelations, seed)
    val directed = train + train.map(graph::inverse)
    val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
    val block =
        HittER(data.numEntities, data.numRelations, settings.dimension, settings.heads, settings.entityLayers, settings.contextLayers)
    val batchSize = minOf(settings.batchSize, (1_000_000 / entityCount).coerceAtLeast(1))
    val shape = Shape(batchSize.toLong(), settings.neighbors.toLong() + 1)

    fun inputs(
        scope: NDManager,
        rows: List<TripleKey>,
        masked: BooleanArray,
        training: Boolean,
        excludeTarget: Boolean,
    ): NDList {
        val pairs = settings.neighbors + 1
        val entityIds = LongArray(rows.size * pairs)
        val relationIds = LongArray(entityIds.size)
        val present = FloatArray(entityIds.size)
        for ((index, row) in rows.withIndex()) {
            val offset = index * pairs
            entityIds[offset] =
                if (!masked[index]) {
                    row.head
                } else if (!settings.recoverMaskedEntities) {
                    data.numEntities
                } else {
                    val draw = random.nextDouble()
                    when {
                        draw < 0.60 -> data.numEntities
                        draw < 0.72 -> random.nextLong(data.numEntities)
                        else -> row.head
                    }
                }
            relationIds[offset] = row.rel
            present[offset] = 1f
            val neighbors =
                graph.sample(row.head, row.tail.takeIf { excludeTarget }, settings.neighbors, random.takeIf { training })
            for ((neighborIndex, edge) in neighbors.withIndex()) {
                if (training && random.nextDouble() < 0.30) continue
                val column = offset + neighborIndex + 1
                entityIds[column] = edge.tail
                relationIds[column] = edge.rel
                present[column] = 1f
            }
        }
        val batchShape = Shape(rows.size.toLong(), pairs.toLong())
        return NDList(scope.create(entityIds, batchShape), scope.create(relationIds, batchShape), scope.create(present, batchShape))
    }

    Model.newInstance("hitter", manager.device).use { model ->
        model.block = block
        block.initialize(manager, DataType.FLOAT32, shape)
        val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.001f)).build()
        val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
        newTrainer(model, config, shape).use { trainer ->
            repeat(options.epochs) { epoch ->
                var lossSum = 0.0
                for (batch in directed.shuffled(random).chunked(batchSize)) {
                    manager.newSubManager().use { scope ->
                        val masked = BooleanArray(batch.size) { random.nextDouble() < 0.5 }
                        val input = inputs(scope, batch, masked, training = true, excludeTarget = true)
                        val targets = scope.create(batch.map { it.tail }.toLongArray()).reshape(-1, 1)
                        val sources = scope.create(batch.map { it.head }.toLongArray()).reshape(-1, 1)
                        trainer.newGradientCollector().use { collector ->
                            trainer.forward(input).use { logits ->
                                val linkLoss = hitterCrossEntropy(logits[0], targets).mean()
                                val recovered =
                                    if (settings.recoverMaskedEntities) {
                                        val mask = scope.create(FloatArray(masked.size) { if (masked[it]) 1f else 0f })
                                        hitterCrossEntropy(logits[1], sources).mul(mask).sum().div(masked.count { it }.coerceAtLeast(1))
                                    } else {
                                        scope.create(0f)
                                    }
                                val total = linkLoss.add(recovered)
                                collector.backward(total)
                                lossSum += total.getFloat() * batch.size
                            }
                        }
                        trainer.step()
                    }
                }
                println("HittER epoch ${epoch + 1}: loss=${lossSum / directed.size}")
            }
        }
        return data.evaluationSplits().map { (split, triplets) ->
            val queries = triplets.keys()

            fun metrics(head: Boolean): Map<String, Float> {
                val ranks = IntArray(queries.size)
                var index = 0
                for (batch in queries.chunked(batchSize)) {
                    manager.newSubManager().use { scope ->
                        val rows = if (head) batch.map(graph::inverse) else batch
                        val input =
                            inputs(scope, rows, BooleanArray(rows.size), training = false, excludeTarget = split == EvaluationSplit.TRAIN)
                        block.forward(ParameterStore(scope, false), input, false).use { predicted ->
                            val scores = predicted.singletonOrThrow().toFloatArray()
                            for ((offset, query) in batch.withIndex()) {
                                val start = offset * entityCount
                                val target = rows[offset].tail.toInt()
                                val reference = scores[start + target]
                                val blocked = known?.known(query, head).orEmpty()
                                var rank = 1
                                for (id in 0 until entityCount) {
                                    val score = scores[start + id]
                                    check(score.isFinite()) { "Non-finite HittER score for $query." }
                                    if (id != target && score > reference && id.toLong() !in blocked) rank++
                                }
                                ranks[index++] = rank
                            }
                        }
                    }
                }
                return mapOf("MRR" to ranks.map { 1.0 / it }.average().toFloat()) +
                    listOf(1, 3, 10, 100).associate { k -> "HIT@$k" to ranks.count { it <= k }.toFloat() / ranks.size }
            }

            LinkPredictionResult(split, options.filtered, metrics(true), metrics(false))
        }
    }
}

private fun hitterCrossEntropy(
    logits: NDArray,
    labels: NDArray,
): NDArray {
    val logScores = logits.logSoftmax(1)
    val selected = logScores.gather(labels, 1).reshape(-1)
    return selected.mul(-0.9f).sub(logScores.mean(intArrayOf(1)).mul(0.1f))
}
