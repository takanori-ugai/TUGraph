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
import jp.live.ugai.tugraph.HittER
import jp.live.ugai.tugraph.train.HittERAdamax
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

/** Architecture and neighborhood settings for HittER link prediction. */
data class HittERRunOptions(
    val dimension: Int = 320,
    val heads: Int = 8,
    val entityLayers: Int = 3,
    val contextLayers: Int = 6,
    val neighbors: Int = 50,
    val batchSize: Int = 512,
    val recoverMaskedEntities: Boolean = false,
    val learningRate: Float = 0.01f,
) {
    init {
        require(dimension > 0 && heads > 0 && dimension % heads == 0)
        require(entityLayers > 0 && contextLayers > 0)
        require(neighbors >= 0 && batchSize > 0)
        require(learningRate.isFinite() && learningRate > 0f)
    }
}

internal class HittERNeighborhoods(
    train: List<TripleKey>,
    entities: Int,
    private val relationCount: Long,
    seed: Int,
) {
    private val adjacent: List<List<TripleKey>>

    init {
        val outgoing = Array(entities) { LinkedHashMap<Long, TripleKey>() }
        val incoming = Array(entities) { LinkedHashMap<Long, TripleKey>() }
        for (edge in train) {
            outgoing[edge.head.toInt()][edge.tail] = edge.copy(rel = edge.rel + relationCount)
            incoming[edge.tail.toInt()][edge.head] = TripleKey(edge.tail, edge.rel, edge.head)
        }
        val random = Random(seed)
        adjacent = outgoing.indices.map { index -> (outgoing[index].values + incoming[index].values).shuffled(random).take(300) }
    }

    fun inverse(edge: TripleKey): TripleKey = TripleKey(edge.tail, edge.rel + relationCount, edge.head)

    fun targetEdge(row: TripleKey): TripleKey =
        row.copy(rel = if (row.rel < relationCount) row.rel + relationCount else row.rel - relationCount)

    fun sample(
        source: Long,
        limit: Int,
        random: Random?,
    ): List<TripleKey> {
        val edges = adjacent[source.toInt()]
        if (random == null) return edges.take(limit)
        // Partial Fisher–Yates sampling with sparse swaps, leaving the adjacency immutable.
        val swaps = HashMap<Int, Int>()
        return List(minOf(limit, edges.size)) { index ->
            val swap = random.nextInt(index, edges.size)
            val edge = edges[swaps[swap] ?: swap]
            swaps[swap] = swaps.remove(index) ?: index
            edge
        }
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
    val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
    val block =
        HittER(data.numEntities, data.numRelations, settings.dimension, settings.heads, settings.entityLayers, settings.contextLayers)
    val batchSize = settings.batchSize
    val shape = Shape(batchSize.toLong(), settings.neighbors.toLong() + 1)

    fun inputs(
        scope: NDManager,
        rows: List<TripleKey>,
        masked: BooleanArray,
        training: Boolean,
        excludeTarget: Boolean,
    ): NDList {
        val neighbors =
            rows.map { row ->
                graph.sample(row.head, settings.neighbors, random.takeIf { training }).filter { edge ->
                    (!excludeTarget || edge != graph.targetEdge(row)) && (!training || random.nextDouble() >= 0.3)
                }
            }
        val pairs = neighbors.maxOf { it.size } + 1
        val activePairs = rows.size + neighbors.sumOf { it.size }
        val entityIds = LongArray(activePairs)
        val relationIds = LongArray(activePairs)
        val positions = LongArray(rows.size * pairs)
        val present = FloatArray(positions.size)
        var cursor = 0
        for ((index, row) in rows.withIndex()) {
            fun addPair(
                column: Int,
                entity: Long,
                relation: Long,
            ) {
                val position = index * pairs + column
                positions[position] = cursor.toLong()
                present[position] = 1f
                entityIds[cursor] = entity
                relationIds[cursor++] = relation
            }

            addPair(0, if (masked[index]) data.numEntities else row.head, row.rel)
            for ((offset, edge) in neighbors[index].withIndex()) addPair(offset + 1, edge.tail, edge.rel)
        }
        val batchShape = Shape(rows.size.toLong(), pairs.toLong())
        return NDList(scope.create(entityIds), scope.create(relationIds), scope.create(present, batchShape), scope.create(positions))
    }

    Model.newInstance("hitter", manager.device).use { model ->
        model.block = block
        block.initialize(manager, DataType.FLOAT32, shape)

        fun evaluate(
            split: EvaluationSplit,
            triplets: TriplesInfo,
        ): LinkPredictionResult {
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

            return LinkPredictionResult(split, options.filtered, metrics(true), metrics(false))
        }
        val totalSteps = Math.multiplyExact(options.epochs, (train.size - 1) / batchSize + 1)
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(HittERAdamax(totalSteps, settings.learningRate))
                .optDevices(arrayOf(manager.device))
        manager.newSubManager().use { checkpoint ->
            val parameters = block.parameters.values().map { it.array }
            val bestParameters = data.valid?.let { parameters.map { parameter -> parameter.duplicate().also { it.attach(checkpoint) } } }
            var bestMrr = Float.NEGATIVE_INFINITY
            var sinceBest = 0
            newTrainer(model, config, shape).use { trainer ->
                for (epoch in 1..options.epochs) {
                    var lossSum = 0.0
                    for (batch in train.shuffled(random).chunked(batchSize)) {
                        // Both prediction directions contribute to one optimizer update.
                        for (rows in listOf(batch, batch.map(graph::inverse))) {
                            manager.newSubManager().use { scope ->
                                val masked = BooleanArray(rows.size) { settings.neighbors > 0 && random.nextDouble() < 0.5 }
                                val input = inputs(scope, rows, masked, training = true, excludeTarget = true)
                                val targets = scope.create(rows.map { it.tail }.toLongArray()).reshape(-1, 1)
                                trainer.newGradientCollector().use { collector ->
                                    trainer.forward(input).use { logits ->
                                        val linkLoss = hitterCrossEntropy(logits[0], targets).mean()
                                        val count = masked.count { it }
                                        val total =
                                            if (settings.recoverMaskedEntities && count > 0) {
                                                val sources = scope.create(rows.map { it.head }.toLongArray()).reshape(-1, 1)
                                                val mask = scope.create(FloatArray(masked.size) { if (masked[it]) 1f else 0f })
                                                val recovered = hitterCrossEntropy(logits[1], sources).mul(mask).sum().div(count)
                                                linkLoss.add(recovered.div(3f))
                                            } else {
                                                linkLoss
                                            }
                                        collector.backward(total)
                                        lossSum += total.getFloat() * rows.size
                                    }
                                }
                            }
                        }
                        trainer.step()
                    }
                    println("HittER epoch $epoch: link loss per direction=${lossSum / (2 * train.size)}")
                    if (data.valid != null && bestParameters != null) {
                        val validation = evaluate(EvaluationSplit.VALID, data.valid)
                        val mrr = (validation.head.getValue("MRR") + validation.tail.getValue("MRR")) / 2
                        println("HittER validation epoch $epoch: MRR=$mrr")
                        if (mrr > bestMrr) {
                            bestMrr = mrr
                            sinceBest = 0
                            parameters.zip(bestParameters).forEach { (value, best) -> value.copyTo(best) }
                        } else if (++sinceBest >= 10) {
                            break
                        }
                    }
                }
            }
            bestParameters?.zip(parameters)?.forEach { (best, value) -> best.copyTo(value) }
        }
        return data.evaluationSplits().map { (split, triplets) -> evaluate(split, triplets) }
    }
}

private fun hitterCrossEntropy(
    logits: NDArray,
    labels: NDArray,
): NDArray {
    val logScores = logits.logSoftmax(1)
    return logScores.gather(labels, 1).reshape(-1).neg()
}
