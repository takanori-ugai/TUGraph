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
    val contextDropout: Float = 0.3f,
    val sourceDropout: Float = 0.5f,
    val maskProbability: Float = 1f,
    // Conditional on a selected source not being masked, matching the reference profile.
    val replacementProbability: Float = 0f,
    val labelSmoothing: Float = 0f,
    val defaultEpochs: Int = 300,
) {
    init {
        require(dimension > 0 && heads > 0 && dimension % heads == 0)
        require(entityLayers > 0 && contextLayers > 0)
        require(neighbors >= 0 && batchSize > 0 && defaultEpochs > 0)
        require(learningRate.isFinite() && learningRate > 0f)
        require(listOf(contextDropout, sourceDropout, maskProbability, replacementProbability).all { it in 0f..1f })
        require(labelSmoothing in 0f..<1f)
    }

    companion object {
        /** Hyperparameters in the authors' WN18RR configuration. */
        fun wn18rr(): HittERRunOptions =
            HittERRunOptions(
                neighbors = 12,
                recoverMaskedEntities = true,
                learningRate = 0.008f,
                contextDropout = 0.5f,
                sourceDropout = 0.8f,
                maskProbability = 0.6f,
                replacementProbability = 0.3f,
                labelSmoothing = 0.1f,
                defaultEpochs = 500,
            )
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
    var seed = options.seed ?: 333
    var neighborLimit = settings.neighbors
    manager.engine.setRandomSeed(options.seed ?: 339)
    val random = Random(seed)
    val train = data.train.keys()
    val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
    val block =
        HittER(
            data.numEntities,
            data.numRelations,
            settings.dimension,
            settings.heads,
            settings.entityLayers,
            settings.contextLayers,
            settings.replacementProbability > 0f,
        )
    val modelInput = options.modelInput
    var canonicalOrder = true
    if (modelInput != null) {
        readEmbeddingCheckpoint(modelInput, "hitter", data) { input ->
            block.loadParameters(manager, input)
            when (input.read()) {
                -1 -> {
                    canonicalOrder = false
                    println(
                        "HittER checkpoint has no neighborhood metadata. " +
                            "Use its original training row order, seed, and neighborhood settings.",
                    )
                }

                1 -> {
                    seed = input.readInt()
                    neighborLimit = input.readInt()
                    require(neighborLimit >= 0) { "Invalid HittER checkpoint neighborhood limit." }
                }

                else -> {
                    error("Unsupported HittER checkpoint neighborhood metadata.")
                }
            }
        }
        println("Loaded model from $modelInput")
    }
    val graphRows = if (canonicalOrder) train.sortedWith(compareBy({ it.head }, { it.rel }, { it.tail })) else train
    val graph = HittERNeighborhoods(graphRows, entityCount, data.numRelations, seed)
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
                graph.sample(row.head, neighborLimit, random.takeIf { training }).filter { edge ->
                    (!excludeTarget || edge != graph.targetEdge(row)) && (!training || random.nextFloat() >= settings.contextDropout)
                }
            }
        val pairs = neighbors.maxOf { it.size } + 1
        val activePairs = rows.size + neighbors.sumOf { it.size }
        val entityIds = LongArray(activePairs)
        val relationIds = LongArray(activePairs)
        val detached = FloatArray(activePairs)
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

            val source =
                when {
                    !masked[index] -> {
                        row.head
                    }

                    random.nextFloat() < settings.maskProbability -> {
                        data.numEntities
                    }

                    random.nextFloat() < settings.replacementProbability -> {
                        detached[cursor] = 1f
                        random.nextLong(data.numEntities)
                    }

                    else -> {
                        row.head
                    }
                }
            addPair(0, source, row.rel)
            for ((offset, edge) in neighbors[index].withIndex()) addPair(offset + 1, edge.tail, edge.rel)
        }
        val batchShape = Shape(rows.size.toLong(), pairs.toLong())
        val input =
            NDList(
                scope.create(entityIds),
                scope.create(relationIds),
                scope.create(present, batchShape),
                scope.create(positions),
                scope.create(detached),
            )
        if (!training) input.add(scope.create(rows.map { it.tail }.toLongArray()))
        return input
    }

    Model.newInstance("hitter", manager.device).use { model ->
        model.block = block

        fun evaluate(
            split: EvaluationSplit,
            triplets: TriplesInfo,
        ): LinkPredictionResult {
            val queries = triplets.keys()

            fun metrics(head: Boolean): Map<String, Float> {
                val ranks = IntArray(queries.size)
                var index = 0
                for (batch in queries.chunked(minOf(1024, batchSize))) {
                    manager.newSubManager().use { scope ->
                        val rows = if (head) batch.map(graph::inverse) else batch
                        val input =
                            inputs(scope, rows, BooleanArray(rows.size), training = false, excludeTarget = split == EvaluationSplit.TRAIN)
                        block.forward(ParameterStore(scope, false), input, false).use { predicted ->
                            val scores = predicted[0].toFloatArray()
                            val trueScores = predicted[1].toFloatArray()
                            for ((offset, query) in batch.withIndex()) {
                                val start = offset * entityCount
                                val target = rows[offset].tail.toInt()
                                val blocked = known?.known(query, head).orEmpty()
                                ranks[index++] = hitterRank(scores, start, entityCount, target, trueScores[offset], blocked)
                            }
                        }
                    }
                }
                return mapOf("MRR" to ranks.map { 1.0 / it }.average().toFloat()) +
                    listOf(1, 3, 10, 100).associate { k -> "HIT@$k" to ranks.count { it <= k }.toFloat() / ranks.size }
            }

            return LinkPredictionResult(split, options.filtered, metrics(true), metrics(false))
        }
        if (modelInput == null) {
            block.initialize(manager, DataType.FLOAT32, shape)
            val totalSteps = Math.multiplyExact(options.epochs, (train.size - 1) / batchSize + 1)
            val config =
                DefaultTrainingConfig(Loss.l1Loss())
                    .optOptimizer(HittERAdamax(totalSteps, settings.learningRate))
                    .optDevices(arrayOf(manager.device))
            manager.newSubManager().use { checkpoint ->
                val parameters = block.parameters.values().map { it.array }
                val bestParameters =
                    data.valid?.let {
                        parameters.map { parameter -> parameter.duplicate().also { it.attach(checkpoint) } }
                    }
                var bestMrr = Float.NEGATIVE_INFINITY
                var sinceBest = 0
                newTrainer(model, config, shape).use { trainer ->
                    for (epoch in 1..options.epochs) {
                        var lossSum = 0.0
                        for (batch in train.shuffled(random).chunked(batchSize)) {
                            // Both prediction directions contribute to one optimizer update.
                            for (rows in listOf(batch, batch.map(graph::inverse))) {
                                manager.newSubManager().use { scope ->
                                    val masked =
                                        BooleanArray(rows.size) { settings.neighbors > 0 && random.nextFloat() < settings.sourceDropout }
                                    val input = inputs(scope, rows, masked, training = true, excludeTarget = true)
                                    val recoveryRows =
                                        if (settings.recoverMaskedEntities) masked.indices.filter { masked[it] } else emptyList()
                                    if (recoveryRows.isNotEmpty()) {
                                        input
                                            .add(
                                                scope
                                                    .create(
                                                        recoveryRows.map { it.toLong() }.toLongArray(),
                                                        Shape(recoveryRows.size.toLong(), 1),
                                                    ),
                                            )
                                    }
                                    val targets = scope.create(rows.map { it.tail }.toLongArray()).reshape(-1, 1)
                                    trainer.newGradientCollector().use { collector ->
                                        trainer.forward(input).use { logits ->
                                            val linkLoss = hitterCrossEntropy(logits[0], targets, settings.labelSmoothing).mean()
                                            val total =
                                                if (recoveryRows.isNotEmpty()) {
                                                    val sourceIds = recoveryRows.map { rows[it].head }.toLongArray()
                                                    val sources = scope.create(sourceIds).reshape(-1, 1)
                                                    val recovered = hitterCrossEntropy(logits[1], sources).mean()
                                                    linkLoss.add(recovered.mul(settings.sourceDropout / (1f + settings.sourceDropout)))
                                                } else {
                                                    linkLoss
                                                }
                                            val batchLoss = total.getFloat()
                                            check(batchLoss.isFinite()) { "Non-finite HittER training loss in epoch $epoch." }
                                            collector.backward(total)
                                            lossSum += batchLoss * rows.size
                                        }
                                    }
                                }
                            }
                            trainer.step()
                            // DJL leaves the accumulated gradients on the weights after each step.
                            parameters.forEach { parameter -> parameter.gradient.use { it.muli(0f) } }
                        }
                        println("HittER epoch $epoch: loss per direction=${lossSum / (2 * train.size)}")
                        if (epoch % 5 == 0 && data.valid != null && bestParameters != null) {
                            val validation = evaluate(EvaluationSplit.VALID, data.valid)
                            val mrr = (validation.head.getValue("MRR") + validation.tail.getValue("MRR")) / 2
                            println("HittER validation epoch $epoch: MRR=$mrr")
                            if (mrr > bestMrr) {
                                bestMrr = mrr
                                sinceBest = 0
                                parameters.zip(bestParameters).forEach { (value, best) -> value.copyTo(best) }
                            } else {
                                sinceBest++
                            }
                            if (sinceBest >= 10 || (epoch > 50 && bestMrr < 0.05f)) break
                        }
                    }
                }
                if (bestMrr.isFinite()) bestParameters?.zip(parameters)?.forEach { (best, value) -> best.copyTo(value) }
            }
        }
        options.modelOutput?.let { output ->
            writeEmbeddingCheckpoint(output, "hitter", data) { stream ->
                block.saveParameters(stream)
                if (canonicalOrder) {
                    stream.writeByte(1)
                    stream.writeInt(seed)
                    stream.writeInt(neighborLimit)
                }
            }
        }
        return data.evaluationSplits().map { (split, triplets) -> evaluate(split, triplets) }
    }
}

/** One-based, rounded mean rank, using the separately scored target as the tie reference. */
internal fun hitterRank(
    scores: FloatArray,
    start: Int,
    candidates: Int,
    target: Int,
    trueScore: Float,
    known: Set<Long>,
): Int {
    val reference = trueScore.nanToNegativeInfinity()
    var better = 0
    var ties = 1
    for (id in 0 until candidates) {
        if (id == target || id.toLong() in known) continue
        val score = scores[start + id].nanToNegativeInfinity()
        if (score > reference) better++
        if (score == reference) ties++
    }
    return 1 + better + ties / 2
}

private fun Float.nanToNegativeInfinity(): Float = if (isNaN()) Float.NEGATIVE_INFINITY else this

internal fun hitterCrossEntropy(
    logits: NDArray,
    labels: NDArray,
    smoothing: Float = 0f,
): NDArray {
    val logScores = logits.logSoftmax(1)
    val selected = logScores.gather(labels, 1).reshape(-1)
    if (smoothing == 0f || logits.shape[1] == 1L) return selected.neg()
    val confidence = 1f - smoothing
    val other = smoothing / (logits.shape[1] - 1)
    val negativeLogs = logScores.sum(intArrayOf(1)).sub(selected)
    // KL divergence to the smoothed target used by the reference training loss.
    val targetLogProbability = confidence * kotlin.math.ln(confidence) + smoothing * kotlin.math.ln(other)
    return selected.mul(-confidence).sub(negativeLogs.mul(other)).add(targetLogProbability)
}
