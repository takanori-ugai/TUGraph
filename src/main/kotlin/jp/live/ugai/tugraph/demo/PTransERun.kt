package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.PTransE
import jp.live.ugai.tugraph.PTransEComposition
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.train.TripleKey
import java.util.PriorityQueue
import kotlin.math.abs
import kotlin.random.Random

data class PTransERunOptions(
    val composition: PTransEComposition = PTransEComposition.ADD,
    val dimension: Long = 100,
    val batchSize: Int = 512,
    val learningRate: Float = 0.001f,
    val rerank: Int = 500,
) {
    init {
        require(dimension > 0 && batchSize > 0 && rerank > 0)
        require(learningRate.isFinite() && learningRate > 0f)
    }
}

private data class PathUpdate(
    val positive: Long,
    val negative: Long,
    val evidence: PathEvidence,
    val weight: Float,
)

internal fun runPTransE(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    val settings = options.ptranse ?: PTransERunOptions()
    val train = data.train.keys()
    val paths = PTransEPaths(train, data.numRelations)
    val block = PTransE(data.numEntities, data.numRelations, settings.dimension, settings.composition)

    Model.newInstance("ptranse", manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            val rows = train + train.map(paths::inverse)
            val links = TripleLinks(rows)
            val relationIds = rows.map { it.rel }.distinct().sorted()
            val relationIndex = relationIds.withIndex().associate { it.value to it.index.toLong() }
            val knownRelationIndices =
                rows
                    .groupBy { EntityPair(it.head, it.tail) }
                    .mapValues { (_, facts) -> facts.map { relationIndex.getValue(it.rel) }.toSet() }
            val random = options.seed?.let(::Random) ?: Random.Default
            val optimizer = Optimizer.sgd().setLearningRateTracker(Tracker.fixed(settings.learningRate)).build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, Shape(settings.batchSize.toLong(), TRIPLE)).use { trainer ->
                block.initializeWeights()
                repeat(options.epochs) { epoch ->
                    var total = 0.0
                    for (batch in rows.shuffled(random).chunked(settings.batchSize)) {
                        manager.newSubManager().use { scope ->
                            val positives = ArrayList<TripleKey>(batch.size)
                            val negatives = ArrayList<TripleKey>(batch.size)
                            val updates = ArrayList<PathUpdate>()
                            for (row in batch) {
                                val pair = EntityPair(row.head, row.tail)
                                val negativeRelation =
                                    samplePTransEId(relationIds.size.toLong(), knownRelationIndices.getValue(pair), random)
                                        ?.let { relationIds[it.toInt()] }
                                val preferRelation = random.nextBoolean()
                                val negative =
                                    if (preferRelation && negativeRelation != null) {
                                        row.copy(rel = negativeRelation)
                                    } else {
                                        val head = random.nextBoolean()
                                        val entity = samplePTransEId(data.numEntities, links.known(row, head), random)
                                        val other =
                                            if (entity ==
                                                null
                                            ) {
                                                samplePTransEId(data.numEntities, links.known(row, !head), random)
                                            } else {
                                                null
                                            }
                                        when {
                                            entity != null -> if (head) row.copy(head = entity) else row.copy(tail = entity)
                                            other != null -> if (head) row.copy(tail = other) else row.copy(head = other)
                                            negativeRelation != null -> row.copy(rel = negativeRelation)
                                            else -> null
                                        }
                                    }
                                if (negative != null) {
                                    positives.add(row)
                                    negatives.add(negative)
                                }
                                val pathNegative =
                                    if (negativeRelation ==
                                        null
                                    ) {
                                        null
                                    } else {
                                        samplePTransEId(relationIds.size.toLong(), knownRelationIndices.getValue(pair), random)
                                            ?.let { relationIds[it.toInt()] }
                                    }
                                if (pathNegative != null) {
                                    for (evidence in paths.trainingPaths.getValue(pair)) {
                                        val confidence = paths.confidence(evidence.path, row.rel)
                                        updates
                                            .add(
                                                PathUpdate(
                                                    row.rel,
                                                    pathNegative,
                                                    evidence,
                                                    (evidence.reliability * (0.01 + 0.99 * confidence)).toFloat(),
                                                ),
                                            )
                                    }
                                }
                            }
                            if (positives.isNotEmpty()) {
                                val hasLoss =
                                    trainer.newGradientCollector().use { collector ->
                                        val pos = tripleTensor(scope, positives)
                                        val neg = tripleTensor(scope, negatives)
                                        trainer.forward(NDList(pos, neg)).use { scored ->
                                            var loss =
                                                scored[0]
                                                    .sub(scored[1])
                                                    .add(1f)
                                                    .maximum(0f)
                                                    .sum()
                                            val store = ParameterStore(scope, true)
                                            for ((twoSteps, group) in updates.groupBy { it.evidence.path.second >= 0 }) {
                                                val width = if (twoSteps) 4 else 3
                                                val ids = LongArray(group.size * width)
                                                group.forEachIndexed { i, update ->
                                                    ids[i * width] = update.positive
                                                    ids[i * width + 1] = update.negative
                                                    ids[i * width + 2] = update.evidence.path.first
                                                    if (twoSteps) ids[i * width + 3] = update.evidence.path.second
                                                }
                                                val input = scope.create(ids, Shape(group.size.toLong(), width.toLong()))
                                                val weights = scope.create(FloatArray(group.size) { group[it].weight })
                                                loss = loss.add(block.pathLoss(store, input, weights, 2f, twoSteps))
                                            }
                                            val scalar = loss.getFloat()
                                            check(scalar.isFinite()) { "Non-finite PTransE loss." }
                                            total += scalar
                                            if (scalar > 0f) collector.backward(loss)
                                            scalar > 0f
                                        }
                                    }
                                if (hasLoss) {
                                    trainer.step()
                                    block.clearGradients()
                                    block.project()
                                }
                            }
                        }
                    }
                    println("PTransE epoch ${epoch + 1}: loss=${total / rows.size}")
                }
            }
        }
        saveModelOutput(options, data, block)

        val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
        afterTraining(block, data.train)
        val evaluator = PTransERanking(manager, block, paths, Math.toIntExact(data.numEntities), data.numRelations, settings)
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        return splits.map { (split, triples) -> evaluator.evaluate(split, triples.keys(), known) }
    }
}

private fun samplePTransEId(
    count: Long,
    blocked: Set<Long>,
    random: Random,
): Long? {
    if (blocked.size.toLong() == count) return null
    repeat(32) {
        val candidate = random.nextLong(count)
        if (candidate !in blocked) return candidate
    }
    val available = (0L until count).filterNot { it in blocked }
    return available.random(random)
}

private fun tripleTensor(
    scope: NDManager,
    triples: List<TripleKey>,
): NDArray {
    val ids = LongArray(triples.size * TRIPLE.toInt())
    triples.forEachIndexed { index, row ->
        ids[index * 3] = row.head
        ids[index * 3 + 1] = row.rel
        ids[index * 3 + 2] = row.tail
    }
    return scope.create(ids, Shape(triples.size.toLong(), TRIPLE))
}

internal fun pTransEShortlist(
    distances: FloatArray,
    offset: Int,
    entities: Int,
    limit: Int,
    target: Int,
    known: Set<Long>,
): Collection<Int> {
    val order = compareBy<Int> { distances[offset + it] }.thenBy { it }
    val top = PriorityQueue(limit, order.reversed())
    for (id in 0 until entities) {
        if (id != target && id.toLong() in known) continue
        check(distances[offset + id].isFinite()) { "Non-finite PTransE candidate score." }
        if (top.size < limit) {
            top.add(id)
        } else if (order.compare(id, top.element()) < 0) {
            top.remove()
            top.add(id)
        }
    }
    return top
}

private class PTransERanking(
    private val manager: NDManager,
    private val block: PTransE,
    private val paths: PTransEPaths,
    private val entities: Int,
    private val relationCount: Long,
    private val settings: PTransERunOptions,
) {
    private val width = Math.toIntExact(settings.dimension)
    private val relations = block.relationVectors()

    // Bound the size of the broadcast distance tensors independently of training.
    private val batchSize = (2_000_000L / entities / width).coerceIn(1, 32).toInt()
    private val composed =
        object : LinkedHashMap<RelationPath, FloatArray>(16, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<RelationPath, FloatArray>?): Boolean = size > 4096
        }

    fun evaluate(
        split: EvaluationSplit,
        rows: List<TripleKey>,
        known: TripleLinks?,
    ): LinkPredictionResult {
        fun metrics(head: Boolean): Map<String, Float> {
            val ranks =
                rows.chunked(batchSize).flatMap { batch ->
                    manager.newSubManager().use { scope ->
                        val fixed = scope.create(batch.map { if (head) it.tail else it.head }.toLongArray())
                        val forward = scope.create(batch.map { it.rel }.toLongArray())
                        val reverse = scope.create(batch.map { it.rel + relationCount }.toLongArray())
                        val distances = block.candidateDistances(head, fixed, forward, reverse).toFloatArray()
                        batch.mapIndexed { index, row -> rerank(row, head, distances, index * entities, known?.known(row, head).orEmpty()) }
                    }
                }
            return rankMetrics(ranks)
        }

        return LinkPredictionResult(split, known != null, metrics(true), metrics(false))
    }

    private fun rerank(
        query: TripleKey,
        head: Boolean,
        distances: FloatArray,
        offset: Int,
        known: Set<Long>,
    ): Int {
        val target = Math.toIntExact(if (head) query.head else query.tail)
        val limit = minOf(settings.rerank, entities)
        val top = pTransEShortlist(distances, offset, entities, limit, target, known)
        val adjusted = HashMap<Int, Double>(limit)
        for (id in top) {
            val candidate = if (head) query.copy(head = id.toLong()) else query.copy(tail = id.toLong())
            adjusted[id] = distances[offset + id] - pathBonus(candidate) - pathBonus(paths.inverse(candidate))
        }
        val reference = adjusted[target] ?: distances[offset + target].toDouble()
        return 1 +
            (0 until entities).count { candidate ->
                val score = adjusted[candidate] ?: distances[offset + candidate].toDouble()
                candidate != target && candidate.toLong() !in known && (score < reference || (score == reference && candidate < target))
            }
    }

    private fun pathBonus(row: TripleKey): Double =
        paths.paths(row.head, row.tail).sumOf { item ->
            val confidence = paths.confidence(item.path, row.rel)
            if (confidence == 0.0) {
                0.0
            } else {
                val relation = Math.toIntExact(row.rel) * width
                val path = item.path
                val distance =
                    if (path.second < 0) {
                        val step = Math.toIntExact(path.first) * width
                        (0 until width).sumOf { abs(relations[relation + it] - relations[step + it]).toDouble() }
                    } else {
                        val vector =
                            composed.getOrPut(path) {
                                manager.newSubManager().use { scope ->
                                    val ids = scope.create(longArrayOf(path.first, path.second), Shape(1, 2))
                                    block.composePaths(ParameterStore(scope, false), ids).toFloatArray()
                                }
                            }
                        (0 until width).sumOf { abs(relations[relation + it] - vector[it]).toDouble() }
                    }
                (10.0 - distance) * item.reliability * confidence
            }
        }
}
