package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.CompGCN
import jp.live.ugai.tugraph.CompGCNAdjacency
import jp.live.ugai.tugraph.CompGCNComposition
import jp.live.ugai.tugraph.CompGCNDecoder
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

data class CompGCNRunOptions(
    val dimension: Long = 200,
    val layers: Int = 1,
    val bases: Int = 0,
    val composition: CompGCNComposition = CompGCNComposition.CORRELATION,
    val decoder: CompGCNDecoder = CompGCNDecoder.CONVE,
    val gridHeight: Long = 10,
    val batchSize: Int = 128,
    val learningRate: Float = 0.001f,
) {
    init {
        require(dimension > 0 && layers > 0 && bases >= 0 && batchSize > 0)
        require(learningRate.isFinite() && learningRate > 0f)
        require(decoder != CompGCNDecoder.CONVE || (gridHeight >= 2 && dimension % gridHeight == 0L && dimension / gridHeight >= 3))
    }
}

internal fun runCompGCN(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
): List<LinkPredictionResult> {
    val settings = options.compgcn ?: CompGCNRunOptions()
    val entityCount = Math.toIntExact(data.numEntities)
    val seed = options.seed ?: 42
    manager.engine.setRandomSeed(seed)
    val random = Random(seed)

    fun reverse(row: TripleKey) = TripleKey(row.tail, row.rel + data.numRelations, row.head)

    val train = data.train.keys().distinct()
    val inverse = train.map(::reverse)
    val graph = CompGCNAdjacency(manager, entityCount, train)
    val reverseGraph = CompGCNAdjacency(manager, entityCount, inverse)
    val targets = groupConvEQueries((train + inverse).map { longArrayOf(it.head, it.rel, it.tail) }).entries.toList()
    val candidateBudget = if (settings.decoder == CompGCNDecoder.TRANSE) (4_000_000L / settings.dimension).coerceAtLeast(1) else 1_000_000L
    val batchSize = minOf(settings.batchSize.toLong(), (candidateBudget / entityCount).coerceAtLeast(1)).toInt()
    val shape = Shape(batchSize.toLong(), 2)
    val block =
        CompGCN(
            data.numEntities,
            data.numRelations,
            settings.dimension,
            settings.layers,
            settings.bases,
            graph,
            reverseGraph,
            settings.composition,
            settings.decoder,
            settings.gridHeight,
        )
    Model.newInstance("compgcn", manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            block.initialize(manager, DataType.FLOAT32, shape)
            val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(settings.learningRate)).build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, shape).use { trainer ->
                repeat(options.epochs) { epoch ->
                    var lossSum = 0.0
                    for (batch in targets.shuffled(random).chunked(batchSize)) {
                        manager.newSubManager().use { scope ->
                            val queries = LongArray(batch.size * 2)
                            val labels = FloatArray(batch.size * entityCount) { 0.1f / entityCount }
                            for ((index, entry) in batch.withIndex()) {
                                val (key, tails) = entry
                                queries[index * 2] = key.first
                                queries[index * 2 + 1] = key.second
                                for (tail in tails) labels[index * entityCount + tail] += 0.9f
                            }
                            val query = scope.create(queries, Shape(batch.size.toLong(), 2))
                            val target = scope.create(labels, Shape(batch.size.toLong(), data.numEntities))
                            trainer.newGradientCollector().use { collector ->
                                trainer.forward(NDList(query)).use { scores ->
                                    convEBinaryCrossEntropy(scores.head(), target).use { loss ->
                                        collector.backward(loss)
                                        lossSum += loss.getFloat() * batch.size
                                    }
                                }
                            }
                            trainer.step()
                        }
                    }
                    println("CompGCN epoch ${epoch + 1}: loss=${lossSum / targets.size}")
                }
            }
        }
        saveModelOutput(options, data, block)
        val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        return manager.newSubManager().use { encodingScope ->
            val encoding = block.encode(encodingScope, ParameterStore(encodingScope, false), false)
            splits.map { (split, rows) ->
                val triples = rows.keys()

                fun metrics(head: Boolean): Map<String, Float> {
                    val ranks = IntArray(triples.size)
                    for ((batchIndex, batch) in triples.chunked(batchSize).withIndex()) {
                        manager.newSubManager().use { scope ->
                            val directed = if (head) batch.map(::reverse) else batch
                            val ids = directed.flatMap { listOf(it.head, it.rel) }.toLongArray()
                            val query = scope.create(ids, Shape(batch.size.toLong(), 2))
                            val scores = block.score(query, encoding, ParameterStore(scope, false), false).toFloatArray()
                            for ((row, triple) in batch.withIndex()) {
                                val start = row * entityCount
                                val target = directed[row].tail.toInt()
                                val targetScore = scores[start + target]
                                val excluded = known?.known(triple, head).orEmpty()
                                var rank = 1
                                for (candidate in 0 until entityCount) {
                                    val score = scores[start + candidate]
                                    check(score.isFinite()) { "Non-finite CompGCN score for $triple." }
                                    if (candidate != target && score > targetScore && candidate.toLong() !in excluded) rank++
                                }
                                ranks[batchIndex * batchSize + row] = rank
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
}
