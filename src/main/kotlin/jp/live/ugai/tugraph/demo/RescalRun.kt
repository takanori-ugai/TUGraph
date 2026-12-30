package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.Rescal
import jp.live.ugai.tugraph.RescalRegularizer
import jp.live.ugai.tugraph.RescalTarget
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.train.DenseAdagrad
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

/** Settings for link prediction using the standard RESCAL score. */
data class RescalRunOptions(
    val rank: Long = 100,
    val batchSize: Int = 1000,
    val learningRate: Float = 0.1f,
    val initSize: Float = 0.001f,
    val targets: Set<RescalTarget> = setOf(RescalTarget.HEAD, RescalTarget.TAIL),
    val regularization: Float = 0f,
    val regularizer: RescalRegularizer = RescalRegularizer.N3,
) {
    init {
        require(rank > 0 && batchSize > 0 && targets.isNotEmpty())
        require(learningRate.isFinite() && learningRate > 0f)
        require(initSize.isFinite() && initSize > 0f)
        require(regularization.isFinite() && regularization >= 0f)
    }
}

internal fun runRescal(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    val fast = if (options.model.equals("fast-rescal", ignoreCase = true)) options.fastRescal ?: FastRescalRunOptions() else null
    val settings = options.rescal ?: RescalRunOptions()
    val rank = fast?.dimension?.toLong() ?: settings.rank
    val targets = settings.targets.toSet()
    val entities = Math.toIntExact(data.numEntities)
    val rankSquared = Math.multiplyExact(rank, rank)
    val batchSize =
        minOf(
            settings.batchSize.toLong(),
            (1_000_000L / maxOf(data.numEntities, data.numRelations)).coerceAtLeast(1),
            (4_000_000L / rankSquared).coerceAtLeast(1),
        ).toInt()
    val shape = Shape(batchSize.toLong(), TRIPLE)
    val random = options.seed?.let(::Random) ?: Random.Default
    val block =
        Rescal(
            data.numEntities,
            data.numRelations,
            rank,
            settings.initSize,
            if (fast == null) targets else emptySet(),
            settings.regularization,
            settings.regularizer,
        )
    Model.newInstance(options.model.lowercase(), manager.device).use { model ->
        model.block = block
        val loaded = loadModelInput(manager, options, data, block)
        if (fast != null) {
            if (loaded) {
                requireFastRescalRank(block, data, fast)
            } else {
                trainFastRescal(manager, data, options, block, fast)
            }
        } else if (!loaded) {
            block.initialize(manager, DataType.FLOAT32, shape)
            val weights = block.parameters.values().map { it.array }
            val optimizer =
                DenseAdagrad
                    .builder()
                    .optLearningRateTracker(Tracker.fixed(settings.learningRate))
                    .optEpsilon(1e-10f)
                    .build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, shape).use { trainer ->
                repeat(options.epochs) { epoch ->
                    var lossSum = 0.0
                    for (rows in data.train.inputList
                        .shuffled(random)
                        .chunked(batchSize)) {
                        manager.newSubManager().use { scope ->
                            val triples = scope.create(rows.flatMap { it.asIterable() }.toLongArray(), Shape(rows.size.toLong(), TRIPLE))
                            trainer.newGradientCollector().use { collector ->
                                trainer.forward(NDList(triples)).use { scores ->
                                    var loss = scope.create(0f)
                                    for ((index, target) in targets.withIndex()) {
                                        val labels = triples.get(":, ${target.column}").reshape(-1, 1)
                                        val term =
                                            scores[index]
                                                .logSoftmax(1)
                                                .gather(labels, 1)
                                                .mean()
                                                .neg()
                                        loss = loss.add(term)
                                    }
                                    if (settings.regularization > 0f) loss = loss.add(scores.last())
                                    val scalar = loss.getFloat()
                                    check(scalar.isFinite()) { "Non-finite RESCAL loss in epoch ${epoch + 1}." }
                                    collector.backward(loss)
                                    lossSum += scalar * rows.size
                                }
                            }
                            trainer.step()
                            // The local DJL parameter server updates the weights without clearing PyTorch gradients.
                            weights.forEach { weight -> weight.gradient.use { it.muli(0f) } }
                        }
                    }
                    println("RESCAL epoch ${epoch + 1}: loss=${lossSum / data.train.numTriples}")
                }
            }
        }
        saveModelOutput(options, data, block)
        afterTraining(block, data.train)
        val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        return splits.map { (split, triples) ->
            val rows = triples.keys()

            fun evaluate(target: RescalTarget): Map<String, Float> {
                val predictHead = target == RescalTarget.HEAD
                val ranks =
                    rows.chunked(batchSize).flatMap { batch ->
                        manager.newSubManager().use { scope ->
                            val ids = batch.flatMap { listOf(it.head, it.rel, it.tail) }.toLongArray()
                            val input = scope.create(ids, Shape(batch.size.toLong(), TRIPLE))
                            val scores = block.candidates(ParameterStore(scope, false), input, target).toFloatArray()
                            batch.mapIndexed { index, triple ->
                                val correct = (if (predictHead) triple.head else triple.tail).toInt()
                                rescalRank(scores, index * entities, entities, correct, known?.known(triple, predictHead).orEmpty())
                            }
                        }
                    }
                return mapOf("MRR" to ranks.map { 1.0 / it }.average().toFloat()) +
                    listOf(1, 3, 10, 100).associate { k -> "HIT@$k" to ranks.count { it <= k }.toFloat() / ranks.size }
            }

            LinkPredictionResult(split, options.filtered, evaluate(RescalTarget.HEAD), evaluate(RescalTarget.TAIL))
        }
    }
}

internal fun rescalRank(
    scores: FloatArray,
    start: Int,
    count: Int,
    target: Int,
    known: Set<Long>,
): Int {
    // The authors' rank uses the upper end of a tie; keep the target in the candidate set.
    val reference = scores[start + target]
    check(reference.isFinite()) { "Non-finite RESCAL target score." }
    var rank = 1
    for (candidate in 0 until count) {
        val score = scores[start + candidate]
        check(score.isFinite()) { "Non-finite RESCAL candidate score." }
        if (candidate != target && score >= reference && candidate.toLong() !in known) rank++
    }
    return rank
}
