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
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.CpN3
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.train.DenseAdagrad
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

/** Settings for reciprocal CP with N3 regularization. */
data class CpN3RunOptions(
    val rank: Long = 200,
    val batchSize: Int = 100,
    val learningRate: Float = 0.1f,
    val regularization: Float = 0.05f,
    val initSize: Float = 0.001f,
) {
    init {
        require(rank > 0 && batchSize > 0) { "CP-N3 rank and batch size must be positive." }
        require(learningRate.isFinite() && learningRate > 0f) { "CP-N3 learning rate must be finite and positive." }
        require(regularization.isFinite() && regularization > 0f) { "CP-N3 regularization must be finite and positive." }
        require(initSize.isFinite() && initSize > 0f) { "CP-N3 initialization scale must be finite and positive." }
    }
}

internal fun runCpN3(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    val settings = options.cpN3 ?: CpN3RunOptions()
    val entities = Math.toIntExact(data.numEntities)
    // Bound the logits allocation without sampling any candidates.
    val batchSize = minOf(settings.batchSize, (2_000_000 / entities).coerceAtLeast(1))
    println("CP-N3 batch size: requested=${settings.batchSize}, effective=$batchSize")
    val block = CpN3(data.numEntities, data.numRelations, settings.rank, settings.initSize, settings.regularization)

    Model.newInstance("cp-n3", manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            val random = options.seed?.let(::Random) ?: Random.Default
            val train = data.train.keys()
            val order = IntArray(Math.multiplyExact(train.size, 2)) { it }
            val optimizer =
                DenseAdagrad
                    .builder()
                    .optLearningRateTracker(Tracker.fixed(settings.learningRate))
                    .optEpsilon(1e-10f)
                    .build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, Shape(batchSize.toLong(), TRIPLE)).use { trainer ->
                val weights = block.parameters.values().map { it.array }
                repeat(options.epochs) { epoch ->
                    order.shuffle(random)
                    var lossSum = 0.0
                    for (start in order.indices step batchSize) {
                        val count = minOf(batchSize, order.size - start)
                        manager.newSubManager().use { scope ->
                            val triples =
                                cpBatch(scope, count) { row, ids, offset ->
                                    val index = order[start + row]
                                    val reciprocal = index >= train.size
                                    cpWriteTriple(train[index % train.size], reciprocal, data.numRelations, ids, offset)
                                }
                            trainer.newGradientCollector().use { collector ->
                                trainer.forward(NDList(triples)).use { output ->
                                    val labels = triples.get(":, 2").reshape(-1, 1)
                                    val fit =
                                        output[0]
                                            .logSoftmax(1)
                                            .gather(labels, 1)
                                            .mean()
                                            .neg()
                                    val loss = fit.add(output[1])
                                    val scalar = loss.getFloat()
                                    check(scalar.isFinite()) { "Non-finite CP-N3 loss in epoch ${epoch + 1}." }
                                    collector.backward(loss)
                                    lossSum += scalar * count
                                }
                            }
                            trainer.step()
                            weights.forEach { weight -> weight.gradient.use { it.muli(0f) } }
                        }
                    }
                    println("CP-N3 epoch ${epoch + 1}: loss=${lossSum / order.size}")
                }
            }
        }
        saveModelOutput(options, data, block)
        afterTraining(block, data.train)
        val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        return splits.map { (split, triples) ->
            rankCpN3(manager, block, split, triples.keys(), known, entities, data.numRelations, batchSize)
        }
    }
}

internal fun rankCpN3(
    manager: NDManager,
    block: CpN3,
    split: EvaluationSplit,
    triples: List<TripleKey>,
    known: TripleLinks?,
    entities: Int,
    relations: Long,
    batchSize: Int,
): LinkPredictionResult =
    rankAllCandidates(split, triples, known, entities, batchSize, countTies = true) { head, batch ->
        manager.newSubManager().use { scope ->
            val input =
                cpBatch(scope, batch.size) { row, ids, offset ->
                    cpWriteTriple(batch[row], head, relations, ids, offset)
                }
            block.candidates(ParameterStore(scope, false), input).toFloatArray()
        }
    }

private fun cpBatch(
    scope: NDManager,
    count: Int,
    fill: (row: Int, ids: LongArray, offset: Int) -> Unit,
): NDArray {
    val width = TRIPLE.toInt()
    val ids = LongArray(Math.multiplyExact(count, width))
    repeat(count) { row -> fill(row, ids, row * width) }
    return scope.create(ids, Shape(count.toLong(), TRIPLE))
}

private fun cpWriteTriple(
    triple: TripleKey,
    reciprocal: Boolean,
    relations: Long,
    ids: LongArray,
    offset: Int,
) {
    ids[offset] = if (reciprocal) triple.tail else triple.head
    ids[offset + 1] = if (reciprocal) triple.rel + relations else triple.rel
    ids[offset + 2] = if (reciprocal) triple.head else triple.tail
}
