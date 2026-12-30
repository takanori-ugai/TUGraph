package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.PairRE
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.TripleKey
import jp.live.ugai.tugraph.train.distanceNegativeSamplingLoss
import kotlin.math.sqrt
import kotlin.random.Random

internal fun runRelationProjection(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    block: Block,
    settings: RelationProjectionRunOptions,
    reportTraining: Boolean,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    val modelName = options.model.lowercase()
    val train = data.train.keys()
    val headCounts = train.groupingBy { it.head to it.rel }.eachCount()
    val tailCounts = train.groupingBy { it.tail to it.rel }.eachCount()
    val weights =
        FloatArray(train.size) { index ->
            val row = train[index]
            val count = 8L + headCounts.getValue(row.head to row.rel) + tailCounts.getValue(row.tail to row.rel)
            (1.0 / sqrt(count.toDouble())).toFloat()
        }
    val shape = Shape(minOf(settings.batchSize, train.size).toLong(), TRIPLE)
    val random = options.seed?.let(::Random) ?: Random.Default
    // Keep independent shuffled streams for head and tail corruption as in the reference iterator.
    val headBatches = generateSequence { train.indices.shuffled(random).chunked(settings.batchSize) }.flatten().iterator()
    val tailBatches = generateSequence { train.indices.shuffled(random).chunked(settings.batchSize) }.flatten().iterator()
    val batchesPerEpoch = 1 + (train.size - 1) / settings.batchSize
    var corruptHead = false
    Model.newInstance(modelName, manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            block.initialize(manager, DataType.FLOAT32, shape)
            val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(settings.learningRate)).build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            val parameters = block.parameters.values().map { it.array }
            newTrainer(model, config, shape).use { trainer ->
                repeat(options.epochs) { epoch ->
                    var lossSum = 0.0
                    var rowCount = 0
                    repeat(batchesPerEpoch) {
                        val batch = if (corruptHead) headBatches.next() else tailBatches.next()
                        manager.newSubManager().use { scope ->
                            val rows = batch.map(train::get)
                            val positive = scope.relationProjectionBatch(rows)
                            // The OGB reference samples uniformly with replacement from all entities.
                            val input =
                                if (block is PairRE) {
                                    NDList(positive)
                                } else {
                                    val negative =
                                        scope.relationProjectionBatch(rows, settings.negatives) { row ->
                                            val candidate = random.nextLong(data.numEntities)
                                            if (corruptHead) row.copy(head = candidate) else row.copy(tail = candidate)
                                        }
                                    NDList(positive, negative)
                                }
                            val candidateIds =
                                if (block is PairRE) {
                                    scope.create(
                                        LongArray(Math.multiplyExact(batch.size, settings.negatives)) {
                                            random.nextLong(data.numEntities)
                                        },
                                        Shape(batch.size.toLong(), settings.negatives.toLong()),
                                    )
                                } else {
                                    null
                                }
                            val importance = scope.create(FloatArray(batch.size) { weights[batch[it]] })
                            trainer.newGradientCollector().use { collector ->
                                trainer.forward(input).use { scores ->
                                    val negativeScores =
                                        if (block is PairRE && candidateIds != null) {
                                            block.scoreCorruptions(ParameterStore(scope, false), positive, candidateIds, corruptHead)
                                        } else {
                                            scores[1].reshape(batch.size.toLong(), settings.negatives.toLong())
                                        }
                                    val rowLoss =
                                        distanceNegativeSamplingLoss(0f, settings.temperature, scores[0].neg(), negativeScores.neg())
                                    val loss =
                                        rowLoss
                                            .mul(importance)
                                            .sum()
                                            .div(importance.sum())
                                            .mul(0.5f)
                                    val value = loss.getFloat()
                                    check(value.isFinite()) { "Non-finite $modelName loss in epoch ${epoch + 1}." }
                                    collector.backward(loss)
                                    lossSum += value * batch.size
                                    rowCount += batch.size
                                }
                            }
                            trainer.step()
                            parameters.forEach { parameter -> parameter.gradient.use { it.muli(0f) } }
                        }
                        corruptHead = !corruptHead
                    }
                    println("$modelName epoch ${epoch + 1}: loss=${lossSum / rowCount}")
                }
            }
        }
        saveModelOutput(options, data, block)
        afterTraining(block, data.train)
        TriplePredictor(model).use { predictor ->
            val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
            return evaluateEmbeddingSplits(model, manager, predictor, data, splits, options)
        }
    }
}

private fun NDManager.relationProjectionBatch(
    rows: List<TripleKey>,
    copies: Int = 1,
    mutate: (TripleKey) -> TripleKey = { it },
): NDArray {
    val count = Math.multiplyExact(rows.size, copies)
    val ids = LongArray(Math.multiplyExact(count, TRIPLE.toInt()))
    var offset = 0
    for (row in rows) {
        repeat(copies) {
            val (head, relation, tail) = mutate(row)
            ids[offset++] = head
            ids[offset++] = relation
            ids[offset++] = tail
        }
    }
    return create(ids, Shape(count.toLong(), TRIPLE))
}
