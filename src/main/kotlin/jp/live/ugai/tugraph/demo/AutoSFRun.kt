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
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.AutoSF
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.train.DenseAdagrad
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

internal fun runAutoSF(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    val settings = options.autosf ?: AutoSFRunOptions()
    val entities = Math.toIntExact(data.numEntities)
    // Limit each FP32 candidate-score matrix to roughly 32 MB.
    val batchSize = minOf(settings.batchSize, (8_000_000 / entities).coerceAtLeast(1))
    val shape = Shape(batchSize.toLong(), TRIPLE)
    val block = AutoSF(data.numEntities, data.numRelations, settings.profile, settings.dimension)
    val random = options.seed?.let(::Random) ?: Random.Default
    val train = data.train.keys()

    Model.newInstance("autosf", manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            block.initialize(manager, DataType.FLOAT32, shape)
            val weights = block.parameters.values().map { it.array }
            var rate = settings.learningRate
            val optimizer =
                DenseAdagrad
                    .builder()
                    .optLearningRateTracker(Tracker { rate })
                    .optEpsilon(1e-10f)
                    .build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, shape).use { trainer ->
                repeat(options.epochs) { epoch ->
                    var lossSum = 0.0
                    for (batch in train.shuffled(random).chunked(batchSize)) {
                        manager.newSubManager().use { scope ->
                            val triples = scope.autoSFTriples(batch)
                            trainer.newGradientCollector().use { collector ->
                                trainer.forward(NDList(triples)).use { scores ->
                                    val headLoss = autoSFCrossEntropy(scores[0], triples, 0)
                                    val tailLoss = autoSFCrossEntropy(scores[1], triples, 2)
                                    val loss = headLoss.add(tailLoss).add(scores[2].mul(settings.regularization))
                                    val value = loss.getFloat()
                                    check(value.isFinite()) { "Non-finite AutoSF loss in epoch ${epoch + 1}." }
                                    collector.backward(loss)
                                    lossSum += value
                                }
                            }
                            trainer.step()
                            weights.forEach { weight -> weight.gradient.use { it.muli(0f) } }
                            block.projectEntities()
                        }
                    }
                    println("AutoSF epoch ${epoch + 1}: loss=${lossSum / train.size}")
                    rate *= settings.decay
                }
            }
        }
        saveModelOutput(options, data, block)
        afterTraining(block, data.train)
        val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        return splits.map { (split, rows) ->
            rankAllCandidates(split, rows.keys(), known, entities, batchSize) { head, batch ->
                manager.newSubManager().use { scope ->
                    block.candidates(ParameterStore(scope, false), scope.autoSFTriples(batch), head).toFloatArray()
                }
            }
        }
    }
}

internal fun autoSFCrossEntropy(
    scores: NDArray,
    triples: NDArray,
    column: Int,
): NDArray {
    // Sum cross-entropy per triple without broadcasting scores across batch rows.
    val labels = triples.get(":, $column").reshape(-1, 1)
    return scores
        .logSoftmax(1)
        .gather(labels, 1)
        .sum()
        .neg()
}

private fun NDManager.autoSFTriples(batch: List<TripleKey>): NDArray {
    val ids = LongArray(batch.size * 3)
    for ((row, key) in batch.withIndex()) {
        ids[row * 3] = key.head
        ids[row * 3 + 1] = key.rel
        ids[row * 3 + 2] = key.tail
    }
    return create(ids, Shape(batch.size.toLong(), TRIPLE))
}
