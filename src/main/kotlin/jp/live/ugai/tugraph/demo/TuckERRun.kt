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
import jp.live.ugai.tugraph.TuckER
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

/** Defaults follow the paper's FB15k configuration. */
data class TuckERRunOptions(
    val entityDimension: Long = 200,
    val relationDimension: Long = 200,
    val batchSize: Int = 128,
    val learningRate: Float = 0.003f,
    val decay: Float = 0.99f,
    val labelSmoothing: Float = 0f,
    val inputDropout: Float = 0.2f,
    val relationDropout: Float = 0.2f,
    val outputDropout: Float = 0.3f,
) {
    init {
        require(entityDimension > 0 && relationDimension > 0 && batchSize > 0)
        require(learningRate.isFinite() && learningRate > 0f)
        require(decay > 0f && decay <= 1f)
        require(labelSmoothing >= 0f && labelSmoothing < 1f)
        require(listOf(inputDropout, relationDropout, outputDropout).all { it >= 0f && it < 1f })
    }
}

internal fun TuckERRunOptions.effectiveBatchSize(numEntities: Int): Int {
    // Bound each FP32 batch tensor independently. Allow a single query even if it exceeds a budget.
    val candidateLimit = 1_000_000 / numEntities
    val matrixLimit = 8_000_000L / entityDimension / entityDimension
    return minOf(batchSize.toLong(), candidateLimit.toLong(), matrixLimit).coerceAtLeast(1).toInt()
}

internal fun runTuckER(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
): List<LinkPredictionResult> {
    val settings = options.tucker ?: TuckERRunOptions()
    val random = options.seed?.let(::Random) ?: Random.Default
    val entities = Math.toIntExact(data.numEntities)
    val batchSize = settings.effectiveBatchSize(entities)
    val shape = Shape(batchSize.toLong(), 2)
    val train = data.train.inputList
    val targets = groupConvEQueries(train + train.map { (h, r, t) -> longArrayOf(t, r + data.numRelations, h) }).entries.toList()
    val block =
        TuckER(
            data.numEntities,
            data.numRelations,
            settings.entityDimension,
            settings.relationDimension,
            settings.inputDropout,
            settings.relationDropout,
            settings.outputDropout,
        )
    Model.newInstance("tucker", manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            block.initialize(manager, DataType.FLOAT32, shape)
            var rate = settings.learningRate
            val optimizer = Optimizer.adam().optLearningRateTracker(Tracker { rate }).build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, shape).use { trainer ->
                repeat(options.epochs) { epoch ->
                    var lossSum = 0.0
                    for (batch in targets.shuffled(random).chunked(batchSize)) {
                        manager.newSubManager().use { scope ->
                            val ids = LongArray(batch.size * 2)
                            val labels = FloatArray(batch.size * entities) { settings.labelSmoothing / entities }
                            for ((row, entry) in batch.withIndex()) {
                                val (query, tails) = entry
                                ids[row * 2] = query.first
                                ids[row * 2 + 1] = query.second
                                for (tail in tails) labels[row * entities + tail] += 1f - settings.labelSmoothing
                            }
                            val queries = scope.create(ids, Shape(batch.size.toLong(), 2))
                            val target = scope.create(labels, Shape(batch.size.toLong(), data.numEntities))
                            trainer.newGradientCollector().use { collector ->
                                trainer.forward(NDList(queries)).use { scores ->
                                    convEBinaryCrossEntropy(scores.head(), target).use { loss ->
                                        collector.backward(loss)
                                        lossSum += loss.getFloat() * batch.size
                                    }
                                }
                            }
                            trainer.step()
                        }
                    }
                    println("TuckER epoch ${epoch + 1}: loss=${lossSum / targets.size}")
                    rate *= settings.decay
                }
            }
        }
        saveModelOutput(options, data, block)
        val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        return splits.map { (split, rows) ->
            rankAllCandidates(split, rows.keys(), known, entities, batchSize) { head, batch ->
                val ids = LongArray(batch.size * 2)
                for ((row, triple) in batch.withIndex()) {
                    ids[row * 2] = if (head) triple.tail else triple.head
                    ids[row * 2 + 1] = if (head) triple.rel + data.numRelations else triple.rel
                }
                manager.newSubManager().use { scope ->
                    val queries = scope.create(ids, Shape(batch.size.toLong(), 2))
                    block.forward(ParameterStore(scope, false), NDList(queries), false).head().toFloatArray()
                }
            }
        }
    }
}
