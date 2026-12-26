package jp.live.ugai.tugraph.demo

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import jp.live.ugai.tugraph.BATCH_SIZE
import jp.live.ugai.tugraph.ComplEx
import jp.live.ugai.tugraph.ConvE
import jp.live.ugai.tugraph.CsvToNdarray
import jp.live.ugai.tugraph.NEPOCH
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TsvToNdarray
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.ComplExTrainer
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

/** File format for triples in head, relation, tail order. */
enum class TripleFormat { CSV, TSV }

/** Options shared by the knowledge graph embedding demos. */
data class EmbeddingRunOptions(
    val model: String,
    val train: String = "data/sample.csv",
    val valid: String? = null,
    val test: String? = null,
    val format: TripleFormat? = null,
    val epochs: Int = NEPOCH,
    val device: Device? = null,
    val filtered: Boolean = true,
    val seed: Int? = null,
)

enum class EvaluationSplit { TRAIN, VALID, TEST }

data class LinkPredictionResult(
    val split: EvaluationSplit,
    val filtered: Boolean,
    val head: Map<String, Float>,
    val tail: Map<String, Float>,
)

private class EmbeddingDataset(
    val train: TriplesInfo,
    val valid: TriplesInfo?,
    val test: TriplesInfo?,
) {
    private val splits = listOfNotNull(train, valid, test)
    val numEntities = splits.maxOf { it.numEntities }
    val numRelations = splits.maxOf { it.numEdges }
    val knownTriples = splits.flatMap { it.inputList }

    init {
        val seen = HashSet<TripleKey>()
        for (split in splits) {
            val keys = split.inputList.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
            require(keys.none { it in seen }) { "Train, validation and test splits must be disjoint." }
            seen.addAll(keys)
        }
    }

    fun evaluationSplits(): List<Pair<EvaluationSplit, TriplesInfo>> =
        listOfNotNull(
            valid?.let { EvaluationSplit.VALID to it },
            test?.let { EvaluationSplit.TEST to it },
        ).ifEmpty { listOf(EvaluationSplit.TRAIN to train) }
}

private fun loadSplit(
    manager: NDManager,
    path: String,
    format: TripleFormat?,
): TriplesInfo {
    val input =
        when (format ?: if (path.endsWith(".csv", ignoreCase = true)) TripleFormat.CSV else TripleFormat.TSV) {
            TripleFormat.CSV -> CsvToNdarray(manager).read(path)
            TripleFormat.TSV -> TsvToNdarray(manager).read(path)
        }
    require(input.size() > 0) { "Empty triple file: $path" }
    return buildTriplesInfo(input)
}

/** Train a registered model and report rankings on the requested splits. */
fun runEmbedding(options: EmbeddingRunOptions): List<LinkPredictionResult> = runEmbedding(options) { _, _ -> }

internal fun runEmbedding(
    options: EmbeddingRunOptions,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    require(options.epochs > 0) { "Epochs must be positive." }
    val modelName = options.model.lowercase()
    require(modelName in embeddingModels) { "Unknown model ${options.model}. Available models: ${embeddingModels.joinToString()}." }
    val manager = options.device?.let { NDManager.newBaseManager(it) } ?: NDManager.newBaseManager()
    return manager.use {
        options.seed?.let { seed -> manager.engine.setRandomSeed(seed) }
        val data =
            EmbeddingDataset(
                loadSplit(manager, options.train, options.format),
                options.valid?.let { path -> loadSplit(manager, path, options.format) },
                options.test?.let { path -> loadSplit(manager, path, options.format) },
            )
        val block = createEmbeddingBlock(modelName, data.numEntities, data.numRelations)
        Model.newInstance(modelName, manager.device).use { model ->
            model.block = block
            if (block is ConvE) {
                val training =
                    TriplesInfo(
                        data.train.input,
                        data.train.inputList,
                        data.numEntities,
                        data.numRelations,
                        data.train.numTriples,
                    )
                trainConvE(model, block, training, manager, options.epochs, options.seed?.let(::Random) ?: Random.Default)
            } else if (block is ComplEx) {
                val batchSize = maxOf(1, data.train.numTriples / 100)
                val shape = Shape(batchSize.toLong(), TRIPLE)
                block.initialize(manager, embeddingDataType(block), shape)
                val config =
                    DefaultTrainingConfig(Loss.l1Loss())
                        .optOptimizer(embeddingOptimizer(block))
                        .optDevices(arrayOf(manager.device))
                newTrainer(model, config, shape).use { trainer ->
                    val loop = ComplExTrainer(block, trainer, data.train.inputList, batchSize)
                    repeat(options.epochs) { loop.trainEpoch(manager) }
                }
            } else {
                val shape = Shape(BATCH_SIZE.toLong(), TRIPLE)
                block.initialize(manager, embeddingDataType(block), shape)
                val config =
                    DefaultTrainingConfig(Loss.l1Loss())
                        .optOptimizer(embeddingOptimizer(block))
                        .optDevices(arrayOf(manager.device))
                newTrainer(model, config, shape).use { trainer ->
                    EmbeddingTrainer(
                        manager.newSubManager(),
                        data.train.input,
                        data.numEntities,
                        trainer,
                        options.epochs,
                        enableMatryoshka = modelName.endsWith("-matryoshka"),
                    ).use { trainerLoop -> trainerLoop.training() }
                }
            }
            afterTraining(block, data.train)
            TriplePredictor(model).use { predictor ->
                data.evaluationSplits().map { (split, queries) ->
                    manager.newSubManager().use { scope ->
                        embeddingEvaluator(
                            queries.inputList,
                            scope,
                            predictor,
                            data.numEntities,
                            block,
                            options.filtered,
                            data.knownTriples,
                        ).use { evaluator ->
                            LinkPredictionResult(split, options.filtered, evaluator.getHeadResult(), evaluator.getTailResult())
                        }
                    }
                }
            }
        }
    }
}
