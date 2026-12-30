package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.FastTransETrainer

/** Configuration for sparse, multithreaded TransE training on the CPU. */
data class FastTransERunOptions(
    val dimension: Int = 100,
    val threads: Int = 8,
    val learningRate: Float = 0.001f,
    val margin: Float = 1f,
    val batchesPerEpoch: Int = 1,
) {
    init {
        require(dimension > 0 && threads > 0) { "Fast TransE dimension and threads must be positive." }
        require(batchesPerEpoch > 0) { "Fast TransE batches per epoch must be positive." }
        require(learningRate.isFinite() && learningRate > 0f) { "Fast TransE learning rate must be finite and positive." }
        require(margin.isFinite() && margin > 0f) { "Fast TransE margin must be finite and positive." }
    }
}

internal fun runFastTransE(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    val settings = options.fastTransE ?: FastTransERunOptions()
    val width = settings.dimension.toLong()
    val block = TransE(data.numEntities, data.numRelations, width)
    Model.newInstance("fast-transe", manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            val start = System.nanoTime()
            val training =
                FastTransETrainer(
                    data.train.keys(),
                    Math.toIntExact(data.numEntities),
                    Math.toIntExact(data.numRelations),
                    settings,
                    options.seed ?: kotlin.random.Random.nextInt(),
                )
            training.train(options.epochs)
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            manager.create(training.entities, Shape(data.numEntities, width)).use { it.copyTo(block.getEntities()) }
            manager.create(training.relations, Shape(data.numRelations, width)).use { it.copyTo(block.getEdges()) }
            println("Fast TransE training seconds=${(System.nanoTime() - start) / 1e9}")
        }
        require(
            block.getEntities().shape == Shape(data.numEntities, width) &&
                block.getEdges().shape == Shape(data.numRelations, width),
        ) {
            "Fast TransE checkpoint embedding width differs from --embedding-dim."
        }
        options.modelOutput?.let { writeEmbeddingCheckpoint(it, "fast-transe", data, block::saveParameters) }
        afterTraining(block, data.train)
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        val start = System.nanoTime()
        return TriplePredictor(model).use { predictor ->
            evaluateEmbeddingSplits(model, manager, predictor, data, splits, options).also {
                println("Fast TransE evaluation seconds=${(System.nanoTime() - start) / 1e9}")
            }
        }
    }
}
