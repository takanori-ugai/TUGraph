package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.DIMENSION
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransE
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

internal val fastTransEModels = setOf("fast-transe", "transe")

// Keep the embedding width used by existing TransE checkpoints and TransD warm starts.
internal fun defaultFastTransEOptions(model: String): FastTransERunOptions =
    if (model == "transe") FastTransERunOptions(dimension = DIMENSION.toInt()) else FastTransERunOptions()

internal fun trainFastTransE(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    block: TransE,
    settings: FastTransERunOptions,
) {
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
    manager.create(training.entities, Shape(data.numEntities, block.dim)).use { it.copyTo(block.getEntities()) }
    manager.create(training.relations, Shape(data.numRelations, block.dim)).use { it.copyTo(block.getEdges()) }
    println("Fast TransE training seconds=${(System.nanoTime() - start) / 1e9}")
}
