package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.Rescal
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.train.FastRescalTrainer
import kotlin.random.Random

/** Fast-TransX-style CPU training settings for the RESCAL bilinear score. */
data class FastRescalRunOptions(
    val dimension: Int = 100,
    val threads: Int = 8,
    val learningRate: Float = 0.01f,
    val margin: Float = 1f,
    val batchesPerEpoch: Int = 100,
) {
    init {
        require(dimension > 0 && threads > 0 && batchesPerEpoch > 0)
        require(learningRate.isFinite() && learningRate > 0f && margin.isFinite() && margin > 0f)
    }
}

internal fun trainFastRescal(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    block: Rescal,
    settings: FastRescalRunOptions,
) {
    val start = System.nanoTime()
    val trainer =
        FastRescalTrainer(
            data.train.keys(),
            Math.toIntExact(data.numEntities),
            Math.toIntExact(data.numRelations),
            settings,
            options.seed ?: Random.nextInt(),
        )
    trainer.train(options.epochs)
    block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
    val entities = block.parameters.get("entities").array
    val relations = block.parameters.get("relations").array
    manager.create(trainer.entities, entities.shape).use { it.copyTo(entities) }
    manager.create(trainer.relations, relations.shape).use { it.copyTo(relations) }
    println("Fast RESCAL training seconds=${(System.nanoTime() - start) / 1e9}")
}

internal fun requireFastRescalRank(
    block: Rescal,
    data: EmbeddingDataset,
    settings: FastRescalRunOptions,
) {
    val width = settings.dimension.toLong()
    require(
        block.parameters
            .get("entities")
            .array.shape == Shape(data.numEntities, width) &&
            block.parameters
                .get("relations")
                .array.shape == Shape(data.numRelations, width * width),
    ) { "Fast RESCAL checkpoint rank differs from --embedding-dim." }
}
