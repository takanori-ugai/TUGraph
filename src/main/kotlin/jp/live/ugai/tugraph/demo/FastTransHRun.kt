package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransH
import jp.live.ugai.tugraph.train.FastTransHTrainer
import kotlin.random.Random

/** Fast-TransX TransH CPU training settings. */
data class FastTransHRunOptions(
    val dimension: Int = 100,
    val threads: Int = 16,
    val learningRate: Float = 0.001f,
    val margin: Float = 1f,
    val batchesPerEpoch: Int = 100,
) {
    init {
        require(dimension >= 2 && threads > 0 && batchesPerEpoch > 0)
        require(learningRate.isFinite() && learningRate > 0f && margin.isFinite() && margin > 0f)
    }
}

internal fun trainFastTransH(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    block: TransH,
    settings: FastTransHRunOptions,
) {
    val start = System.nanoTime()
    val training =
        FastTransHTrainer(
            data.train.keys(),
            Math.toIntExact(data.numEntities),
            Math.toIntExact(data.numRelations),
            settings,
            options.seed ?: Random.nextInt(),
        )
    training.train(options.epochs)
    block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
    block.loadFastTransXWeights(manager, training.entities, training.relations, training.normals)
    println("Fast TransH training seconds=${(System.nanoTime() - start) / 1e9}")
}
