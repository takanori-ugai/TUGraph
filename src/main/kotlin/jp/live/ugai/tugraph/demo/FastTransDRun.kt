package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransD
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.train.FastTransDTrainer
import kotlin.random.Random

/** Fast-TransX TransD CPU training settings. */
data class FastTransDRunOptions(
    val dimension: Int = 100,
    val relationDimension: Int = dimension,
    val threads: Int = 8,
    val learningRate: Float = 0.001f,
    val margin: Float = 1f,
    val batchesPerEpoch: Int = 100,
) {
    init {
        require(dimension > 0 && relationDimension > 0 && threads > 0 && batchesPerEpoch > 0)
        require(learningRate.isFinite() && learningRate > 0f && margin.isFinite() && margin > 0f)
    }
}

internal fun trainFastTransD(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    block: TransD,
    settings: FastTransDRunOptions,
) {
    val start = System.nanoTime()
    val entityShape = Shape(data.numEntities, settings.dimension.toLong())
    val relationShape = Shape(data.numRelations, settings.relationDimension.toLong())
    val initial =
        options.transdInitTransE?.let { path ->
            require(settings.dimension == settings.relationDimension) {
                "TransD warm starts require matching entity and relation dimensions."
            }
            manager.newSubManager().use { temporary ->
                val transE = TransE(data.numEntities, data.numRelations, settings.dimension.toLong())
                loadTeacherCheckpoint(temporary, path, "transe", data, transE)
                require(transE.getEntities().shape == entityShape && transE.getEdges().shape == relationShape) {
                    "TransE checkpoint shapes must match the TransD entity and relation tables."
                }
                println("Loaded TransD warm start from $path")
                transE.getEntities().toFloatArray() to transE.getEdges().toFloatArray()
            }
        }
    val training =
        FastTransDTrainer(
            data.train.keys(),
            Math.toIntExact(data.numEntities),
            Math.toIntExact(data.numRelations),
            settings,
            options.seed ?: Random.nextInt(),
            initial,
        )
    training.train(options.epochs)
    block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
    block.loadFastTransXWeights(manager, training.entities, training.relations, training.entityDirections, training.relationDirections)
    println("Fast TransD training seconds=${(System.nanoTime() - start) / 1e9}")
}
