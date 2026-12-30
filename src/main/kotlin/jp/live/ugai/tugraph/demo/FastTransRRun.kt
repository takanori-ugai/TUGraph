package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.TransR
import jp.live.ugai.tugraph.train.FastTransRTrainer
import java.nio.file.Path
import kotlin.random.Random

/** Fast-TransX TransR CPU training settings. */
data class FastTransRRunOptions(
    val dimension: Int = 100,
    val relationDimension: Int = dimension,
    val threads: Int = 8,
    val learningRate: Float = 0.001f,
    val margin: Float = 1f,
    val batchesPerEpoch: Int = 100,
    val initTransE: Path? = null,
) {
    init {
        require(dimension > 0 && relationDimension > 0 && threads > 0 && batchesPerEpoch > 0)
        require(learningRate.isFinite() && learningRate > 0f && margin.isFinite() && margin > 0f)
        require(initTransE == null || dimension == relationDimension) {
            "TransR warm starts require matching entity and relation dimensions."
        }
    }
}

internal fun trainFastTransR(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    block: TransR,
    settings: FastTransRRunOptions,
) {
    val start = System.nanoTime()
    val initial =
        settings.initTransE?.let { path ->
            manager.newSubManager().use { temporary ->
                val transE = TransE(data.numEntities, data.numRelations, block.entDim)
                loadTeacherCheckpoint(temporary, path, "transe", data, transE)
                require(transE.getEntities().shape == Shape(data.numEntities, block.entDim))
                require(transE.getEdges().shape == Shape(data.numRelations, block.relDim))
                println("Loaded TransR warm start from $path")
                transE.getEntities().toFloatArray() to transE.getEdges().toFloatArray()
            }
        }
    val training =
        FastTransRTrainer(
            data.train.keys(),
            Math.toIntExact(data.numEntities),
            Math.toIntExact(data.numRelations),
            settings,
            options.seed ?: Random.nextInt(),
            initial,
        )
    training.train(options.epochs)
    block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
    manager.create(training.entities, block.getEntities().shape).use { it.copyTo(block.getEntities()) }
    manager.create(training.relations, block.getEdges().shape).use { it.copyTo(block.getEdges()) }
    manager.create(training.matrices, block.getMatrix().shape).use { it.copyTo(block.getMatrix()) }
    println("Fast TransR training seconds=${(System.nanoTime() - start) / 1e9}")
}
