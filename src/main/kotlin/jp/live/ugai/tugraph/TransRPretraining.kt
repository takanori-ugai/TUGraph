package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.demo.EmbeddingDataset
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.eval.NonFiniteTransEScore
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.EmbeddingTrainer

internal fun initializePaperTransR(
    manager: NDManager,
    data: EmbeddingDataset,
    transR: TransR,
) {
    val transE = TransE(data.numEntities, data.numRelations, transR.entDim)
    Model.newInstance("transr-pretraining", manager.device).use { model ->
        model.block = transE
        newTrainer(model, sgdConfig(manager, 0.01f), Shape(BATCH_SIZE.toLong(), TRIPLE)).use { trainer ->
            EmbeddingTrainer(manager.newSubManager(), data.train.input, data.numEntities, trainer, 1000).use {
                pretrainForTransR(manager, model, transE, it, checkNotNull(data.valid).inputList)
            }
            transR.initializeFromTransE(transE)
        }
    }
}

internal fun pretrainForTransR(
    manager: NDManager,
    model: Model,
    transE: TransE,
    trainer: EmbeddingTrainer,
    validation: List<LongArray>,
) {
    val entities = transE.getEntities()
    val relations = transE.getEdges()
    val allRows = NDIndex(":")
    manager.newSubManager().use { snapshots ->
        val bestEntities = entities.duplicate().also { it.attach(snapshots) }
        val bestRelations = relations.duplicate().also { it.attach(snapshots) }
        var bestRank = Double.POSITIVE_INFINITY
        var bestEpoch = 0
        var checksWithoutImprovement = 0
        TriplePredictor(model).use { predictor ->
            trainer.trainingWithValidation { epoch ->
                val rank =
                    try {
                        ResultEvalTransE(
                            validation,
                            snapshots.newSubManager(),
                            predictor,
                            transE.numEnt,
                            transE,
                            checkFiniteScores = true,
                        ).use { it.linkPredictionSummary().getValue("MR") }
                    } catch (_: NonFiniteTransEScore) {
                        println("Skipping TransR pretraining checkpoint at epoch $epoch because validation scores were non-finite.")
                        Double.POSITIVE_INFINITY
                    }
                if (rank < bestRank) {
                    bestRank = rank
                    bestEpoch = epoch
                    checksWithoutImprovement = 0
                    bestEntities.set(allRows, entities)
                    bestRelations.set(allRows, relations)
                } else {
                    checksWithoutImprovement++
                }
                checksWithoutImprovement >= 5
            }
        }
        check(bestEpoch > 0) { "No TransR pretraining checkpoint had finite validation scores." }
        entities.set(allRows, bestEntities)
        relations.set(allRows, bestRelations)
        println("TransR pretraining checkpoint: epoch $bestEpoch, raw validation mean rank $bestRank")
    }
}

private fun sgdConfig(
    manager: NDManager,
    learningRate: Float,
): DefaultTrainingConfig =
    DefaultTrainingConfig(Loss.l1Loss())
        .optOptimizer(Optimizer.sgd().setLearningRateTracker(Tracker.fixed(learningRate)).build())
        .optDevices(arrayOf(manager.device))
