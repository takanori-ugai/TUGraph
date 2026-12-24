package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.BATCH_SIZE
import jp.live.ugai.tugraph.CsvToNdarray
import jp.live.ugai.tugraph.LEARNING_RATE
import jp.live.ugai.tugraph.NEPOCH
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TripleScoringBlock
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.train.EmbeddingTrainer

internal fun runTripleScoringDemo(
    name: String,
    createBlock: (Long, Long) -> TripleScoringBlock,
) {
    NDManager.newBaseManager().use { manager ->
        val input = CsvToNdarray(manager).read("data/sample.csv")
        val triples = buildTriplesInfo(input)
        Model.newInstance(name, manager.device).use { model ->
            val block = createBlock(triples.numEntities, triples.numEdges)
            model.block = block
            val optimizer = Optimizer.sgd().setLearningRateTracker(Tracker.fixed(LEARNING_RATE)).build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, Shape(BATCH_SIZE.toLong(), TRIPLE)).use { trainer ->
                EmbeddingTrainer(manager.newSubManager(), input, triples.numEntities, trainer, NEPOCH).use {
                    it.training()
                }
            }
            model.newPredictor(NoopTranslator()).use { predictor ->
                ResultEval(
                    triples.inputList,
                    manager.newSubManager(),
                    predictor,
                    triples.numEntities,
                    higherIsBetter = block.higherIsBetter,
                    filtered = true,
                ).use {
                    println("Tail ${it.getTailResult()}")
                    println("Head ${it.getHeadResult()}")
                }
            }
        }
    }
}
