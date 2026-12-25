package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.BATCH_SIZE
import jp.live.ugai.tugraph.CsvToNdarray
import jp.live.ugai.tugraph.NEPOCH
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TripleScoringBlock
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.train.EmbeddingTrainer

internal fun runTripleScoringDemo(
    name: String,
    trainModel: (Model, TripleScoringBlock, TriplesInfo, NDManager) -> Unit = ::trainTripleScoringModel,
    createBlock: (Long, Long) -> TripleScoringBlock,
) {
    NDManager.newBaseManager().use { manager ->
        val input = CsvToNdarray(manager).read("data/sample.csv")
        val triples = buildTriplesInfo(input)
        Model.newInstance(name, manager.device).use { model ->
            val block = createBlock(triples.numEntities, triples.numEdges)
            model.block = block
            trainModel(model, block, triples, manager)
            model.newPredictor(NoopTranslator()).use { predictor ->
                ResultEval(
                    triples.inputList,
                    manager.newSubManager(),
                    predictor,
                    triples.numEntities,
                    higherIsBetter = block.higherIsBetter,
                    filtered = true,
                ).use {
                    println("Training-data tail ranking ${it.getTailResult()}")
                    println("Training-data head ranking ${it.getHeadResult()}")
                }
            }
        }
    }
}

private fun trainTripleScoringModel(
    model: Model,
    block: TripleScoringBlock,
    triples: TriplesInfo,
    manager: NDManager,
) {
    val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(block.optimizer()).optDevices(arrayOf(manager.device))
    newTrainer(model, config, Shape(BATCH_SIZE.toLong(), TRIPLE)).use { trainer ->
        EmbeddingTrainer(manager.newSubManager(), triples.input, triples.numEntities, trainer, NEPOCH).use {
            it.training()
        }
    }
}
