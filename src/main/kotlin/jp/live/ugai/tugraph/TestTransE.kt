package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.listener.EpochTrainingListener
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.demo.buildTriplesInfo
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.demo.runLegacyEmbeddingDemo
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import jp.live.ugai.tugraph.train.HingeLossLoggingListener

/**
 * Runs an end-to-end TransE training and evaluation pipeline using the TSV dataset at `data/ex/train2id-hrt.txt`.
 *
 * Loads triples from the TSV file, constructs and initializes a TransE model, trains embeddings with a DJL trainer,
 * performs prediction and head/tail evaluations, prints progress and results, and ensures all DJL/NDManager resources
 * are closed before exit.
 */
fun main(args: Array<String>) =
    if (args.isEmpty()) {
        runLegacyEmbeddingDemo("transe", train = "data/ex/train2id-hrt.txt")
    } else {
        runTransEDemo(args)
    }

internal fun runTransEDemo(args: Array<String>) {
    require(args.isEmpty() || args.size == 2) { "Usage: TestTransE [train.tsv valid.tsv]" }
    NDManager.newBaseManager().use { manager ->
        val tsvReader = TsvToNdarray(manager)
        val input = tsvReader.read(args.getOrElse(0) { "data/ex/train2id-hrt.txt" })
        val triples = buildTriplesInfo(input)
        val validation =
            args.getOrNull(1)?.let { path ->
                tsvReader.read(path).use {
                    require(it.size() > 0) { "The validation split is empty." }
                    buildTriplesInfo(it)
                }
            }
        val numEntities = maxOf(triples.numEntities, validation?.numEntities ?: 0)
        val numRelations = maxOf(triples.numEdges, validation?.numEdges ?: 0)
        println("End Loading")
        println("End Loading2")
        val transe =
            TransE(numEntities, numRelations, DIMENSION).also {
                it.initialize(manager, DataType.FLOAT16, input.shape)
            }
        println("End Loading3")
        val model =
            Model.newInstance("transe").also {
                it.block = transe
            }
        val predictor = TriplePredictor(model)

        val lrt = Tracker.fixed(LEARNING_RATE)
        val sgd = Optimizer.sgd().setLearningRateTracker(lrt).build()

        val config =
            DefaultTrainingConfig(Loss.l1Loss()) // Placeholder loss; EmbeddingTrainer computes its own.
                .optOptimizer(sgd) // Optimizer
                .optDevices(manager.engine.getDevices(1)) // single GPU
                .addTrainingListeners(EpochTrainingListener(), HingeLossLoggingListener()) // Hinge loss logging
        println("End Loading4")

        val trainer = newTrainer(model, config, Shape(BATCH_SIZE.toLong(), TRIPLE))

        println("End Loading5")
        println("Training Start")
        val maxEpochs = if (validation == null) NEPOCH else TRANSE_MAX_EPOCHS
        EmbeddingTrainer(manager.newSubManager(), input, numEntities, trainer, maxEpochs).use {
            if (validation == null) it.training() else it.training(validation.inputList)
        }
        println("Training Result")
        println(trainer.trainingResult)

        println("Edge")
        println(transe.getEdges())
        println("Entities")
        println(transe.getEntities())

        manager.create(triples.inputList.first()).use { example ->
            predictor.predict(NDList(example)).use { scores ->
                println("Example training triple score: ${scores.singletonOrThrow().toFloatArray()[0]}")
            }
        }

        val result =
            ResultEvalTransE(
                triples.inputList,
                manager.newSubManager(),
                predictor,
                numEntities,
                transE = transe,
            )
        println("Tail")
        result.getTailResult().forEach {
            println("${it.key} : ${it.value}")
        }
        println("Head")
        result.getHeadResult().forEach {
            println("${it.key} : ${it.value}")
        }
        result.close()
        predictor.close()
        trainer.close()
        model.close()
    }
}

/** Marker class for TestTransE example. */
class TestTransE
