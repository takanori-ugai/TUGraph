package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.demo.buildTriplesInfo
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.eval.NonFiniteTransEScore
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import jp.live.ugai.tugraph.eval.ResultEvalTransR
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import jp.live.ugai.tugraph.train.TripleKey

/** Runs the bundled demo or the paper's FB15k link prediction configuration on three ID-mapped splits. */
fun main(args: Array<String>) = runTransRDemo(args)

internal fun runTransRDemo(args: Array<String>) {
    require(args.isEmpty() || args.size == 3) { "Usage: TestTransR [train.tsv valid.tsv test.tsv]" }
    NDManager.newBaseManager().use { manager ->
        val tsv = TsvToNdarray(manager)
        val paperSettings = args.isNotEmpty()
        val input = if (paperSettings) tsv.read(args[0]) else CsvToNdarray(manager).read("data/sample.csv")
        val training = buildTriplesInfo(input)
        val validation =
            args.getOrNull(1)?.let { path ->
                tsv.read(path).use { buildTriplesInfo(it) }
            }
        val test =
            args.getOrNull(2)?.let { path ->
                tsv.read(path).use { buildTriplesInfo(it) }
            } ?: training
        if (validation != null) {
            requireDisjointTransRSplits(training.inputList, validation.inputList, test.inputList)
        }
        val numEntities = maxOf(training.numEntities, validation?.numEntities ?: 0, test.numEntities)
        val numRelations = maxOf(training.numEdges, validation?.numEdges ?: 0, test.numEdges)
        val dimension = if (paperSettings) 50L else DIMENSION
        val batchSize = if (paperSettings) 4800 else BATCH_SIZE
        val transR = TransR(numEntities, numRelations, dimension)
        transR.initialize(manager, DataType.FLOAT32, input.shape)

        val transE = TransE(numEntities, numRelations, dimension)
        Model.newInstance("transr-pretraining", manager.device).use { model ->
            model.block = transE
            val config = sgdConfig(manager, if (paperSettings) 0.01f else LEARNING_RATE)
            newTrainer(model, config, Shape(BATCH_SIZE.toLong(), TRIPLE)).use { trainer ->
                val epochs = if (validation == null) NEPOCH else 1000
                EmbeddingTrainer(manager.newSubManager(), input, numEntities, trainer, epochs).use {
                    if (validation == null) {
                        it.training()
                    } else {
                        pretrainForTransR(manager, model, transE, it, validation.inputList)
                    }
                }
                transR.initializeFromTransE(transE)
            }
        }

        Model.newInstance("transr", manager.device).use { model ->
            model.block = transR
            val config = sgdConfig(manager, if (paperSettings) 0.001f else LEARNING_RATE)
            newTrainer(model, config, Shape(batchSize.toLong(), TRIPLE)).use { trainer ->
                val epochs = if (paperSettings) 500 else NEPOCH
                EmbeddingTrainer(manager.newSubManager(), input, numEntities, trainer, epochs).use {
                    it.training(batchSize)
                }
                println(trainer.trainingResult)
            }

            val knownTriples = training.inputList + validation?.inputList.orEmpty() + test.inputList
            model.newPredictor(NoopTranslator(), manager.device).use { predictor ->
                val modes = if (paperSettings) listOf(false, true) else listOf(false)
                for (filtered in modes) {
                    ResultEvalTransR(
                        test.inputList,
                        manager.newSubManager(),
                        predictor,
                        numEntities,
                        transR,
                        filtered = filtered,
                        knownTriples = knownTriples,
                    ).use { result ->
                        val mode = if (filtered) "Filtered" else "Raw"
                        println("$mode ${result.linkPredictionSummary()}")
                    }
                }
            }
        }
    }
}

internal fun requireDisjointTransRSplits(
    training: List<LongArray>,
    validation: List<LongArray>,
    test: List<LongArray>,
) {
    val trainingKeys = training.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
    val validationKeys = validation.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
    require(validationKeys.none { it in trainingKeys }) {
        "TransR pretraining requires a validation split disjoint from the training split."
    }
    val overlaps =
        test.any {
            val key = TripleKey(it[0], it[1], it[2])
            key in trainingKeys || key in validationKeys
        }
    require(!overlaps) {
        "TransR requires a test split disjoint from the training and validation splits."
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
        model.newPredictor(NoopTranslator(), manager.device).use { predictor ->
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
