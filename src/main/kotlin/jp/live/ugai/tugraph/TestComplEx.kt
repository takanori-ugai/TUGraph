package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.tracker.Tracker
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.demo.buildTriplesInfo
import jp.live.ugai.tugraph.eval.ResultEvalComplEx
import jp.live.ugai.tugraph.train.ComplExTrainer
import jp.live.ugai.tugraph.train.DenseAdagrad
import jp.live.ugai.tugraph.train.TripleKey

private const val PAPER_DIMENSION = 200L
private const val PAPER_BATCHES_PER_EPOCH = 100
private const val PAPER_MAX_EPOCHS = 1000
private const val PAPER_VALIDATION_INTERVAL = 50

/** Runs ComplEx on the bundled sample or on separate, ID-mapped FB15k splits. */
fun main(args: Array<String>) = runComplExDemo(args)

internal fun runComplExDemo(args: Array<String>) {
    require(args.isEmpty() || args.size == 3) { "Usage: TestComplEx [train.tsv valid.tsv test.tsv]" }
    NDManager.newBaseManager().use { manager ->
        val paper = args.isNotEmpty()
        val reader = TsvToNdarray(manager)
        val trainInput = if (paper) reader.read(args[0]) else CsvToNdarray(manager).read("data/sample.csv")
        val training = buildTriplesInfo(trainInput)
        val validation = args.getOrNull(1)?.let { path -> reader.read(path).use { buildTriplesInfo(it) } }
        val test = args.getOrNull(2)?.let { path -> reader.read(path).use { buildTriplesInfo(it) } } ?: training
        if (validation != null) {
            val trainKeys = training.inputList.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
            val validKeys = validation.inputList.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
            require(validKeys.none { it in trainKeys }) { "Training and validation triples must be disjoint." }
            require(test.inputList.none { TripleKey(it[0], it[1], it[2]) in trainKeys || TripleKey(it[0], it[1], it[2]) in validKeys }) {
                "Test triples must be disjoint from training and validation triples."
            }
        }

        val numEntities = maxOf(training.numEntities, validation?.numEntities ?: 0, test.numEntities)
        val numRelations = maxOf(training.numEdges, validation?.numEdges ?: 0, test.numEdges)
        val block = ComplEx(numEntities, numRelations, PAPER_DIMENSION)
        val batchSize = if (paper) maxOf(1, training.inputList.size / PAPER_BATCHES_PER_EPOCH) else training.inputList.size
        val shape = Shape(batchSize.toLong(), TRIPLE)
        val knownTriples = training.inputList + validation?.inputList.orEmpty() + test.inputList

        Model.newInstance("complex", manager.device).use { model ->
            model.block = block
            block.initialize(manager, DataType.FLOAT32, shape)
            val optimizer =
                DenseAdagrad
                    .builder()
                    .optLearningRateTracker(Tracker.fixed(0.5f))
                    .optEpsilonInsideSqrt()
                    .build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            model.newTrainer(config).use { trainer ->
                trainer.initialize(shape)
                val loop = ComplExTrainer(block, trainer, training.inputList, batchSize)
                if (validation == null) {
                    repeat(NEPOCH) { loop.trainEpoch(manager) }
                } else {
                    trainWithValidation(manager, model, block, loop, validation.inputList, knownTriples)
                }
            }

            model.newPredictor(NoopTranslator(), manager.device).use { predictor ->
                for (filtered in if (paper) listOf(false, true) else listOf(false)) {
                    ResultEvalComplEx(
                        test.inputList,
                        manager.newSubManager(),
                        predictor,
                        numEntities,
                        block,
                        filtered = filtered,
                        knownTriples = knownTriples,
                        checkFiniteScores = true,
                    ).use {
                        val mode = if (filtered) "Filtered" else "Raw"
                        println("$mode ${it.complExMetrics()}")
                    }
                }
            }
        }
    }
}

private fun trainWithValidation(
    manager: NDManager,
    model: Model,
    block: ComplEx,
    trainer: ComplExTrainer,
    validation: List<LongArray>,
    knownTriples: List<LongArray>,
) {
    val entities = block.getEntities()
    val relations = block.getEdges()
    val allRows = NDIndex(":")
    manager.newSubManager().use { snapshots ->
        val bestEntities = entities.duplicate().also { it.attach(snapshots) }
        val bestRelations = relations.duplicate().also { it.attach(snapshots) }
        var bestMrr = Double.NEGATIVE_INFINITY
        var bestEpoch = 0
        model.newPredictor(NoopTranslator(), manager.device).use { predictor ->
            for (epoch in 1..PAPER_MAX_EPOCHS) {
                trainer.trainEpoch(manager)
                if (epoch % PAPER_VALIDATION_INTERVAL != 0) continue
                val mrr =
                    ResultEvalComplEx(
                        validation,
                        snapshots.newSubManager(),
                        predictor,
                        block.numEnt,
                        block,
                        filtered = true,
                        knownTriples = knownTriples,
                        checkFiniteScores = true,
                    ).use { it.complExMetrics().getValue("MRR") }
                println("Epoch $epoch filtered validation MRR $mrr")
                if (mrr <= bestMrr) break
                bestMrr = mrr
                bestEpoch = epoch
                bestEntities.set(allRows, entities)
                bestRelations.set(allRows, relations)
            }
        }
        entities.set(allRows, bestEntities)
        relations.set(allRows, bestRelations)
        println("Restored ComplEx epoch $bestEpoch with filtered validation MRR $bestMrr")
    }
}

/** Marker class for the ComplEx example. */
class TestComplEx
