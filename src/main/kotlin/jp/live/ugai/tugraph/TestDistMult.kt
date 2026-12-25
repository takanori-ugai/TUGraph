package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.tracker.Tracker
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.demo.buildTriplesInfo
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.eval.ResultEvalDistMult
import jp.live.ugai.tugraph.train.DenseAdagrad
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import jp.live.ugai.tugraph.train.TripleKey

private const val PAPER_DIMENSION = 100L
private const val PAPER_EPOCHS = 100

/** Runs the DistMult example or the paper's FB15k configuration on ID-mapped TSV splits. */
fun main(args: Array<String>) = runDistMultDemo(args)

internal fun runDistMultDemo(args: Array<String>) {
    require(args.isEmpty() || args.size == 3) { "Usage: TestDistMult [train.tsv valid.tsv test.tsv]" }
    NDManager.newBaseManager().use { manager ->
        val paper = args.isNotEmpty()
        val tsv = TsvToNdarray(manager)
        val input = if (paper) tsv.read(args[0]) else CsvToNdarray(manager).read("data/sample.csv")
        val training = buildTriplesInfo(input)
        val validation = args.getOrNull(1)?.let { path -> tsv.read(path).use { buildTriplesInfo(it) } }
        val test = args.getOrNull(2)?.let { path -> tsv.read(path).use { buildTriplesInfo(it) } } ?: training
        if (validation != null) {
            val trainKeys = training.inputList.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
            val validKeys = validation.inputList.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
            require(validKeys.none { it in trainKeys }) { "Training and validation triples must be disjoint." }
            val overlaps =
                test.inputList.any {
                    val key = TripleKey(it[0], it[1], it[2])
                    key in trainKeys || key in validKeys
                }
            require(!overlaps) { "Test triples must be disjoint from training and validation triples." }
        }
        val knownTriples = training.inputList + validation?.inputList.orEmpty() + test.inputList
        val numEntities = maxOf(training.numEntities, validation?.numEntities ?: 0, test.numEntities)
        val numRelations = maxOf(training.numEdges, validation?.numEdges ?: 0, test.numEdges)
        val block = DistMult(numEntities, numRelations, PAPER_DIMENSION)
        val inputShape = Shape(1, TRIPLE)
        block.initialize(manager, DataType.FLOAT32, inputShape)

        Model.newInstance("distmult", manager.device).use { model ->
            model.block = block
            val optimizer = DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(0.1f)).build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            newTrainer(model, config, inputShape).use { trainer ->
                val epochs = if (paper) PAPER_EPOCHS else NEPOCH
                EmbeddingTrainer(manager.newSubManager(), input, numEntities, trainer, epochs).use {
                    it.training()
                }
            }

            model.newPredictor(NoopTranslator(), manager.device).use { predictor ->
                for (filtered in if (paper) listOf(false, true) else listOf(false)) {
                    ResultEvalDistMult(
                        test.inputList,
                        manager.newSubManager(),
                        predictor,
                        numEntities,
                        block,
                        filtered = filtered,
                        knownTriples = knownTriples,
                    ).use { result ->
                        val head = result.getHeadResult()
                        val tail = result.getTailResult()
                        val mrr = (head.getValue("MRR") + tail.getValue("MRR")) / 2f
                        val hits = (head.getValue("HIT@10") + tail.getValue("HIT@10")) / 2f
                        val mode = if (filtered) "Filtered" else "Raw"
                        println("$mode MRR=$mrr Hits@10=$hits")
                    }
                }
            }
        }
    }
}

/** Marker class for the DistMult example. */
class TestDistMult
