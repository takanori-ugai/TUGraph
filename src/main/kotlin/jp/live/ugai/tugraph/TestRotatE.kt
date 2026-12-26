package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.listener.EpochTrainingListener
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.demo.TriplesInfo
import jp.live.ugai.tugraph.demo.buildTriplesInfo
import jp.live.ugai.tugraph.demo.newTrainer
import jp.live.ugai.tugraph.eval.NonFiniteRankingScore
import jp.live.ugai.tugraph.eval.ResultEvalRotatE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import jp.live.ugai.tugraph.train.TripleKey

private fun loadRotatESplit(
    manager: NDManager,
    path: String,
): TriplesInfo {
    val input = TsvToNdarray(manager).read(path)
    require(input.size() > 0) { "Empty RotatE split: $path" }
    return buildTriplesInfo(input)
}

fun main(args: Array<String>) {
    require(args.isEmpty() || args.size in 3..10) {
        "Usage: TestRotatE train.tsv valid.tsv test.tsv [epochs] [dimension] [gamma] [temperature] [negatives] [batchSize] [learningRate]"
    }
    NDManager.newBaseManager().use { manager ->
        val train =
            if (args.isEmpty()) {
                buildTriplesInfo(CsvToNdarray(manager).read("data/sample.csv"))
            } else {
                loadRotatESplit(manager, args[0])
            }
        val valid = args.getOrNull(1)?.let { loadRotatESplit(manager, it) }
        val test = args.getOrNull(2)?.let { loadRotatESplit(manager, it) }
        val splits = listOfNotNull(train, valid, test)
        val known = mutableSetOf<TripleKey>()
        for (split in splits) {
            val keys = split.inputList.map { TripleKey(it[0], it[1], it[2]) }.toSet()
            require(keys.none { it in known }) { "RotatE train, validation and test splits must be disjoint." }
            known.addAll(keys)
        }
        val entities = splits.maxOf { it.numEntities }
        val relations = splits.maxOf { it.numEdges }
        val epochs = args.getOrNull(3)?.toInt() ?: NEPOCH
        val dim = args.getOrNull(4)?.toLong() ?: DIMENSION
        val gamma = args.getOrNull(5)?.toFloat() ?: 12f
        val temperature = args.getOrNull(6)?.toFloat() ?: 1f
        val negatives = args.getOrNull(7)?.toInt() ?: 256
        val batchSize = args.getOrNull(8)?.toInt() ?: 512
        val learningRate = args.getOrNull(9)?.toFloat() ?: 0.0001f
        require(epochs > 0 && learningRate.isFinite() && learningRate > 0f)

        val block = RotatE(entities, relations, dim, gamma, temperature, negatives, batchSize)
        val validationKnown = train.inputList + valid?.inputList.orEmpty()
        val reference = validationKnown + test?.inputList.orEmpty()
        Model.newInstance("rotate", manager.device).use { model ->
            model.block = block
            val config =
                DefaultTrainingConfig(Loss.l1Loss())
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(learningRate)).build())
                    .optDevices(arrayOf(manager.device))
                    .addTrainingListeners(EpochTrainingListener())
            newTrainer(model, config, Shape(batchSize.toLong(), TRIPLE)).use { trainer ->
                EmbeddingTrainer(manager.newSubManager(), train.input, entities, trainer, epochs).use { training ->
                    TriplePredictor(model).use { predictor ->
                        fun metrics(
                            split: TriplesInfo,
                            known: List<LongArray>,
                        ): Pair<Map<String, Float>, Map<String, Float>> =
                            ResultEvalRotatE(
                                split.inputList,
                                manager.newSubManager(),
                                predictor,
                                entities,
                                block,
                                filtered = true,
                                knownTriples = known,
                            ).use { it.getHeadResult() to it.getTailResult() }

                        if (valid == null) {
                            training.training()
                        } else {
                            block.getEntities().duplicate().use { bestEntities ->
                                block.getEdges().duplicate().use { bestRelations ->
                                    var bestMrr = Float.NEGATIVE_INFINITY
                                    training.training { epoch ->
                                        val (head, tail) =
                                            try {
                                                metrics(valid, validationKnown)
                                            } catch (e: NonFiniteRankingScore) {
                                                println("Skipping RotatE validation epoch $epoch with non-finite scores.")
                                                return@training
                                            }
                                        val mrr = (head.getValue("MRR") + tail.getValue("MRR")) / 2f
                                        if (mrr > bestMrr) {
                                            bestMrr = mrr
                                            block.getEntities().copyTo(bestEntities)
                                            block.getEdges().copyTo(bestRelations)
                                        }
                                        println("Validation epoch $epoch filtered MRR $mrr")
                                    }
                                    check(bestMrr.isFinite()) { "No RotatE checkpoint had finite validation scores." }
                                    bestEntities.copyTo(block.getEntities())
                                    bestRelations.copyTo(block.getEdges())
                                }
                            }
                        }
                        val (head, tail) = metrics(test ?: train, reference)
                        val label = if (test == null) "Training-data" else "Test"
                        val paperMetrics = listOf("MR", "MRR", "HIT@1", "HIT@3", "HIT@10")
                        println("$label filtered head $head")
                        println("$label filtered tail $tail")
                        println("$label filtered overall ${paperMetrics.associateWith { (head.getValue(it) + tail.getValue(it)) / 2f }}")
                    }
                }
            }
        }
    }
}

/** Marker class for TestRotatE example. */
class TestRotatE
