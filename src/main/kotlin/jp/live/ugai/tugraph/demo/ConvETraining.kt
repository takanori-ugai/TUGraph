package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import jp.live.ugai.tugraph.BATCH_SIZE
import jp.live.ugai.tugraph.ConvE
import jp.live.ugai.tugraph.NEPOCH
import kotlin.random.Random

internal fun trainConvE(
    model: Model,
    convE: ConvE,
    triples: TriplesInfo,
    manager: NDManager,
    epochs: Int = NEPOCH,
    random: Random = Random.Default,
) {
    val numEntities = Math.toIntExact(triples.numEntities)
    val targets = groupConvEQueries(triples.inputList).entries.toList()
    val batchSize = minOf(BATCH_SIZE, (1_000_000 / numEntities).coerceAtLeast(1))
    val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(convE.optimizer()).optDevices(arrayOf(manager.device))

    model.block = convE.allTailScoringBlock()
    try {
        newTrainer(model, config, Shape(batchSize.toLong(), 2)).use { trainer ->
            repeat(epochs) {
                for (batch in targets.shuffled(random).chunked(batchSize)) {
                    manager.newSubManager().use { scope ->
                        val queries = LongArray(batch.size * 2)
                        val labels = FloatArray(batch.size * numEntities) { 0.1f / numEntities }
                        for ((index, entry) in batch.withIndex()) {
                            val (query, tails) = entry
                            queries[index * 2] = query.first
                            queries[index * 2 + 1] = query.second
                            for (tail in tails) {
                                labels[index * numEntities + tail] += 0.9f
                            }
                        }
                        val input = scope.create(queries, Shape(batch.size.toLong(), 2))
                        val target = scope.create(labels, Shape(batch.size.toLong(), numEntities.toLong()))
                        trainer.newGradientCollector().use { collector ->
                            trainer.forward(NDList(input)).use { scores ->
                                convEBinaryCrossEntropy(scores.singletonOrThrow(), target).use { collector.backward(it) }
                            }
                        }
                        trainer.step()
                    }
                }
            }
        }
    } finally {
        model.block = convE
    }
}

internal fun groupConvEQueries(triples: List<LongArray>): Map<Pair<Long, Long>, Set<Int>> {
    val queries = LinkedHashMap<Pair<Long, Long>, MutableSet<Int>>()
    for ((head, relation, tail) in triples) {
        queries.getOrPut(head to relation) { LinkedHashSet() }.add(Math.toIntExact(tail))
    }
    return queries
}

internal fun convEBinaryCrossEntropy(
    logits: NDArray,
    targets: NDArray,
): NDArray =
    Activation.softPlus(logits).use { partition ->
        logits.mul(targets).use { observed ->
            partition.sub(observed).use { it.mean() }
        }
    }
