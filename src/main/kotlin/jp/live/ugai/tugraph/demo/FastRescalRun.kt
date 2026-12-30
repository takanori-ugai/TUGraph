package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.Rescal
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.train.applyAdagradStep
import kotlin.random.Random

internal const val RESCAL_ADAGRAD_EPSILON = 1e-10f

/**
 * Full-vocabulary RESCAL training with a compact relation table for each batch.
 * All entity rows participate in the softmax, while only the gathered relations have gradients.
 */
internal fun trainFastRescal(
    manager: NDManager,
    data: TriplesInfo,
    block: Rescal,
    settings: RescalRunOptions,
    batchSize: Int,
    epochs: Int,
    random: Random,
) {
    val entities = block.parameters.get("entities").array
    val relations = block.parameters.get("relations").array
    entities.setRequiresGradient(true)
    relations.setRequiresGradient(false)
    val targets = settings.targets.toSet()
    manager.newSubManager().use { state ->
        val entityHistory = state.zeros(entities.shape)
        val relationHistory = state.zeros(relations.shape)
        repeat(epochs) { epoch ->
            var lossSum = 0.0
            for (rows in data.inputList.shuffled(random).chunked(batchSize)) {
                state.newSubManager().use { scope ->
                    val relationIds = LinkedHashMap<Long, Long>()
                    val triples = LongArray(rows.size * TRIPLE.toInt())
                    for ((i, row) in rows.withIndex()) {
                        val offset = i * TRIPLE.toInt()
                        triples[offset] = row[0]
                        triples[offset + 1] = relationIds.getOrPut(row[1]) { relationIds.size.toLong() }
                        triples[offset + 2] = row[2]
                    }
                    val ids = scope.create(relationIds.keys.toLongArray())
                    val index = NDIndex("{}", ids)
                    val selected = relations.get(scope, index).also { it.setRequiresGradient(true) }
                    val selectedHistory = relationHistory.get(scope, index)
                    val batch = scope.create(triples, Shape(rows.size.toLong(), TRIPLE))
                    manager.engine.newGradientCollector().use { collector ->
                        block.trainingScores(batch, entities, selected).use { scores ->
                            val loss = rescalLoss(batch, scores, targets, settings.regularization)
                            val scalar = loss.getFloat()
                            check(scalar.isFinite()) { "Non-finite Fast RESCAL loss in epoch ${epoch + 1}." }
                            collector.backward(loss)
                            lossSum += scalar * rows.size
                        }
                    }
                    entities.gradient.use { gradient ->
                        applyAdagradStep(entities, gradient, entityHistory, settings.learningRate, RESCAL_ADAGRAD_EPSILON)
                        gradient.muli(0f)
                    }
                    selected.gradient.use { gradient ->
                        applyAdagradStep(selected, gradient, selectedHistory, settings.learningRate, RESCAL_ADAGRAD_EPSILON)
                    }
                    relations.set(index, selected)
                    relationHistory.set(index, selectedHistory)
                }
            }
            println("Fast RESCAL epoch ${epoch + 1}: loss=${lossSum / data.numTriples}")
        }
    }
}

internal fun requireFastRescalRank(
    block: Rescal,
    data: EmbeddingDataset,
    rank: Long,
) {
    require(
        block.parameters
            .get("entities")
            .array.shape == Shape(data.numEntities, rank) &&
            block.parameters
                .get("relations")
                .array.shape == Shape(data.numRelations, Math.multiplyExact(rank, rank)),
    ) { "Fast RESCAL checkpoint rank differs from --embedding-dim." }
}
