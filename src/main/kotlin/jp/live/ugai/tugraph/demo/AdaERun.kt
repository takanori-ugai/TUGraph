package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import jp.live.ugai.tugraph.adae.AdaE
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

/** Settings for AdaE with a shared ComplEx embedding table. */
data class AdaERunOptions(
    val maxDimension: Int = 256,
    val batchSize: Int = 1024,
    val pickerWidth: Int = 512,
    val pickerInterval: Int = 2,
    val learningRate: Float = 0.1f,
) {
    init {
        require(maxDimension > 0 && batchSize > 0 && pickerWidth > 0 && pickerInterval > 0)
        require(learningRate.isFinite() && learningRate > 0f)
    }
}

internal fun runAdaE(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
    onDimensions: (Map<Int, Int>) -> Unit,
): List<LinkPredictionResult> {
    val settings = options.adae ?: AdaERunOptions()
    val entities = Math.toIntExact(data.numEntities)
    val rows = data.train.keys().distinct()
    val frequency = IntArray(entities)
    for (row in rows) {
        frequency[row.head.toInt()]++
        frequency[row.tail.toInt()]++
    }
    val model = AdaE(manager, frequency, data.numRelations, settings.maxDimension, settings.pickerWidth, settings.learningRate)
    val batchSize = minOf(settings.batchSize, (4_000_000 / entities).coerceAtLeast(1))
    val input = options.modelInput
    if (input != null) {
        readEmbeddingCheckpoint(input, "adae", data, model::load)
        println("Loaded model from $input")
    } else {
        require(rows.size >= 2) { "AdaE needs at least two distinct training triples for its inner and outer splits." }
        val random = Random(options.seed ?: 42)
        var updates = 0
        repeat(options.epochs) { epoch ->
            val shuffled = rows.shuffled(random)
            val outerSize = maxOf(1, rows.size / 5)
            val outer = shuffled.take(outerSize).chunked(batchSize)
            val temperature = maxOf(0.01f, 1f - 0.05f * epoch)
            var loss = 0.0
            var outerIndex = 0
            for (batch in shuffled.drop(outerSize).chunked(batchSize)) {
                if (updates % settings.pickerInterval == 0) {
                    model.update(packAdaETriples(outer[outerIndex % outer.size]), temperature, updatePicker = true)
                    outerIndex++
                }
                loss += model.update(packAdaETriples(batch), temperature, updatePicker = false) * batch.size
                updates++
            }
            println("AdaE epoch ${epoch + 1}: loss=${loss / (rows.size - outerSize)}")
        }
    }
    options.modelOutput?.let { writeEmbeddingCheckpoint(it, "adae", data, model::save) }
    val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
    val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
    return manager.newSubManager().use { evaluation ->
        val (factors, sizes) = model.inference(evaluation)
        val dimensionCounts =
            sizes
                .asList()
                .groupingBy { it }
                .eachCount()
                .toSortedMap()
        onDimensions(dimensionCounts)
        splits.map { (split, triples) ->
            rankAllCandidates(split, triples.keys(), known, entities, batchSize) { head, batch ->
                evaluation.newSubManager().use { scope ->
                    scope.tempAttachAll(factors)
                    val fixed = scope.create(LongArray(batch.size) { if (head) batch[it].tail else batch[it].head })
                    val relations = scope.create(LongArray(batch.size) { batch[it].rel })
                    model.scores(factors, fixed, relations, head).toFloatArray()
                }
            }
        }
    }
}

private fun packAdaETriples(rows: List<TripleKey>): LongArray {
    val triples = LongArray(rows.size * 3)
    for ((i, row) in rows.withIndex()) {
        triples[3 * i] = row.head
        triples[3 * i + 1] = row.rel
        triples[3 * i + 2] = row.tail
    }
    return triples
}
