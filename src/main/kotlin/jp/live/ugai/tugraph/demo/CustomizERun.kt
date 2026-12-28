package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import jp.live.ugai.tugraph.customize.CustomizE
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

data class CustomizERunOptions(
    val dimensions: List<Int> = listOf(64, 128, 256, 512, 768),
    val batchSize: Int = 512,
)

private fun customizEBatch(
    rows: List<TripleKey>,
    links: TripleLinks,
    count: Int,
    random: Random,
): CustomizE.TrainingBatch {
    val candidates = rows + rows.map { links.negative(it, count, random) }
    return CustomizE.TrainingBatch(
        LongArray(candidates.size * 3) {
            val triple = candidates[it / 3]
            when (it % 3) {
                0 -> triple.head
                1 -> triple.rel
                else -> triple.tail
            }
        },
        FloatArray(candidates.size) { if (it < rows.size) 1f else -1f },
    )
}

internal fun runCustomizE(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    onDimensions: (Map<Int, Int>) -> Unit,
): List<LinkPredictionResult> {
    val settings = options.customize ?: CustomizERunOptions()
    require(settings.batchSize > 0) { "CustomizE batch size must be positive." }
    require(data.numEntities <= Int.MAX_VALUE && data.numRelations <= Int.MAX_VALUE) { "CustomizE IDs exceed Int range." }
    val train = data.train.keys().distinct()
    require(train.size >= 2) { "CustomizE requires at least two distinct training triples." }
    val entities = data.numEntities.toInt()
    val frequencies = IntArray(entities)
    for (row in train) {
        frequencies[row.head.toInt()]++
        frequencies[row.tail.toInt()]++
    }
    val random = Random(options.seed ?: 42)
    val model = CustomizE(manager, frequencies, data.numRelations.toInt(), settings.dimensions)
    val modelInput = options.modelInput
    if (modelInput != null) {
        readEmbeddingCheckpoint(modelInput, "customize", data, model::loadParameters)
        println("Loaded model from $modelInput")
    } else {
        val trainer = model.BilevelTrainer()
        val trainingLinks = TripleLinks(train)
        repeat(options.epochs) { epoch ->
            val shuffled = train.shuffled(random)
            val outerSize = maxOf(1, train.size / 5)
            val outer = shuffled.take(outerSize).chunked(settings.batchSize)
            val losses =
                shuffled.drop(outerSize).chunked(settings.batchSize).mapIndexed { i, inner ->
                    trainer.step(
                        customizEBatch(inner, trainingLinks, entities, random),
                        customizEBatch(outer[i % outer.size], trainingLinks, entities, random),
                    )
                }
            println("Epoch ${epoch + 1} inner=${losses.map { it.first }.average()} outer=${losses.map { it.second }.average()}")
        }
    }
    options.modelOutput?.let { writeEmbeddingCheckpoint(it, "customize", data, model::saveParameters) }
    val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
    val results =
        data.evaluationSplits().map { (split, queries) ->
            rankScoredTriples(split, queries.keys().distinct(), known, entities, 1024) { _, rows ->
                manager.newSubManager().use { scope ->
                    model.scoreTriples(scope, rows.map { longArrayOf(it.head, it.rel, it.tail) })
                }
            }
        }
    onDimensions(
        model
            .selectedDimensions()
            .toList()
            .groupingBy { it }
            .eachCount(),
    )
    return results
}
