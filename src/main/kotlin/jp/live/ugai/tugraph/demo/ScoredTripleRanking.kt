package jp.live.ugai.tugraph.demo

import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

internal class TripleLinks(
    rows: List<TripleKey>,
) {
    private val heads = rows.groupBy { it.rel to it.tail }.mapValues { (_, triples) -> triples.map { it.head }.toSet() }
    private val tails = rows.groupBy { it.head to it.rel }.mapValues { (_, triples) -> triples.map { it.tail }.toSet() }

    fun known(
        triple: TripleKey,
        head: Boolean,
    ): Set<Long> = if (head) heads[triple.rel to triple.tail].orEmpty() else tails[triple.head to triple.rel].orEmpty()

    fun negative(
        triple: TripleKey,
        count: Int,
        random: Random,
    ): TripleKey {
        val directions = listOf(true, false).filter { known(triple, it).size < count }
        require(directions.isNotEmpty()) { "No valid negative for $triple." }
        val head = directions.random(random)
        val blocked = known(triple, head)
        val candidate =
            generateSequence { random.nextLong(count.toLong()) }
                .take(32)
                .firstOrNull { it !in blocked }
                ?: (0L until count).filterNot { it in blocked }.random(random)
        return if (head) triple.copy(head = candidate) else triple.copy(tail = candidate)
    }
}

internal fun TriplesInfo.keys(): List<TripleKey> = inputList.map { TripleKey(it[0], it[1], it[2]) }

internal fun rankScoredTriples(
    split: EvaluationSplit,
    queries: List<TripleKey>,
    known: TripleLinks?,
    entities: Int,
    batchSize: Int,
    score: (Boolean, List<TripleKey>) -> FloatArray,
): LinkPredictionResult {
    fun metrics(head: Boolean): Map<String, Float> {
        val ranks =
            queries.map { row ->
                val reference = score(head, listOf(row)).single()
                check(reference.isFinite()) { "Non-finite reference score for $row." }
                val blocked = known?.known(row, head).orEmpty()
                val target = if (head) row.head else row.tail
                val candidates = (0L until entities).asSequence().filter { it != target && it !in blocked }
                1 +
                    candidates.chunked(batchSize).sumOf { chunk ->
                        val scores = score(head, chunk.map { if (head) row.copy(head = it) else row.copy(tail = it) })
                        check(scores.all { it.isFinite() }) { "Non-finite candidate scores for $row." }
                        scores.count { it > reference }
                    }
            }
        return rankMetrics(ranks)
    }

    return LinkPredictionResult(split, known != null, metrics(true), metrics(false))
}

internal fun LinkPredictionResult.overallMetrics(): Map<String, Double> =
    (head.keys intersect tail.keys)
        .filter { it in setOf("MRR", "HIT@1", "HIT@3", "HIT@10") }
        .associate { key ->
            key.replace("HIT@", "Hits@") to (head.getValue(key).toDouble() + tail.getValue(key)) / 2
        }

internal fun rankAllCandidates(
    split: EvaluationSplit,
    queries: List<TripleKey>,
    known: TripleLinks?,
    entities: Int,
    batchSize: Int,
    countTies: Boolean = false,
    score: (Boolean, List<TripleKey>) -> FloatArray,
): LinkPredictionResult {
    fun metrics(head: Boolean): Map<String, Float> {
        val ranks =
            queries.chunked(batchSize).flatMap { batch ->
                val scores = score(head, batch)
                check(scores.size == batch.size * entities)
                batch.mapIndexed { row, triple ->
                    val target = Math.toIntExact(if (head) triple.head else triple.tail)
                    val start = row * entities
                    val reference = scores[start + target]
                    val excluded = known?.known(triple, head).orEmpty()
                    var rank = 1
                    for (candidate in 0 until entities) {
                        val value = scores[start + candidate]
                        check(value.isFinite()) { "Non-finite candidate score for $triple." }
                        val outranks = value > reference || (countTies && value == reference)
                        if (candidate != target && outranks && candidate.toLong() !in excluded) rank++
                    }
                    rank
                }
            }
        return rankMetrics(ranks)
    }
    return LinkPredictionResult(split, known != null, metrics(true), metrics(false))
}

internal fun rankMetrics(ranks: List<Int>): Map<String, Float> =
    mapOf("MRR" to ranks.map { 1.0 / it }.average().toFloat()) +
        listOf(1, 3, 10, 100).associate { k -> "HIT@$k" to ranks.count { it <= k }.toFloat() / ranks.size }
