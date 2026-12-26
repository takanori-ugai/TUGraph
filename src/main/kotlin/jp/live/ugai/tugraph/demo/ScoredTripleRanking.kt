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
): LinkPredictionResult =
    rankLinkPredictions(split, queries, known, entities) { head, row, candidates ->
        val target = if (head) row.head else row.tail
        rankCandidates(row, target, candidates, batchSize) { ids ->
            score(head, ids.map { if (head) row.copy(head = it) else row.copy(tail = it) })
        }
    }

internal fun rankCandidates(
    query: TripleKey,
    target: Long,
    candidates: Sequence<Long>,
    batchSize: Int,
    score: (List<Long>) -> FloatArray,
): Int {
    val reference = score(listOf(target)).single()
    check(reference.isFinite()) { "Non-finite reference score for $query." }
    return 1 +
        candidates.chunked(batchSize).sumOf { chunk ->
            val scores = score(chunk)
            check(scores.all { it.isFinite() }) { "Non-finite candidate scores for $query." }
            scores.count { it > reference }
        }
}

internal fun rankLinkPredictions(
    split: EvaluationSplit,
    queries: List<TripleKey>,
    known: TripleLinks?,
    entities: Int,
    rank: (Boolean, TripleKey, Sequence<Long>) -> Int,
): LinkPredictionResult {
    fun metrics(head: Boolean): Map<String, Float> {
        val ranks =
            queries.map { row ->
                val blocked = known?.known(row, head).orEmpty()
                val target = if (head) row.head else row.tail
                val candidates = (0L until entities).asSequence().filter { it != target && it !in blocked }
                rank(head, row, candidates)
            }
        return mapOf("MRR" to ranks.map { 1.0 / it }.average().toFloat()) +
            listOf(1, 3, 10, 100).associate { k -> "HIT@$k" to ranks.count { it <= k }.toFloat() / ranks.size }
    }

    return LinkPredictionResult(split, known != null, metrics(true), metrics(false))
}

internal fun LinkPredictionResult.overallMetrics(): Map<String, Double> =
    (head.keys intersect tail.keys)
        .filter { it in setOf("MRR", "HIT@1", "HIT@3", "HIT@10") }
        .associate { key ->
            key.replace("HIT@", "Hits@") to (head.getValue(key).toDouble() + tail.getValue(key)) / 2
        }
