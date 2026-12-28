package jp.live.ugai.tugraph.demo

import jp.live.ugai.tugraph.train.TripleKey

internal data class RelationPath(
    val first: Long,
    val second: Long = -1,
)

internal data class PathEvidence(
    val path: RelationPath,
    val reliability: Double,
    val walks: Long,
)

internal data class EntityPair(
    val head: Long,
    val tail: Long,
)

internal class PTransEPaths(
    train: List<TripleKey>,
    private val relationCount: Long,
) {
    private data class Edge(
        val relation: Long,
        val probability: Double,
    )

    private val outgoing: Map<Long, Map<Long, List<Edge>>>
    private val confidence: Map<RelationPath, Map<Long, Long>>
    private val pathCounts: Map<RelationPath, Long>
    val trainingPaths: Map<EntityPair, List<PathEvidence>>

    init {
        val graph = (train.asSequence() + train.asSequence().map(::inverse)).distinct().groupBy { it.head }
        val degrees = graph.mapValues { (_, edges) -> edges.groupingBy { it.rel }.eachCount() }
        outgoing =
            graph.mapValues { (head, edges) ->
                edges.groupBy({ it.tail }) { Edge(it.rel, 1.0 / degrees.getValue(head).getValue(it.rel)) }
            }

        val totals = HashMap<RelationPath, Long>()
        for (degree in degrees.values) {
            for ((reverse, incomingCount) in degree) {
                val first = inverseRelation(reverse)
                totals.merge(RelationPath(first), incomingCount.toLong(), Long::plus)
                for ((second, outgoingCount) in degree) {
                    totals.merge(RelationPath(first, second), incomingCount.toLong() * outgoingCount, Long::plus)
                }
            }
        }
        pathCounts = totals

        val support = HashMap<RelationPath, MutableMap<Long, Long>>()
        trainingPaths =
            graph.values.flatten().groupBy { EntityPair(it.head, it.tail) }.mapValues { (pair, facts) ->
                val paths = discover(pair.head, pair.tail)
                for (item in paths) {
                    val targets = support.getOrPut(item.path) { HashMap() }
                    for (fact in facts) targets.merge(fact.rel, item.walks, Long::plus)
                }
                keepReliable(paths)
            }
        confidence = support
    }

    fun inverse(row: TripleKey): TripleKey = TripleKey(row.tail, inverseRelation(row.rel), row.head)

    fun paths(
        head: Long,
        tail: Long,
    ): List<PathEvidence> = trainingPaths[EntityPair(head, tail)] ?: keepReliable(discover(head, tail))

    fun confidence(
        path: RelationPath,
        relation: Long,
    ): Double = (confidence[path]?.get(relation) ?: 0L).toDouble() / pathCounts.getValue(path)

    private fun inverseRelation(relation: Long): Long = if (relation < relationCount) relation + relationCount else relation - relationCount

    private fun keepReliable(paths: List<PathEvidence>): List<PathEvidence> {
        val total = paths.sumOf { it.reliability }
        return paths.mapNotNull { path ->
            val probability = path.reliability / total
            if (probability > 0.01) path.copy(reliability = probability) else null
        }
    }

    private fun discover(
        head: Long,
        tail: Long,
    ): List<PathEvidence> {
        val from = outgoing[head].orEmpty()
        val to = outgoing[tail].orEmpty()
        val evidence = HashMap<RelationPath, PathEvidence>()
        for (edge in from[tail].orEmpty()) {
            val path = RelationPath(edge.relation)
            evidence[path] = PathEvidence(path, edge.probability, 1)
        }
        val intermediates = if (from.size <= to.size) from.keys else to.keys
        for (middle in intermediates) {
            for (first in from[middle].orEmpty()) {
                for (reverse in to[middle].orEmpty()) {
                    val second = inverseRelation(reverse.relation)
                    val path = RelationPath(first.relation, second)
                    val previous = evidence[path]
                    // PCRA divides by outgoing degree at the middle node for the second relation.
                    val probability = first.probability * forwardProbability(middle, tail, second)
                    evidence[path] = PathEvidence(path, (previous?.reliability ?: 0.0) + probability, (previous?.walks ?: 0) + 1)
                }
            }
        }
        return evidence.values.toList()
    }

    private fun forwardProbability(
        head: Long,
        tail: Long,
        relation: Long,
    ): Double =
        outgoing
            .getValue(head)
            .getValue(tail)
            .first { it.relation == relation }
            .probability
}
