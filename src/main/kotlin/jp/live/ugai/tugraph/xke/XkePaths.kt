package jp.live.ugai.tugraph.xke

/** A relation ID and the direction in which an edge is traversed. */
data class XkeStep(
    val relation: Long,
    val inverse: Boolean = false,
)

internal class XkePaths(
    train: List<XkeTriple>,
    private val maxLength: Int,
    private val maxPartialPaths: Int,
    private val maxFeatures: Int,
) {
    private data class Edge(
        val target: Long,
        val step: XkeStep,
    )

    private data class Walk(
        val nodes: List<Long>,
        val steps: List<XkeStep>,
    )

    private val neighbors =
        buildMap<Long, MutableList<Edge>> {
            for ((head, relation, tail) in train.distinct()) {
                getOrPut(head) { ArrayList() }.add(Edge(tail, XkeStep(relation)))
                getOrPut(tail) { ArrayList() }.add(Edge(head, XkeStep(relation, inverse = true)))
            }
        }

    fun features(query: XkeTriple): Set<List<XkeStep>> {
        if (query.head == query.tail) return emptySet()
        val left = walks(query.head, (maxLength + 1) / 2, query)
        val right = walks(query.tail, maxLength / 2, query).groupBy { it.nodes.last() }
        val features = LinkedHashSet<List<XkeStep>>()
        for (prefix in left) {
            for (suffix in right[prefix.nodes.last()].orEmpty()) {
                val length = prefix.steps.size + suffix.steps.size
                // Visit the midpoint for each length once.
                if (length == 0 || prefix.steps.size != (length + 1) / 2) continue
                if (prefix.nodes.dropLast(1).any { it in suffix.nodes }) continue
                features.add(prefix.steps + suffix.steps.asReversed().map { it.copy(inverse = !it.inverse) })
                if (features.size >= maxFeatures) return features
            }
        }
        return features
    }

    private fun walks(
        start: Long,
        depth: Int,
        query: XkeTriple,
    ): List<Walk> {
        val output = ArrayList<Walk>()
        output.add(Walk(listOf(start), emptyList()))
        var index = 0
        while (index < output.size && output.size < maxPartialPaths) {
            val walk = output[index++]
            if (walk.steps.size == depth) break
            val source = walk.nodes.last()
            for (edge in neighbors[source].orEmpty()) {
                if (edge.target in walk.nodes || isQueryEdge(source, edge, query)) continue
                output.add(Walk(walk.nodes + edge.target, walk.steps + edge.step))
                if (output.size >= maxPartialPaths) break
            }
        }
        return output
    }

    private fun isQueryEdge(
        source: Long,
        edge: Edge,
        query: XkeTriple,
    ): Boolean =
        edge.step.relation == query.relation &&
            if (edge.step.inverse) {
                source == query.tail && edge.target == query.head
            } else {
                source == query.head && edge.target == query.tail
            }
}
