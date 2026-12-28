package jp.live.ugai.tugraph.xke

data class XkePredOptions(
    val neighbors: Int = 5,
    val predictionBatchSize: Int = 4096,
    val explanation: XkeTrueOptions = XkeTrueOptions(),
) {
    init {
        require(neighbors > 0 && predictionBatchSize > 0)
    }
}

data class XkePredResult(
    val explanation: XkeTrueResult,
    val candidates: Long,
    val predictedEdges: Int,
)

/** Build the explanation graph from the teacher's predictions near observed training and validation edges. */
fun runXkePred(
    train: List<XkeTriple>,
    validation: List<XkeTriple>,
    test: List<XkeTriple>,
    numEntities: Int,
    nearest: (Long) -> LongArray,
    options: XkePredOptions = XkePredOptions(),
    higherIsBetter: Boolean = true,
    score: (List<XkeTriple>) -> FloatArray,
): XkePredResult {
    var graph: PredictedXkeGraph? = null
    val result =
        runXke(train, validation, test, numEntities, options.explanation, higherIsBetter, score) { seeds, accepts ->
            predictXkeGraph(seeds, numEntities, nearest, options, accepts).also { graph = it }.edges
        }
    val stats = checkNotNull(graph)
    return XkePredResult(result, stats.candidates, stats.edges.size)
}

internal data class PredictedXkeGraph(
    val edges: List<XkeTriple>,
    val candidates: Long,
)

internal fun predictXkeGraph(
    seeds: List<XkeTriple>,
    numEntities: Int,
    nearest: (Long) -> LongArray,
    options: XkePredOptions,
    accepts: (List<XkeTriple>) -> BooleanArray,
): PredictedXkeGraph {
    val limit = minOf(numEntities, options.neighbors)
    val cache = HashMap<Long, LongArray>()

    fun neighborhood(entity: Long): LongArray =
        cache.getOrPut(entity) {
            (sequenceOf(entity) + nearest(entity).asSequence())
                .distinct()
                .take(limit)
                .onEach { require(it in 0 until numEntities) { "XKE neighbor ID out of range: $it." } }
                .toList()
                .toLongArray()
        }

    val edges = ArrayList<XkeTriple>()
    var total = 0L
    for ((relation, rows) in seeds.groupBy { it.relation }) {
        val seen = HashSet<XkeTriple>()
        val batch = ArrayList<XkeTriple>(options.predictionBatchSize)

        fun flush() {
            if (batch.isNotEmpty()) {
                val keep = accepts(batch)
                require(keep.size == batch.size) { "XKE requires one teacher decision per candidate." }
                for (index in batch.indices) if (keep[index]) edges.add(batch[index])
                total += batch.size
                batch.clear()
            }
        }
        for (seed in rows) {
            for (head in neighborhood(seed.head)) {
                for (tail in neighborhood(seed.tail)) {
                    val candidate = XkeTriple(head, relation, tail)
                    if (seen.add(candidate)) {
                        batch.add(candidate)
                        if (batch.size == options.predictionBatchSize) flush()
                    }
                }
            }
        }
        flush()
    }
    return PredictedXkeGraph(edges, total)
}
