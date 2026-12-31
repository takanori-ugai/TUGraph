package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.train.TripleKey

/** Normalized rows for a positive and its corruptions, with one fixed endpoint per query. */
internal data class NormalizedCorruptionBatch(
    val fixed: NDArray,
    val varied: NDArray,
    val relation: NDArray,
)

internal fun normalizedCorruptionBatch(
    scope: NDManager,
    table: NDArray,
    edges: NDArray,
    triples: List<TripleKey>,
    negativeIds: LongArray,
    negatives: Int,
    corruptHead: Boolean,
): NormalizedCorruptionBatch {
    val batch = triples.size.toLong()
    val candidates = negatives + 1L
    val fixed = LongArray(triples.size)
    val varied = LongArray(Math.addExact(triples.size, negativeIds.size))
    val relationIds = LongArray(triples.size)
    for ((index, triple) in triples.withIndex()) {
        val offset = index * (negatives + 1)
        val fixedId = if (corruptHead) triple.tail else triple.head
        val positiveId = if (corruptHead) triple.head else triple.tail
        relationIds[index] = triple.rel
        fixed[index] = fixedId
        varied[offset] = positiveId
        for (negative in 0 until negatives) {
            varied[offset + 1 + negative] = negativeIds[index * negatives + negative]
        }
    }
    val normalized =
        if (table.shape[0] <= varied.size) {
            unitEmbeddingRows(table, intArrayOf(1))
        } else {
            normalizeBatchEntities(scope, table, fixed, varied)
        }.also { it.attach(scope) }
    val relation = edges.get(scope.create(relationIds)).also { it.attach(scope) }
    return NormalizedCorruptionBatch(
        normalized.get(scope.create(fixed)),
        normalized.get(scope.create(varied)).reshape(Shape(batch, candidates, table.shape[1])),
        relation,
    )
}

/** Compact sparse batches so repeated IDs share a single differentiable normalization. */
private fun normalizeBatchEntities(
    scope: NDManager,
    table: NDArray,
    fixed: LongArray,
    varied: LongArray,
): NDArray {
    val entityRows = HashMap<Long, Long>()
    for (ids in listOf(fixed, varied)) {
        for (index in ids.indices) {
            ids[index] = entityRows.getOrPut(ids[index]) { entityRows.size.toLong() }
        }
    }
    val unique = LongArray(entityRows.size)
    for ((id, row) in entityRows) unique[row.toInt()] = id
    return unitEmbeddingRows(table.get(scope.create(unique)).also { it.attach(scope) }, intArrayOf(1))
}

/** The first candidate in each row is the observed positive. */
internal fun splitCorruptionScores(scores: NDArray): NDList = NDList(scores.get(":, 0"), scores.get(":, 1:"))
