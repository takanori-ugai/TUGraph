package jp.live.ugai.tugraph.xke

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType

/** Exact Euclidean neighbors, computed by bounded matrix products on the embedding device. */
internal fun xkeNeighbors(
    manager: NDManager,
    entities: NDArray,
    neighbors: Int,
): Array<LongArray> {
    require(entities.shape.dimension() == 2 && entities.shape[0] > 0 && neighbors > 0)
    val count = Math.toIntExact(entities.shape[0])
    val limit = minOf(count, neighbors)
    val batchSize = (2_000_000 / count).coerceIn(1, 128)
    val result = Array(count) { LongArray(0) }
    manager.newSubManager().use { scope ->
        val table = entities.toType(DataType.FLOAT32, true).also { it.attach(scope) }
        val norms = table.square().sum(intArrayOf(1)).reshape(1, -1)
        val transposed = table.transpose()
        for (start in 0 until count step batchSize) {
            val end = minOf(start + batchSize, count)
            scope.newSubManager().use { batch ->
                val query = table.get(NDIndex("$start:$end, :")).also { it.attach(batch) }
                // The query norm is constant along each row and does not affect rank.
                val similarities = query.matMul(transposed).muli(2f).subi(norms)
                similarities.topK(limit, 1, true, true).use { top ->
                    val indices = top[1].toLongArray()
                    for (index in start until end) {
                        val offset = (index - start) * limit
                        result[index] = indices.copyOfRange(offset, offset + limit)
                    }
                }
            }
        }
    }
    return result
}
