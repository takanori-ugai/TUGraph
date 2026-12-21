package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.types.DataType

/** Check IDs before tensor indexing can reinterpret negative values as offsets. */
internal fun validateTripleIds(
    input: NDArray,
    numEntities: Long,
    numRelations: Long,
) {
    require(input.size() % TRIPLE == 0L) { "Input must contain complete triples." }
    require(input.dataType == DataType.INT64 || input.dataType == DataType.INT32) { "Triple IDs must be integers." }
    if (input.size() == 0L) return
    input.reshape(input.size() / TRIPLE, TRIPLE).use { triples ->
        val min = triples.min(intArrayOf(0)).use { it.toType(DataType.INT64, true).use { values -> values.toLongArray() } }
        val max = triples.max(intArrayOf(0)).use { it.toType(DataType.INT64, true).use { values -> values.toLongArray() } }
        require(min.all { it >= 0 }) { "Triple IDs must be non-negative." }
        require(max[0] < numEntities && max[2] < numEntities) { "Entity ID out of range." }
        require(max[1] < numRelations) { "Relation ID out of range." }
    }
}
