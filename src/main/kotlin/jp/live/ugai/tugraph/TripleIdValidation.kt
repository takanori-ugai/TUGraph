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
        val minimum = triples.min(intArrayOf(0)).use { it.readLongIds() }
        val maximum = triples.max(intArrayOf(0)).use { it.readLongIds() }
        require(minimum.all { it >= 0 }) { "Triple IDs must be non-negative." }
        require(maximum[0] < numEntities && maximum[2] < numEntities) { "Entity ID out of range." }
        require(maximum[1] < numRelations) { "Relation ID out of range." }
    }
}

private fun NDArray.readLongIds(): LongArray =
    if (dataType == DataType.INT64) {
        toLongArray()
    } else {
        toType(DataType.INT64, false).use { it.toLongArray() }
    }
