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
        val invalid = triples.lt(0).use { negative ->
            triples.manager.create(longArrayOf(numEntities, numRelations, numEntities)).use { limits ->
                triples.gte(limits).use { tooLarge ->
                    negative.logicalOr(tooLarge).use { it.any().use { flag -> flag.getBoolean() } }
                }
            }
        }
        require(!invalid) { "Triple ID out of range." }
    }
}
