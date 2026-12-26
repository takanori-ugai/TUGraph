package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.types.DataType
import ai.djl.nn.Block

/** Exclusive bounds for internally generated triples whose IDs have already been checked on the host. */
internal data class TripleIdBounds(
    val entities: Long,
    val relations: Long,
)

internal fun tripleIdCapacity(block: Block): TripleIdBounds? =
    when (block) {
        is TransE -> TripleIdBounds(block.numEnt, block.numEdge)
        is TransR -> TripleIdBounds(block.numEnt, block.numEdge)
        is ComplEx -> TripleIdBounds(block.numEnt, block.numEdge)
        is DistMult -> TripleIdBounds(block.numEnt, block.numEdge)
        is RotatE -> TripleIdBounds(block.numEnt, block.numEdge)
        is QuatE -> TripleIdBounds(block.numEnt, block.numEdge)
        is HyperComplEx -> TripleIdBounds(block.numEnt, block.numEdge)
        else -> null
    }

private data class ValidatedInputs(
    val bounds: TripleIdBounds,
    val arrays: List<NDArray>,
)

private val validatedInputs = ThreadLocal<ValidatedInputs>()

/**
 * Reuse host validation only for the exact, internally generated arrays in a known scoring block.
 * The proof is scoped to synchronous scoring and never survives a failed or completed call.
 */
internal fun <T> withValidatedTripleIds(
    block: Block,
    bounds: TripleIdBounds,
    vararg arrays: NDArray,
    action: () -> T,
): T {
    if (tripleIdCapacity(block) == null) return action()
    val previous = validatedInputs.get()
    validatedInputs.set(ValidatedInputs(bounds, arrays.asList()))
    try {
        return action()
    } finally {
        if (previous == null) validatedInputs.remove() else validatedInputs.set(previous)
    }
}

/** Check IDs before tensor indexing can reinterpret negative values as offsets. */
internal fun validateTripleIds(
    input: NDArray,
    numEntities: Long,
    numRelations: Long,
) {
    require(input.size() % TRIPLE == 0L) { "Input must contain complete triples." }
    require(input.dataType == DataType.INT64 || input.dataType == DataType.INT32) { "Triple IDs must be integers." }
    if (input.size() == 0L) return
    val verified = validatedInputs.get()
    if (verified != null &&
        verified.bounds.entities <= numEntities &&
        verified.bounds.relations <= numRelations &&
        verified.arrays.any { it === input }
    ) {
        return
    }
    input.reshape(input.size() / TRIPLE, TRIPLE).use { triples ->
        val minimum = triples.min(intArrayOf(0)).use { it.readLongIds() }
        val maximum = triples.max(intArrayOf(0)).use { it.readLongIds() }
        require(minimum.all { it >= 0 }) { "Triple IDs must be non-negative." }
        require(maximum[0] < numEntities && maximum[2] < numEntities) { "Entity ID out of range." }
        require(maximum[1] < numRelations) { "Relation ID out of range." }
    }
}

internal fun NDArray.readLongIds(): LongArray =
    if (dataType == DataType.INT64) {
        toLongArray()
    } else {
        toType(DataType.INT64, false).use { it.toLongArray() }
    }
