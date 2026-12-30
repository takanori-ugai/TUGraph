package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import jp.live.ugai.tugraph.TransD
import jp.live.ugai.tugraph.TransE
import java.nio.ByteBuffer
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

internal fun saveTransECheckpoint(
    block: TransE,
    path: Path,
    trainingTriples: List<LongArray>,
) {
    val destination = path.toAbsolutePath()
    Files.createDirectories(destination.parent)
    val temporary = Files.createTempFile(destination.parent, ".transe-", ".params")
    try {
        block.getEntities().manager.create(trainingFingerprint(trainingTriples)).use { fingerprint ->
            Files.newOutputStream(temporary).use { NDList(block.getEntities(), block.getEdges(), fingerprint).encode(it) }
        }
        try {
            Files.move(temporary, destination, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } catch (_: AtomicMoveNotSupportedException) {
            Files.move(temporary, destination, StandardCopyOption.REPLACE_EXISTING)
        }
    } finally {
        Files.deleteIfExists(temporary)
    }
}

internal fun loadTransECheckpoint(
    manager: NDManager,
    block: TransD,
    path: Path,
    trainingTriples: List<LongArray>,
) = withTransECheckpoint(manager, path, trainingTriples, block::initializeFromTransE)

internal fun withTransECheckpoint(
    manager: NDManager,
    path: Path,
    trainingTriples: List<LongArray>,
    useWeights: (NDArray, NDArray) -> Unit,
) {
    manager.newSubManager().use { scope ->
        Files.newInputStream(path).use { stream ->
            NDList.decode(scope, stream).use { weights ->
                require(weights.size == 3) { "Expected a TransE checkpoint with embedding tables and a training fingerprint." }
                require(weights[2].toIntArray().contentEquals(trainingFingerprint(trainingTriples))) {
                    "The TransE checkpoint was exported from a different training split or ID mapping."
                }
                useWeights(weights[0], weights[1])
            }
        }
    }
}

internal fun trainingFingerprint(triples: List<LongArray>): IntArray {
    val digest = MessageDigest.getInstance("SHA-256")
    val row = ByteBuffer.allocate(3 * Long.SIZE_BYTES)
    val ordered = triples.sortedWith(compareBy({ it[0] }, { it[1] }, { it[2] }))
    for (triple in ordered) {
        row.clear()
        row.putLong(triple[0]).putLong(triple[1]).putLong(triple[2])
        digest.update(row.array())
    }
    return digest.digest().map(Byte::toInt).toIntArray()
}
