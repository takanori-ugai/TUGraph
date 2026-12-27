package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import jp.live.ugai.tugraph.TransD
import jp.live.ugai.tugraph.TransE
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

internal fun saveTransECheckpoint(
    block: TransE,
    path: Path,
) {
    val destination = path.toAbsolutePath()
    Files.createDirectories(destination.parent)
    val temporary = Files.createTempFile(destination.parent, ".transe-", ".params")
    try {
        Files.newOutputStream(temporary).use { NDList(block.getEntities(), block.getEdges()).encode(it) }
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
) {
    manager.newSubManager().use { scope ->
        Files.newInputStream(path).use { stream ->
            NDList.decode(scope, stream).use { weights ->
                require(weights.size == 2) { "Expected a TransE checkpoint with entity and relation tables." }
                block.initializeFromTransE(weights[0], weights[1])
            }
        }
    }
}
