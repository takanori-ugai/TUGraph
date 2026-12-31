package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransE
import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

private const val TEACHER_MAGIC = 0x584b4554
private const val TEACHER_VERSION = 1

internal fun loadModelInput(
    manager: NDManager,
    options: EmbeddingRunOptions,
    data: EmbeddingDataset,
    block: Block,
): Boolean {
    val path = options.modelInput ?: return false
    loadTeacherCheckpoint(manager, path, options.model.lowercase(), data, block)
    println("Loaded model from $path")
    return true
}

internal fun saveModelOutput(
    options: EmbeddingRunOptions,
    data: EmbeddingDataset,
    block: Block,
) {
    val path = options.modelOutput ?: return
    if (block is TransE && options.model.equals("transe", ignoreCase = true)) {
        saveTransECheckpoint(block, path, data.train.inputList)
    } else {
        writeEmbeddingCheckpoint(path, options.model.lowercase(), data, block::saveParameters)
    }
}

internal fun saveTeacherCheckpoint(
    path: Path,
    model: String,
    data: EmbeddingDataset,
    block: Block,
) = writeEmbeddingCheckpoint(path, model, data, block::saveParameters)

internal fun writeEmbeddingCheckpoint(
    path: Path,
    model: String,
    data: EmbeddingDataset,
    saveParameters: (DataOutputStream) -> Unit,
) {
    val destination = path.toAbsolutePath()
    Files.createDirectories(destination.parent)
    val temporary = Files.createTempFile(destination.parent, ".embedding-", ".params")
    try {
        DataOutputStream(Files.newOutputStream(temporary).buffered()).use { output ->
            output.writeInt(TEACHER_MAGIC)
            output.writeInt(TEACHER_VERSION)
            output.writeUTF(model)
            output.writeLong(data.numEntities)
            output.writeLong(data.numRelations)
            trainingFingerprint(data.train.inputList).forEach(output::writeByte)
            saveParameters(output)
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

internal fun loadTeacherCheckpoint(
    manager: NDManager,
    path: Path,
    model: String,
    data: EmbeddingDataset,
    block: Block,
) {
    DataInputStream(BufferedInputStream(Files.newInputStream(path))).use { input ->
        val magic = input.readInt()
        if (magic != TEACHER_MAGIC) {
            require(model == "transe" && block is TransE) { "Expected a TUGraph model checkpoint." }
            block.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            withTransECheckpoint(manager, path, data.train.inputList) { entities, relations ->
                require(entities.shape == block.getEntities().shape && relations.shape == block.getEdges().shape) {
                    "The TransE checkpoint vocabulary or embedding shape differs from this run."
                }
                entities.copyTo(block.getEntities())
                relations.copyTo(block.getEdges())
            }
            return
        }
        readEmbeddingHeader(input, model, data)
        block.loadParameters(manager, input)
    }
}

internal fun isEmbeddingCheckpoint(path: Path): Boolean =
    DataInputStream(Files.newInputStream(path).buffered()).use { it.readInt() == TEACHER_MAGIC }

internal fun readEmbeddingCheckpoint(
    path: Path,
    model: String,
    data: EmbeddingDataset,
    loadParameters: (DataInputStream) -> Unit,
) {
    DataInputStream(Files.newInputStream(path).buffered()).use { input ->
        require(input.readInt() == TEACHER_MAGIC) { "Expected a TUGraph model checkpoint." }
        readEmbeddingHeader(input, model, data)
        loadParameters(input)
    }
}

private fun readEmbeddingHeader(
    input: DataInputStream,
    model: String,
    data: EmbeddingDataset,
) {
    require(input.readInt() == TEACHER_VERSION) { "Unsupported model checkpoint version." }
    val storedModel = input.readUTF()
    val checkpointModel =
        when (storedModel) {
            "fast-transe" -> "transe"
            "fast-rescal" -> "rescal"
            "fast-lineare" -> "lineare"
            else -> storedModel
        }
    require(checkpointModel == model) {
        "The model checkpoint does not match --model $model."
    }
    val entities = input.readLong()
    val relations = input.readLong()
    require(entities == data.numEntities && relations == data.numRelations) {
        "The model checkpoint vocabulary differs from this run."
    }
    val expected = trainingFingerprint(data.train.inputList)
    val fingerprint = IntArray(expected.size) { input.readByte().toInt() }
    require(fingerprint.contentEquals(expected)) {
        "The model checkpoint was exported from a different training split or ID mapping."
    }
}
