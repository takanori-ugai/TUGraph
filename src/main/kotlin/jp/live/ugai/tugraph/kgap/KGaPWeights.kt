package jp.live.ugai.tugraph.kgap

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.util.Float16Utils
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path

internal fun kgapJson(path: Path): JsonObject = Files.newBufferedReader(path).use { JsonParser.parseReader(it).asJsonObject }

internal fun kgapWeightShards(directory: Path): List<Path> {
    val index = directory.resolve("model.safetensors.index.json")
    val shards =
        if (Files.exists(index)) {
            kgapJson(index)
                .getAsJsonObject("weight_map")
                .entrySet()
                .map { it.value.asString }
                .distinct()
        } else {
            listOf("model.safetensors")
        }
    return shards.map { shard ->
        val path = directory.resolve(shard).normalize()
        require(path.parent == directory.normalize()) { "Invalid safetensors shard path: $shard" }
        path
    }
}

internal class KGaPWeights(
    manager: NDManager,
    directory: Path,
) {
    private val tensors = mutableMapOf<String, NDArray>()

    init {
        val reader = TensorReader(manager)
        for (path in kgapWeightShards(directory)) {
            FileChannel.open(path).use { channel ->
                val size = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
                channelRead(channel, size)
                val headerSize = size.flip().long
                require(headerSize in 2L..100_000_000L && headerSize <= channel.size() - 8) {
                    "Invalid safetensors header size in $path"
                }
                val header = ByteBuffer.allocate(headerSize.toInt())
                channelRead(channel, header)
                for ((name, info) in JsonParser.parseString(String(header.array(), Charsets.UTF_8)).asJsonObject.entrySet()) {
                    if (name == "__metadata__" || name.startsWith("pooler.") || name.startsWith("bert.pooler.")) continue
                    val tensor = info.asJsonObject
                    val shape = Shape(*tensor.getAsJsonArray("shape").map { it.asLong }.toLongArray())
                    val offsets = tensor.getAsJsonArray("data_offsets")
                    val start = offsets[0].asLong
                    val end = offsets[1].asLong
                    val dtype = tensor.get("dtype").asString
                    val elementBytes =
                        when (dtype) {
                            "F32" -> 4
                            "BF16", "F16" -> 2
                            else -> error("Unsupported weight dtype $dtype for $name")
                        }
                    require(
                        start >= 0 && end > start && end <= channel.size() - 8 - headerSize &&
                            end - start == Math.multiplyExact(shape.size(), elementBytes.toLong()),
                    ) {
                        "Invalid safetensors offsets for $name"
                    }
                    require(name !in tensors) { "Duplicate safetensors weight $name" }
                    channel.position(8 + headerSize + start)
                    tensors[name] = reader.read(channel, shape, dtype, elementBytes)
                }
            }
        }
    }

    fun useIn(scope: NDManager) {
        scope.tempAttachAll(*tensors.values.toTypedArray())
    }

    operator fun get(name: String): NDArray = tensors[name] ?: tensors["bert.$name"] ?: error("Missing weight $name")

    fun optional(name: String): NDArray? = tensors[name]

    private class TensorReader(
        private val manager: NDManager,
    ) {
        private val capacity = 1_048_576
        private val bytes = ByteBuffer.allocateDirect(capacity * Float.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        private val converted = manager.allocateDirect(capacity * Float.SIZE_BYTES).asFloatBuffer()

        fun read(
            channel: FileChannel,
            shape: Shape,
            dtype: String,
            elementBytes: Int,
        ): NDArray {
            val count = shape.size()
            return manager.create(Shape(count), DataType.FLOAT32).use { result ->
                var offset = 0L
                while (offset < count) {
                    val length = minOf(count - offset, capacity.toLong()).toInt()
                    bytes.clear().limit(length * elementBytes)
                    channelRead(channel, bytes)
                    bytes.flip()
                    val values =
                        if (dtype == "F32") {
                            bytes.asFloatBuffer()
                        } else {
                            converted.clear()
                            repeat(length) {
                                val bits = bytes.short
                                converted.put(if (dtype == "BF16") Float.fromBits(bits.toInt() shl 16) else Float16Utils.halfToFloat(bits))
                            }
                            converted.flip()
                        }
                    val end = offset + length
                    manager.create(values, Shape(length.toLong())).use { chunk ->
                        result.set(NDIndex().addSliceDim(offset, end), chunk)
                    }
                    offset = end
                }
                result.reshape(shape)
            }
        }
    }
}

private fun channelRead(
    channel: FileChannel,
    buffer: ByteBuffer,
) {
    while (buffer.hasRemaining()) {
        require(channel.read(buffer) >= 0) { "Truncated safetensors file" }
    }
}
