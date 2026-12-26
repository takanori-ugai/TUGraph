package jp.live.ugai.tugraph.kgap

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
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

internal class KGaPWeights(
    manager: NDManager,
    directory: Path,
) {
    private val tensors = mutableMapOf<String, NDArray>()

    init {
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
        for (shard in shards) {
            val path = directory.resolve(shard).normalize()
            require(path.parent == directory.normalize()) { "Invalid safetensors shard path: $shard" }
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
                    val bytes =
                        channel
                            .map(FileChannel.MapMode.READ_ONLY, 8 + headerSize + start, end - start)
                            .order(ByteOrder.LITTLE_ENDIAN)
                    val values =
                        when (dtype) {
                            "F32" -> {
                                bytes.asFloatBuffer()
                            }

                            else -> {
                                val floats = manager.allocateDirect(Math.toIntExact(Math.multiplyExact(shape.size(), 4L))).asFloatBuffer()
                                while (bytes.hasRemaining()) {
                                    val bits = bytes.short
                                    floats.put(if (dtype == "BF16") Float.fromBits(bits.toInt() shl 16) else Float16Utils.halfToFloat(bits))
                                }
                                floats.flip()
                            }
                        }
                    require(name !in tensors) { "Duplicate safetensors weight $name" }
                    tensors[name] = manager.create(values, shape)
                }
            }
        }
    }

    fun useIn(scope: NDManager) {
        scope.tempAttachAll(*tensors.values.toTypedArray())
    }

    operator fun get(name: String): NDArray = tensors[name] ?: tensors["bert.$name"] ?: error("Missing weight $name")

    fun optional(name: String): NDArray? = tensors[name]

    private fun channelRead(
        channel: FileChannel,
        buffer: ByteBuffer,
    ) {
        while (buffer.hasRemaining()) {
            require(channel.read(buffer) >= 0) { "Truncated safetensors file" }
        }
    }
}
