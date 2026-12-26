package jp.live.ugai.tugraph.kgap

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.RandomAccessFile
import java.nio.file.Path

class KGaPWeightsTest {
    @Test
    fun loadsValuesAcrossBfloat16ChunkBoundary(
        @TempDir directory: Path,
    ) {
        val boundary = 1_048_576L
        val count = boundary + 2
        val payloadSize = count * Short.SIZE_BYTES
        val header =
            """{"weight":{"dtype":"BF16","shape":[2,${count / 2}],"data_offsets":[0,$payloadSize]}}"""
                .encodeToByteArray()

        RandomAccessFile(directory.resolve("model.safetensors").toFile(), "rw").use { file ->
            file.writeLong(java.lang.Long.reverseBytes(header.size.toLong()))
            file.write(header)
            val start = file.filePointer
            file.setLength(start + payloadSize)
            for ((index, value) in listOf(0L to 0x3f80, boundary - 1 to 0xc000, boundary to 0x4040, count - 1 to 0x4080)) {
                file.seek(start + index * Short.SIZE_BYTES)
                file.writeShort(
                    java.lang.Short
                        .reverseBytes(value.toShort())
                        .toInt(),
                )
            }
        }

        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val weights = KGaPWeights(manager, directory)["weight"]
            assertEquals(Shape(2, count / 2), weights.shape)
            val values = weights.toFloatArray()
            assertEquals(1f, values.first())
            assertEquals(-2f, values[boundary.toInt() - 1])
            assertEquals(3f, values[boundary.toInt()])
            assertEquals(4f, values.last())
        }
    }
}
