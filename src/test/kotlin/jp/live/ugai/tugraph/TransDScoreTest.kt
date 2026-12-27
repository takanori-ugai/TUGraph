package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.demo.loadTransECheckpoint
import jp.live.ugai.tugraph.demo.saveTransECheckpoint
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import kotlin.math.sqrt

class TransDScoreTest {
    @Test
    fun restoresTransEWeightsWithIdentityProjection(
        @TempDir directory: Path,
    ) {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val source = TransE(2, 1, 2)
            val block = TransD(2, 1, 2)
            val shape = Shape(1, 3)
            source.initialize(manager, DataType.FLOAT32, shape)
            block.initialize(manager, DataType.FLOAT32, shape)
            source.getEntities().set(floatArrayOf(0.2f, 0.3f, 0.5f, 0.6f))
            source.getEdges().set(floatArrayOf(0.1f, 0.4f))
            val checkpoint = directory.resolve("transe.params")
            val triples = listOf(longArrayOf(0, 0, 1), longArrayOf(1, 0, 1))
            saveTransECheckpoint(source, checkpoint, triples)

            loadTransECheckpoint(manager, block, checkpoint, triples.reversed())

            assertArrayEquals(
                source.getEntities().toFloatArray(),
                block.parameters
                    .get("entities")
                    .array
                    .toFloatArray(),
                0f,
            )
            assertArrayEquals(
                source.getEdges().toFloatArray(),
                block.parameters
                    .get("relations")
                    .array
                    .toFloatArray(),
                0f,
            )
            assertArrayEquals(
                FloatArray(2),
                block.parameters
                    .get("relationProjection")
                    .array
                    .toFloatArray(),
                0f,
            )
            val incompatible = TransD(2, 1, 3)
            incompatible.initialize(manager, DataType.FLOAT32, shape)
            assertThrows(IllegalArgumentException::class.java) { loadTransECheckpoint(manager, incompatible, checkpoint, triples) }
        }
    }

    @Test
    fun boundsOriginalAndProjectedVectorsWithDifferentDimensions() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransD(2, 1, dimension = 1, relationDimension = 2)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(3f, 0f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0f, 3f))
            block.parameters
                .get("entityProjection")
                .array
                .set(floatArrayOf(1f, 0f))
            block.parameters
                .get("relationProjection")
                .array
                .set(floatArrayOf(0f, 2f))
            block.forward(ParameterStore(manager, false), NDList(input), false).use { scores ->
                assertEquals(2f + 4f / sqrt(5f), scores.head().getFloat(0), 1e-5f)
            }
        }
    }

    @Test
    fun keepsShortVectorsAndTruncatesOnlyTheIdentityTerm() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransD(2, 1, dimension = 2, relationDimension = 1)
            val input = manager.create(longArrayOf(0, 0, 1))
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(0.3f, 0.4f, 0f, 0f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0.1f))
            block.parameters
                .get("entityProjection")
                .array
                .set(floatArrayOf(0f, 1f, 0f, 0f))
            block.parameters
                .get("relationProjection")
                .array
                .set(floatArrayOf(0.5f))
            block.forward(ParameterStore(manager, false), NDList(input), false).use { scores ->
                assertEquals(0.36f, scores.head().getFloat(0), 1e-5f)
            }
        }
    }

    @Test
    fun rejectsColumnOrientedTriplesBeforeScoring() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransD(2, 1, 2)
            val malformed = manager.zeros(Shape(3, 2), DataType.INT64)
            block.initialize(manager, DataType.FLOAT32, Shape(2, 3))
            assertThrows(IllegalArgumentException::class.java) {
                block.getOutputShapes(arrayOf(malformed.shape))
            }
            assertThrows(IllegalArgumentException::class.java) {
                block.forward(ParameterStore(manager, false), NDList(malformed), false)
            }
        }
    }
}
