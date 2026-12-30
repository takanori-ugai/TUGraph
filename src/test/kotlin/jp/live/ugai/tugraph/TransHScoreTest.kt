package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.sqrt

class TransHScoreTest {
    @Test
    fun matchesHandCalculatedScore() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransH(2, 1, 2)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(1f, 2f, 3f, 4f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0f, -1f))
            block.parameters
                .get("normals")
                .array
                .set(floatArrayOf(1f, 0f))
            val score = block.forward(ParameterStore(manager, false), NDList(input), false).singletonOrThrow()
            assertEquals(3f, score.getFloat(0), 1e-5f)
        }
    }

    @Test
    fun removesTheNormalComponentFromEachEntity() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransH(2, 1, 2)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("normals")
                .array
                .set(floatArrayOf(1f / sqrt(2f), 1f / sqrt(2f)))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(1f, 1f))
            val entities = block.parameters.get("entities").array
            val store = ParameterStore(manager, false)

            fun score() = block.forward(store, NDList(input), false).use { it.singletonOrThrow().getFloat() }

            entities.set(floatArrayOf(3f, 1f, 1f, 3f))
            val original = score()
            assertEquals(4f, original, 1e-5f)
            entities.set(floatArrayOf(6f, 4f, 1f, 3f))
            assertEquals(original, score(), 1e-5f)
            entities.set(floatArrayOf(3f, 1f, -2f, 0f))
            assertEquals(original, score(), 1e-5f)
        }
    }

    @Test
    fun rejectsOneDimensionalHyperplanes() {
        assertThrows(IllegalArgumentException::class.java) { TransH(2, 1, 1) }
    }

    @Test
    fun penalizesOutOfBallEntitiesAndNonOrthogonalTranslations() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = TransH(2, 1, 2, constraintWeight = 1f, orthogonalityTolerance = 0f)
            val input = manager.create(longArrayOf(0, 0, 1)).reshape(1, 3)
            block.initialize(manager, DataType.FLOAT32, input.shape)
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(2f, 0f, 0f, 1f))
            block.parameters
                .get("normals")
                .array
                .set(floatArrayOf(2f, 0f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(1f, 1f))
            block.trainingPenalty().use { assertEquals(3.5f, it.getFloat(), 1e-5f) }
            assertTrue(block.useBernoulliSampling)
        }
    }
}
