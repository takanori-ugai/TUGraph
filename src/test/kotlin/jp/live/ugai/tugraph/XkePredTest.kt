package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.xke.XkePredOptions
import jp.live.ugai.tugraph.xke.XkeTriple
import jp.live.ugai.tugraph.xke.predictXkeGraph
import jp.live.ugai.tugraph.xke.xkeNeighbors
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class XkePredTest {
    @Test
    fun findsEuclideanNeighborsIncludingTheOriginalEntity() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val embeddings = manager.create(floatArrayOf(0f, 0f, 1f, 0f, 4f, 0f), Shape(3, 2))
            val neighbors = xkeNeighbors(manager, embeddings, 2)
            assertArrayEquals(longArrayOf(0, 1), neighbors[0])
            assertArrayEquals(longArrayOf(1, 0), neighbors[1])
            assertArrayEquals(longArrayOf(2, 1), neighbors[2])
        }
    }

    @Test
    fun graphContainsOnlyUniqueCandidatesAcceptedByTheTeacher() {
        val seed = XkeTriple(0, 4, 1)
        val same = XkeTriple(0, 4, 0)
        val graph =
            predictXkeGraph(listOf(seed, XkeTriple(1, 4, 0)), 2, { longArrayOf(0, 1) }, XkePredOptions(2, 1)) { batch ->
                assertEquals(1, batch.size)
                booleanArrayOf(batch.single() == same)
            }
        assertEquals(4L, graph.candidates)
        assertEquals(listOf(same), graph.edges)
    }
}
