package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.train.NegativeSampler
import jp.live.ugai.tugraph.train.TripleKey
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class NegativeSamplerRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val known =
                setOf(
                    TripleKey(0, 0, 0),
                    TripleKey(0, 0, 1),
                    TripleKey(1, 0, 0),
                    TripleKey(1, 0, 1),
                    TripleKey(0, 1, 0),
                )
            val sampler = NegativeSampler(2, emptyMap(), known)
            assertFalse(sampler.hasNegative(longArrayOf(0, 0, 0)))
            assertTrue(sampler.hasNegative(longArrayOf(0, 1, 0)))
            val input = manager.create(longArrayOf(0, 1, 0), Shape(1, 3))
            sampler.sample(manager, input, 100, false).use { negatives ->
                for (row in negatives.toLongArray().asList().chunked(3)) {
                    assertFalse(TripleKey(row[0], row[1], row[2]) in known)
                }
            }
        }
    }
}
