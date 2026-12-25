package jp.live.ugai.tugraph

import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test

class UnequalOutputShapeRegressionTest {
    @Test
    fun regression() {
        val models =
            listOf(
                TransE(3, 1, 2),
                TransR(3, 1, 2),
                ComplEx(3, 1, 2),
                DistMult(3, 1, 2),
                RotatE(3, 1, 2),
                QuatE(3, 1, 2),
                HyperComplEx(3, 1, 2),
            )
        for (model in models) {
            assertArrayEquals(arrayOf(Shape(2), Shape(6)), model.getOutputShapes(arrayOf(Shape(2, 3), Shape(6, 3))))
        }
    }
}
