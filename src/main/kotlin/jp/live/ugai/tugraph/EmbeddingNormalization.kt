package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType

/** Normalize rows, preserving zero rows and using FP32 arithmetic for low-precision embeddings. */
internal fun normalizeEmbeddingRows(embedding: NDArray) {
    if (embedding.dataType == DataType.FLOAT16 || embedding.dataType == DataType.BFLOAT16) {
        embedding.toType(DataType.FLOAT32, false).use { work ->
            normalizeEmbeddingRows(work)
            work.toType(embedding.dataType, false).use { embedding.set(NDIndex(":"), it) }
        }
        return
    }
    embedding.norm(intArrayOf(1), true).use { norm ->
        norm.maximum(1.0e-12f).use { safe ->
            embedding.divi(safe)
        }
    }
}

/** Projects rows onto the unit L2 ball, preserving the gradient through the projection. */
internal fun clipEmbeddingRows(embedding: NDArray): NDArray {
    if (embedding.dataType == DataType.FLOAT16 || embedding.dataType == DataType.BFLOAT16) {
        return embedding.toType(DataType.FLOAT32, false).use { work ->
            clipEmbeddingRows(work).use { it.toType(embedding.dataType, false) }
        }
    }
    return embedding.norm(intArrayOf(1), true).use { norm ->
        norm.maximum(1f).use { divisor -> embedding.div(divisor) }
    }
}

/** L2-normalizes rows for differentiable relation projection. */
internal fun unitEmbeddingRows(
    embedding: NDArray,
    axes: IntArray,
): NDArray =
    embedding.norm(axes, true).use { norm ->
        norm.maximum(1e-12f).use { divisor -> embedding.div(divisor) }
    }
