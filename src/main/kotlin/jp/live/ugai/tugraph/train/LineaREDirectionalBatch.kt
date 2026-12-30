package jp.live.ugai.tugraph.train

import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.TRIPLE

/** One column for the fixed endpoint, and one positive column plus negatives for the corrupted endpoint. */
internal class LineaREDirectionalBatch private constructor(
    private val relations: LongArray,
    private val fixed: LongArray,
    private val candidates: LongArray,
    private val corruptHead: Boolean,
    private val columns: Int,
) {
    fun inputs(manager: NDManager): NDList {
        val relationIds = manager.create(relations)
        val fixedIds = manager.create(fixed, Shape(relations.size.toLong(), 1))
        val candidateIds = manager.create(candidates, Shape(relations.size.toLong(), columns.toLong()))
        return if (corruptHead) NDList(relationIds, candidateIds, fixedIds) else NDList(relationIds, fixedIds, candidateIds)
    }

    companion object {
        fun pack(
            positives: LongArray,
            negatives: LongArray,
            numNegatives: Int,
        ): LineaREDirectionalBatch? {
            val arity = TRIPLE.toInt()
            val rows = positives.size / arity
            val corruptHead = negatives[0] != positives[0]
            val changed = if (corruptHead) 0 else 2
            val unchanged = if (corruptHead) 2 else 0
            val columns = Math.addExact(numNegatives, 1)
            val relations = LongArray(rows)
            val fixed = LongArray(rows)
            val candidates = LongArray(Math.multiplyExact(rows, columns))
            for (row in 0 until rows) {
                val positive = row * arity
                relations[row] = positives[positive + 1]
                fixed[row] = positives[positive + unchanged]
                candidates[row * columns] = positives[positive + changed]
                for (column in 0 until numNegatives) {
                    val negative = (row * numNegatives + column) * arity
                    if (negatives[negative + unchanged] != fixed[row] || negatives[negative + 1] != relations[row]) return null
                    candidates[row * columns + column + 1] = negatives[negative + changed]
                }
            }
            return LineaREDirectionalBatch(relations, fixed, candidates, corruptHead, columns)
        }
    }
}
