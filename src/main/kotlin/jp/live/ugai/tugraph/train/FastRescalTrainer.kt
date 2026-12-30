package jp.live.ugai.tugraph.train

import jp.live.ugai.tugraph.demo.FastRescalRunOptions
import kotlin.math.sqrt
import kotlin.random.Random

/** Pairwise RESCAL SGD on batch snapshots, with sparse relation updates. */
internal class FastRescalTrainer(
    triples: List<TripleKey>,
    entityCount: Int,
    relationCount: Int,
    private val options: FastRescalRunOptions,
    seed: Int,
) {
    private val width = options.dimension
    private val matrixSize = Math.multiplyExact(width, width)
    private val random = Random(seed)
    private val bound = sqrt(3f / width)
    val entities =
        initialize(entityCount, width).also { table ->
            for (offset in table.indices step width) clipFastTransXRow(table, offset, width)
        }
    val relations = initialize(relationCount, matrixSize)
    private val readEntities = entities.copyOf()
    private val readRelations = relations.copyOf()
    private val updatedRelations = BooleanArray(relationCount)
    private val batches = FastTransXBatchLoop(triples, entityCount, options.threads, options.batchesPerEpoch, seed, "Fast RESCAL")

    private fun initialize(
        rows: Int,
        columns: Int,
    ): FloatArray = FloatArray(Math.multiplyExact(rows, columns)) { (random.nextFloat() * 2f - 1f) * bound }

    fun train(epochs: Int) {
        batches.train(epochs, Math.multiplyExact(2, width), ::lossFor, ::update) {
            entities.copyInto(readEntities)
            for (relation in updatedRelations.indices) {
                if (updatedRelations[relation]) {
                    val start = relation * matrixSize
                    relations.copyInto(readRelations, start, start, start + matrixSize)
                    updatedRelations[relation] = false
                }
            }
        }
        check(entities.all(Float::isFinite) && relations.all(Float::isFinite)) { "Non-finite Fast RESCAL parameters." }
    }

    private fun lossFor(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
        scratch: FloatArray,
    ): Float {
        val corruptHead = head != negativeHead
        val fixed = (if (corruptHead) tail else head) * width
        val positive = (if (corruptHead) head else tail) * width
        val negative = (if (corruptHead) negativeHead else negativeTail) * width
        val matrix = relation * matrixSize

        // The same query vector scores both candidates.
        multiply(matrix, fixed, transpose = !corruptHead, scratch)
        var positiveScore = 0f
        var negativeScore = 0f
        for (i in 0 until width) {
            positiveScore += scratch[i] * readEntities[positive + i]
            negativeScore += scratch[i] * readEntities[negative + i]
        }
        val loss = options.margin - (positiveScore - negativeScore)
        if (loss > 0f) {
            // Gradient for the fixed entity is the opposite matrix product with the candidate difference.
            for (i in 0 until width) scratch[width + i] = 0f
            for (row in 0 until width) {
                val start = matrix + row * width
                if (corruptHead) {
                    val delta = readEntities[positive + row] - readEntities[negative + row]
                    for (column in 0 until width) scratch[width + column] += readRelations[start + column] * delta
                } else {
                    var delta = 0f
                    for (column in 0 until width) {
                        delta += readRelations[start + column] * (readEntities[positive + column] - readEntities[negative + column])
                    }
                    scratch[width + row] = delta
                }
            }
        }
        return loss
    }

    private fun multiply(
        matrix: Int,
        vector: Int,
        transpose: Boolean,
        scratch: FloatArray,
    ) {
        if (transpose) {
            scratch.fill(0f, 0, width)
            for (row in 0 until width) {
                val start = matrix + row * width
                val value = readEntities[vector + row]
                for (column in 0 until width) scratch[column] += readRelations[start + column] * value
            }
        } else {
            for (row in 0 until width) {
                val start = matrix + row * width
                var value = 0f
                for (column in 0 until width) value += readRelations[start + column] * readEntities[vector + column]
                scratch[row] = value
            }
        }
    }

    private fun update(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
        scratch: FloatArray,
        loss: Float,
    ) {
        if (loss <= 0f) return
        val corruptHead = head != negativeHead
        val fixed = (if (corruptHead) tail else head) * width
        val positive = (if (corruptHead) head else tail) * width
        val negative = (if (corruptHead) negativeHead else negativeTail) * width
        val rate = options.learningRate
        val matrix = relation * matrixSize

        // Use snapshot values even when the fixed entity is also a candidate.
        for (row in 0 until width) {
            val start = matrix + row * width
            if (corruptHead) {
                val step = rate * (readEntities[positive + row] - readEntities[negative + row])
                for (column in 0 until width) relations[start + column] += step * readEntities[fixed + column]
            } else {
                val step = rate * readEntities[fixed + row]
                for (column in 0 until width) {
                    relations[start + column] += step * (readEntities[positive + column] - readEntities[negative + column])
                }
            }
        }
        updatedRelations[relation] = true
        for (i in 0 until width) {
            val step = rate * scratch[i]
            entities[positive + i] += step
            entities[negative + i] -= step
            entities[fixed + i] += rate * scratch[width + i]
        }
        clipFastTransXRow(entities, positive, width)
        clipFastTransXRow(entities, negative, width)
        clipFastTransXRow(entities, fixed, width)
    }
}
