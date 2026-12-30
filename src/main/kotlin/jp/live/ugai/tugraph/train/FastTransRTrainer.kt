package jp.live.ugai.tugraph.train

import jp.live.ugai.tugraph.demo.FastTransRRunOptions
import kotlin.math.abs

/** Fast-TransX TransR SGD with frozen reads for each batch and shared, synchronized writes. */
internal class FastTransRTrainer(
    triples: List<TripleKey>,
    private val entityCount: Int,
    relationCount: Int,
    private val settings: FastTransRRunOptions,
    private val seed: Int,
    warmStart: Pair<FloatArray, FloatArray>? = null,
) {
    private val width = settings.dimension
    private val relationWidth = settings.relationDimension
    private val matrixSize = Math.multiplyExact(width, relationWidth)
    private val initialization = java.util.Random(seed.toLong())
    val relations = warmStart?.second?.copyOf() ?: truncatedNormalTable(initialization, relationCount, relationWidth)
    val entities =
        (warmStart?.first?.copyOf() ?: truncatedNormalTable(initialization, entityCount, width)).also {
            for (offset in it.indices step width) clipFastTransXRow(it, offset, width)
        }
    val matrices =
        if (warmStart == null) {
            truncatedNormalTable(initialization, Math.multiplyExact(relationCount, relationWidth), width)
        } else {
            FloatArray(Math.multiplyExact(relationCount, matrixSize)).also {
                for (offset in it.indices step matrixSize) {
                    for (i in 0 until minOf(width, relationWidth)) it[offset + i * width + i] = 1f
                }
            }
        }
    private val readEntities = entities.copyOf()
    private val readRelations = relations.copyOf()
    private val readMatrices = matrices.copyOf()
    private val batches = FastTransXBatchLoop(triples, entityCount, settings.threads, settings.batchesPerEpoch, seed, "Fast TransR")

    fun train(epochs: Int) {
        batches.train(epochs, Math.multiplyExact(4, relationWidth), ::lossFor, ::update) {
            entities.copyInto(readEntities)
            relations.copyInto(readRelations)
            matrices.copyInto(readMatrices)
        }
        check(entities.all(Float::isFinite) && relations.all(Float::isFinite) && matrices.all(Float::isFinite)) {
            "Non-finite Fast TransR parameters."
        }
    }

    private fun lossFor(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
        projections: FloatArray,
    ): Float {
        val positive = distance(head, tail, relation, projections, 0)
        val negative = distance(negativeHead, negativeTail, relation, projections, 2 * relationWidth)
        return settings.margin + positive - negative
    }

    private fun update(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
        projections: FloatArray,
        loss: Float,
    ) {
        val replacement = if (head != negativeHead) negativeHead else negativeTail
        if (loss > 0f) {
            gradient(head, tail, relation, projections, 0, settings.learningRate)
            gradient(negativeHead, negativeTail, relation, projections, 2 * relationWidth, -settings.learningRate)
        }
        clipFastTransXRow(relations, relation * relationWidth, relationWidth)
        clipFastTransXRow(entities, head * width, width)
        clipFastTransXRow(entities, tail * width, width)
        clipFastTransXRow(entities, replacement * width, width)
        constrainProjection(head, relation)
        constrainProjection(tail, relation)
        constrainProjection(replacement, relation)
    }

    private fun distance(
        head: Int,
        tail: Int,
        relation: Int,
        projections: FloatArray,
        offset: Int,
    ): Float {
        var score = 0f
        for (i in 0 until relationWidth) {
            val matrix = relation * matrixSize + i * width
            var h = 0f
            var t = 0f
            for (j in 0 until width) {
                val coefficient = readMatrices[matrix + j]
                h += coefficient * readEntities[head * width + j]
                t += coefficient * readEntities[tail * width + j]
            }
            projections[offset + i] = h
            projections[offset + relationWidth + i] = t
            score += abs(h + readRelations[relation * relationWidth + i] - t)
        }
        return score
    }

    private fun gradient(
        head: Int,
        tail: Int,
        relation: Int,
        projections: FloatArray,
        offset: Int,
        rate: Float,
    ) {
        for (i in 0 until relationWidth) {
            val rel = relation * relationWidth + i
            val matrix = relation * matrixSize + i * width
            val residual = projections[offset + relationWidth + i] - projections[offset + i] - readRelations[rel]
            val step = if (residual > 0f) rate else -rate
            for (j in 0 until width) {
                val h = head * width + j
                val t = tail * width + j
                matrices[matrix + j] += step * (readEntities[h] - readEntities[t])
                entities[h] += step * readMatrices[matrix + j]
                entities[t] -= step * readMatrices[matrix + j]
            }
            relations[rel] += step
        }
    }

    private fun constrainProjection(
        entity: Int,
        relation: Int,
    ) {
        val vector = entity * width
        val matrix = relation * matrixSize
        var normSquared = 0f
        for (i in 0 until relationWidth) {
            var projection = 0f
            for (j in 0 until width) projection += matrices[matrix + i * width + j] * entities[vector + j]
            normSquared += projection * projection
        }
        if (normSquared <= 1f) return
        for (i in 0 until relationWidth) {
            val row = matrix + i * width
            var derivative = 0f
            for (j in 0 until width) derivative += (matrices[row + j] * entities[vector + j]) * 2f
            val step = settings.learningRate * derivative
            for (j in 0 until width) {
                matrices[row + j] -= step * entities[vector + j]
                entities[vector + j] -= step * matrices[row + j]
            }
        }
    }
}
