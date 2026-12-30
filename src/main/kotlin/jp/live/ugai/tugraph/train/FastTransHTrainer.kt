package jp.live.ugai.tugraph.train

import jp.live.ugai.tugraph.demo.FastTransHRunOptions
import kotlin.math.abs
import kotlin.math.sqrt

/** Fast-TransX TransH SGD with fixed batch weights and unit hyperplane normals. */
internal class FastTransHTrainer(
    triples: List<TripleKey>,
    entityCount: Int,
    relationCount: Int,
    private val settings: FastTransHRunOptions,
    seed: Int,
) {
    private val width = settings.dimension
    private val rate = settings.learningRate
    private val initialization = java.util.Random(seed.toLong())
    val relations = truncatedNormalTable(initialization, relationCount, width)
    val entities =
        truncatedNormalTable(initialization, entityCount, width).also {
            for (offset in it.indices step width) clipFastTransXRow(it, offset, width)
        }
    val normals =
        truncatedNormalTable(initialization, relationCount, width, bound = 1.0).also {
            for (offset in it.indices step width) normalize(it, offset)
        }
    private val readRelations = relations.copyOf()
    private val readEntities = entities.copyOf()
    private val readNormals = normals.copyOf()
    private val batches = FastTransXBatchLoop(triples, entityCount, settings.threads, settings.batchesPerEpoch, seed, "Fast TransH")
    private val dotOffset = Math.multiplyExact(2, width)

    fun train(epochs: Int) {
        batches.train(epochs, Math.addExact(dotOffset, 4), ::lossFor, ::update) {
            relations.copyInto(readRelations)
            entities.copyInto(readEntities)
            normals.copyInto(readNormals)
        }
        check(listOf(entities, relations, normals).all { it.all(Float::isFinite) }) { "Non-finite Fast TransH parameters." }
    }

    private fun lossFor(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
        scratch: FloatArray,
    ): Float {
        val positive = distance(head * width, tail * width, relation * width, scratch, 0, dotOffset)
        val negative = distance(negativeHead * width, negativeTail * width, relation * width, scratch, width, dotOffset + 2)
        return settings.margin + positive - negative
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
        val replacement = if (head != negativeHead) negativeHead else negativeTail
        val relationOffset = relation * width
        if (loss > 0f) {
            gradient(head * width, tail * width, relationOffset, scratch, 0, dotOffset, rate)
            gradient(negativeHead * width, negativeTail * width, relationOffset, scratch, width, dotOffset + 2, -rate)
        }
        clipFastTransXRow(entities, head * width, width)
        clipFastTransXRow(entities, tail * width, width)
        clipFastTransXRow(entities, replacement * width, width)
        clipFastTransXRow(relations, relationOffset, width)
        normalize(normals, relationOffset)
    }

    private fun distance(
        head: Int,
        tail: Int,
        relation: Int,
        scratch: FloatArray,
        offset: Int,
        dots: Int,
    ): Float {
        var headDot = 0f
        var tailDot = 0f
        for (i in 0 until width) {
            headDot += readNormals[relation + i] * readEntities[head + i]
            tailDot += readNormals[relation + i] * readEntities[tail + i]
        }
        scratch[dots] = headDot
        scratch[dots + 1] = tailDot
        var distance = 0f
        for (i in 0 until width) {
            val direction = readNormals[relation + i]
            val projectedHead = readEntities[head + i] - headDot * direction
            val projectedTail = readEntities[tail + i] - tailDot * direction
            val residual = projectedTail - projectedHead - readRelations[relation + i]
            scratch[offset + i] = residual
            distance += abs(residual)
        }
        return distance
    }

    private fun gradient(
        head: Int,
        tail: Int,
        relation: Int,
        scratch: FloatArray,
        offset: Int,
        dots: Int,
        rate: Float,
    ) {
        val headDot = scratch[dots]
        val tailDot = scratch[dots + 1]
        var signedNormal = 0f
        for (i in 0 until width) {
            val sign = if (scratch[offset + i] > 0f) 1f else -1f
            val step = rate * sign
            signedNormal += sign * readNormals[relation + i]
            relations[relation + i] += step
            entities[head + i] += step
            entities[tail + i] -= step
            normals[relation + i] -= step * headDot
            normals[relation + i] += step * tailDot
        }
        val correction = rate * signedNormal
        for (i in 0 until width) {
            normals[relation + i] -= correction * readEntities[head + i]
            normals[relation + i] += correction * readEntities[tail + i]
        }
    }

    private fun normalize(
        table: FloatArray,
        offset: Int,
    ) {
        var squared = 0f
        for (i in offset until offset + width) squared += table[i] * table[i]
        check(squared.isFinite() && squared > 0f) { "Fast TransH requires a finite, nonzero hyperplane normal." }
        val norm = sqrt(squared)
        for (i in offset until offset + width) table[i] /= norm
    }
}
