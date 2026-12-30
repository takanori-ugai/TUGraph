package jp.live.ugai.tugraph.train

import jp.live.ugai.tugraph.demo.FastTransDRunOptions
import kotlin.math.abs

/** Fast-TransX TransD with batch snapshots and rank-one dynamic projections. */
internal class FastTransDTrainer(
    triples: List<TripleKey>,
    entityCount: Int,
    relationCount: Int,
    private val settings: FastTransDRunOptions,
    seed: Int,
    warmStart: Pair<FloatArray, FloatArray>? = null,
) {
    private val width = settings.dimension
    private val relationWidth = settings.relationDimension
    private val overlap = minOf(width, relationWidth)
    private val rate = settings.learningRate
    private val initialization = java.util.Random(seed.toLong())
    val relations = warmStart?.second?.copyOf() ?: truncatedNormalTable(initialization, relationCount, relationWidth)
    val entities = warmStart?.first?.copyOf() ?: truncatedNormalTable(initialization, entityCount, width)
    val relationDirections =
        if (warmStart == null) {
            truncatedNormalTable(initialization, relationCount, relationWidth)
        } else {
            FloatArray(relations.size)
        }
    val entityDirections = truncatedNormalTable(initialization, entityCount, width)

    init {
        for (offset in entities.indices step width) {
            clipFastTransXRow(entities, offset, width)
            clipFastTransXRow(entityDirections, offset, width)
        }
        for (offset in relations.indices step relationWidth) {
            clipFastTransXRow(relationDirections, offset, relationWidth)
            if (warmStart != null) clipFastTransXRow(relations, offset, relationWidth)
        }
    }

    private val readEntities = entities.copyOf()
    private val readRelations = relations.copyOf()
    private val readEntityDirections = entityDirections.copyOf()
    private val readRelationDirections = relationDirections.copyOf()
    private val batches = FastTransXBatchLoop(triples, entityCount, settings.threads, settings.batchesPerEpoch, seed, "Fast TransD")
    private val dotOffset = Math.multiplyExact(2, relationWidth)

    fun train(epochs: Int) {
        batches.train(epochs, Math.addExact(dotOffset, 4), ::lossFor, ::update) {
            entities.copyInto(readEntities)
            relations.copyInto(readRelations)
            entityDirections.copyInto(readEntityDirections)
            relationDirections.copyInto(readRelationDirections)
        }
        check(listOf(entities, relations, entityDirections, relationDirections).all { it.all(Float::isFinite) }) {
            "Non-finite Fast TransD parameters."
        }
    }

    private fun lossFor(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
        scratch: FloatArray,
    ): Float {
        val positive = distance(head * width, tail * width, relation * relationWidth, scratch, 0, dotOffset)
        val negative = distance(negativeHead * width, negativeTail * width, relation * relationWidth, scratch, relationWidth, dotOffset + 2)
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
        if (loss > 0f) {
            gradient(head * width, tail * width, relation * relationWidth, scratch, 0, dotOffset, rate)
            gradient(negativeHead * width, negativeTail * width, relation * relationWidth, scratch, relationWidth, dotOffset + 2, -rate)
        }
        clipFastTransXRow(relations, relation * relationWidth, relationWidth)
        clipFastTransXRow(entities, head * width, width)
        clipFastTransXRow(entities, tail * width, width)
        clipFastTransXRow(entities, replacement * width, width)
        constrainProjection(head * width, relation * relationWidth)
        constrainProjection(tail * width, relation * relationWidth)
        constrainProjection(replacement * width, relation * relationWidth)
    }

    private fun dot(
        vectors: FloatArray,
        directions: FloatArray,
        offset: Int,
    ): Float {
        var result = 0f
        for (i in offset until offset + width) result += vectors[i] * directions[i]
        return result
    }

    private fun distance(
        head: Int,
        tail: Int,
        relation: Int,
        scratch: FloatArray,
        offset: Int,
        dots: Int,
    ): Float {
        val headDot = dot(readEntities, readEntityDirections, head)
        val tailDot = dot(readEntities, readEntityDirections, tail)
        scratch[dots] = headDot
        scratch[dots + 1] = tailDot
        var distance = 0f
        for (i in 0 until relationWidth) {
            val direction = readRelationDirections[relation + i]
            var projectedHead = headDot * direction
            var projectedTail = tailDot * direction
            if (i < overlap) {
                projectedHead += readEntities[head + i]
                projectedTail += readEntities[tail + i]
            }
            val translation = readRelations[relation + i]
            distance += abs(projectedHead + translation - projectedTail)
            scratch[offset + i] = projectedTail - projectedHead - translation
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
        var projectedStep = 0f
        for (i in 0 until relationWidth) {
            val step = if (scratch[offset + i] > 0f) rate else -rate
            projectedStep += step * readRelationDirections[relation + i]
            relationDirections[relation + i] += step * headDot
            relationDirections[relation + i] -= step * tailDot
            relations[relation + i] += step
            if (i < overlap) {
                entities[head + i] += step
                entities[tail + i] -= step
            }
        }
        for (i in 0 until width) {
            entities[head + i] += projectedStep * readEntityDirections[head + i]
            entityDirections[head + i] += projectedStep * readEntities[head + i]
            entities[tail + i] -= projectedStep * readEntityDirections[tail + i]
            entityDirections[tail + i] -= projectedStep * readEntities[tail + i]
        }
    }

    private fun constrainProjection(
        entity: Int,
        relation: Int,
    ) {
        val entityDot = dot(entities, entityDirections, entity)
        var squared = 0f
        var derivative = 0f
        for (i in 0 until relationWidth) {
            val projected = entityDot * relationDirections[relation + i] + if (i < overlap) entities[entity + i] else 0f
            squared += projected * projected
            derivative += projected * 2f * relationDirections[relation + i]
        }
        if (squared <= 1f) return
        for (i in 0 until relationWidth) {
            val projected = entityDot * relationDirections[relation + i] + if (i < overlap) entities[entity + i] else 0f
            val step = rate * (projected + projected)
            relationDirections[relation + i] -= step * entityDot
            if (i < overlap) entities[entity + i] -= step
        }
        val step = rate * derivative
        for (i in 0 until width) {
            entities[entity + i] -= step * entityDirections[entity + i]
            entityDirections[entity + i] -= step * entities[entity + i]
        }
    }
}
