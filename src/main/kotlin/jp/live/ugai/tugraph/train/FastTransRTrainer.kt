package jp.live.ugai.tugraph.train

import jp.live.ugai.tugraph.demo.FastTransRRunOptions
import jp.live.ugai.tugraph.demo.TripleLinks
import java.util.IdentityHashMap
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.locks.ReentrantLock
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

/** Fast-TransX TransR SGD with frozen reads for each batch and shared, synchronized writes. */
internal class FastTransRTrainer(
    triples: List<TripleKey>,
    private val entityCount: Int,
    relationCount: Int,
    private val settings: FastTransRRunOptions,
    private val seed: Int,
    warmStart: Pair<FloatArray, FloatArray>? = null,
) {
    private data class Sample(
        val head: Int,
        val relation: Int,
        val tail: Int,
        val heads: IntArray,
        val tails: IntArray,
    )

    private val width = settings.dimension
    private val relationWidth = settings.relationDimension
    private val matrixSize = Math.multiplyExact(width, relationWidth)
    private val initialization = java.util.Random(seed.toLong())
    val relations = warmStart?.second?.copyOf() ?: initialize(relationCount, relationWidth)
    val entities =
        (warmStart?.first?.copyOf() ?: initialize(entityCount, width)).also {
            for (offset in it.indices step width) clip(it, offset, width)
        }
    val matrices =
        if (warmStart == null) {
            initialize(Math.multiplyExact(relationCount, relationWidth), width)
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
    private val locks = Array(4096) { ReentrantLock() }
    private val updatesPerWorker = triples.size / settings.batchesPerEpoch / settings.threads + 1
    private val samples: List<Sample>

    init {
        val links = TripleLinks(triples)
        val sorted = IdentityHashMap<Set<Long>, IntArray>()

        fun ids(known: Set<Long>): IntArray = sorted.getOrPut(known) { known.map(Long::toInt).toIntArray().apply { sort() } }
        samples =
            triples.sortedBy { maxOf(it.head, it.tail) }.mapNotNull {
                val heads = links.known(it, true)
                val tails = links.known(it, false)
                if (heads.size == entityCount && tails.size == entityCount) {
                    null
                } else {
                    Sample(it.head.toInt(), it.rel.toInt(), it.tail.toInt(), ids(heads), ids(tails))
                }
            }
        require(samples.isNotEmpty()) { "Fast TransR needs at least one training triple with an eligible corruption." }
    }

    private fun initialize(
        rows: Int,
        columns: Int,
    ): FloatArray {
        val bound = 6.0 / sqrt(columns.toDouble())
        return FloatArray(Math.multiplyExact(rows, columns)) {
            var value: Double
            do {
                value = initialization.nextGaussian() / columns
            } while (abs(value) > bound)
            value.toFloat()
        }
    }

    fun train(epochs: Int) {
        val executor = Executors.newFixedThreadPool(settings.threads)
        val random = Random(seed)
        val seeds = LongArray(settings.threads)
        val workers =
            List(settings.threads) { worker ->
                val stripes = IntArray(4)
                val projections = FloatArray(Math.multiplyExact(4, relationWidth))
                Callable {
                    val generator = Random(seeds[worker])
                    var loss = 0.0
                    repeat(updatesPerWorker) {
                        loss += update(samples[generator.nextInt(samples.size)], generator, stripes, projections)
                    }
                    loss
                }
            }
        val updates = settings.batchesPerEpoch.toLong() * settings.threads * updatesPerWorker
        try {
            repeat(epochs) { epoch ->
                var loss = 0.0
                repeat(settings.batchesPerEpoch) {
                    for (worker in seeds.indices) seeds[worker] = random.nextLong()
                    loss += executor.invokeAll(workers).sumOf { it.get() }
                    entities.copyInto(readEntities)
                    relations.copyInto(readRelations)
                    matrices.copyInto(readMatrices)
                }
                check(loss.isFinite()) { "Non-finite Fast TransR loss at epoch ${epoch + 1}." }
                println("Fast TransR epoch ${epoch + 1}: loss=${loss / updates}, updates=$updates")
            }
        } finally {
            executor.shutdownNow()
        }
        check(entities.all(Float::isFinite) && relations.all(Float::isFinite) && matrices.all(Float::isFinite)) {
            "Non-finite Fast TransR parameters."
        }
    }

    private fun update(
        row: Sample,
        random: Random,
        stripes: IntArray,
        projections: FloatArray,
    ): Float {
        val corruptHead = (random.nextBoolean() && row.heads.size < entityCount) || row.tails.size == entityCount
        val blocked = if (corruptHead) row.heads else row.tails
        val replacement = complementEntity(blocked, random.nextInt(entityCount - blocked.size))
        val negativeHead = if (corruptHead) replacement else row.head
        val negativeTail = if (corruptHead) row.tail else replacement
        val positive = distance(row.head, row.tail, row.relation, projections, 0)
        val negative = distance(negativeHead, negativeTail, row.relation, projections, 2 * relationWidth)
        val loss = settings.margin + positive - negative

        stripes[0] = row.head and locks.lastIndex
        stripes[1] = row.tail and locks.lastIndex
        stripes[2] = replacement and locks.lastIndex
        stripes[3] = (row.relation + entityCount) and locks.lastIndex
        stripes.sort()
        for (i in stripes.indices) {
            if (i == 0 || stripes[i] != stripes[i - 1]) locks[stripes[i]].lock()
        }
        try {
            if (loss > 0f) {
                gradient(row.head, row.tail, row.relation, projections, 0, settings.learningRate)
                gradient(negativeHead, negativeTail, row.relation, projections, 2 * relationWidth, -settings.learningRate)
            }
            clip(relations, row.relation * relationWidth, relationWidth)
            clip(entities, row.head * width, width)
            clip(entities, row.tail * width, width)
            clip(entities, replacement * width, width)
            constrainProjection(row.head, row.relation)
            constrainProjection(row.tail, row.relation)
            constrainProjection(replacement, row.relation)
            return loss.coerceAtLeast(0f)
        } finally {
            for (i in stripes.indices.reversed()) {
                if (i == 0 || stripes[i] != stripes[i - 1]) locks[stripes[i]].unlock()
            }
        }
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

    private fun clip(
        table: FloatArray,
        offset: Int,
        length: Int,
    ) {
        var squared = 0f
        for (i in offset until offset + length) squared += table[i] * table[i]
        if (squared > 1f) {
            val norm = sqrt(squared)
            for (i in offset until offset + length) table[i] /= norm
        }
    }
}
