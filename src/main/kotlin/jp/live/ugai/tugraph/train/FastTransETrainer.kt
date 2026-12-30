package jp.live.ugai.tugraph.train

import jp.live.ugai.tugraph.demo.FastTransERunOptions
import jp.live.ugai.tugraph.demo.TripleLinks
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.locks.ReentrantLock
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

/** Online L1 margin SGD. Each update touches only three entity rows and one relation row. */
internal class FastTransETrainer(
    triples: List<TripleKey>,
    private val entityCount: Int,
    relationCount: Int,
    private val options: FastTransERunOptions,
    private val seed: Int,
) {
    private data class Sample(
        val head: Int,
        val relation: Int,
        val tail: Int,
        val knownHeads: Set<Long>,
        val knownTails: Set<Long>,
    )

    private val width = options.dimension
    private val locks = Array(4096) { ReentrantLock() }
    private val initialization = java.util.Random(seed.toLong())
    val relations = initialize(relationCount)
    val entities = initialize(entityCount)
    private val samples: List<Sample>
    private val updatesPerEpoch = triples.size

    init {
        val links = TripleLinks(triples)
        samples =
            triples.mapNotNull {
                val heads = links.known(it, true)
                val tails = links.known(it, false)
                if (heads.size == entityCount && tails.size == entityCount) {
                    null
                } else {
                    Sample(it.head.toInt(), it.rel.toInt(), it.tail.toInt(), heads, tails)
                }
            }
        require(samples.isNotEmpty()) { "Fast TransE needs at least one training triple with an eligible corruption." }
    }

    private fun initialize(rows: Int): FloatArray {
        val bound = 6.0 / sqrt(width.toDouble())
        return FloatArray(Math.multiplyExact(rows, width)) {
            ((2.0 * initialization.nextDouble() - 1.0) * bound).toFloat()
        }.also { table ->
            for (offset in table.indices step width) project(table, offset, unitNorm = true)
        }
    }

    fun train(epochs: Int) {
        val workers = minOf(options.threads, updatesPerEpoch)
        val executor = Executors.newFixedThreadPool(workers)
        val random = Random(seed)
        val tasks =
            List(workers) { worker ->
                val generator = Random(random.nextLong())
                val locksForUpdate = IntArray(4)
                val updates = updatesPerEpoch / workers + if (worker < updatesPerEpoch % workers) 1 else 0
                Callable {
                    var loss = 0.0
                    repeat(updates) { loss += update(samples[generator.nextInt(samples.size)], generator, locksForUpdate) }
                    loss
                }
            }
        try {
            repeat(epochs) { epoch ->
                val loss = executor.invokeAll(tasks).sumOf { it.get() }
                check(loss.isFinite()) { "Non-finite Fast TransE loss at epoch ${epoch + 1}." }
                println("Fast TransE epoch ${epoch + 1}: loss=${loss / updatesPerEpoch}")
            }
        } finally {
            executor.shutdownNow()
        }
    }

    private fun negative(
        known: Set<Long>,
        random: Random,
    ): Int {
        repeat(16) {
            val entity = random.nextInt(entityCount)
            if (entity.toLong() !in known) return entity
        }
        var rank = random.nextInt(entityCount - known.size)
        for (entity in 0 until entityCount) {
            if (entity.toLong() !in known && rank-- == 0) return entity
        }
        error("No available Fast TransE corruption.")
    }

    private fun update(
        row: Sample,
        random: Random,
        indices: IntArray,
    ): Float {
        val corruptHead = (random.nextBoolean() && row.knownHeads.size < entityCount) || row.knownTails.size == entityCount
        val replacement = negative(if (corruptHead) row.knownHeads else row.knownTails, random)
        val mask = locks.lastIndex
        indices[0] = row.head and mask
        indices[1] = row.tail and mask
        indices[2] = replacement and mask
        indices[3] = (row.relation + entityCount) and mask
        indices.sort()
        for (i in indices.indices) {
            if (i == 0 || indices[i] != indices[i - 1]) locks[indices[i]].lock()
        }
        try {
            val head = row.head * width
            val tail = row.tail * width
            val relation = row.relation * width
            val replaced = replacement * width
            val negativeHead = if (corruptHead) replaced else head
            val negativeTail = if (corruptHead) tail else replaced
            val loss = options.margin + distance(head, relation, tail) - distance(negativeHead, relation, negativeTail)
            if (loss > 0f) {
                gradient(head, relation, tail, -options.learningRate)
                gradient(negativeHead, relation, negativeTail, options.learningRate)
            }
            project(relations, relation)
            project(entities, head)
            if (tail != head) project(entities, tail)
            if (replaced != head && replaced != tail) project(entities, replaced)
            return loss.coerceAtLeast(0f)
        } finally {
            for (i in indices.indices.reversed()) {
                if (i == 0 || indices[i] != indices[i - 1]) locks[indices[i]].unlock()
            }
        }
    }

    private fun distance(
        head: Int,
        relation: Int,
        tail: Int,
    ): Float {
        var score = 0f
        for (i in 0 until width) score += abs(entities[head + i] + relations[relation + i] - entities[tail + i])
        return score
    }

    private fun gradient(
        head: Int,
        relation: Int,
        tail: Int,
        rate: Float,
    ) {
        for (i in 0 until width) {
            val delta = if (entities[head + i] + relations[relation + i] >= entities[tail + i]) rate else -rate
            relations[relation + i] += delta
            entities[head + i] += delta
            entities[tail + i] -= delta
        }
    }

    private fun project(
        table: FloatArray,
        offset: Int,
        unitNorm: Boolean = false,
    ) {
        var normSquared = 0f
        for (i in offset until offset + width) normSquared += table[i] * table[i]
        if (unitNorm && normSquared == 0f) {
            table[offset] = 1f
        } else if (unitNorm || normSquared > 1f) {
            val inverseNorm = 1f / sqrt(normSquared)
            for (i in offset until offset + width) table[i] *= inverseNorm
        }
    }
}
