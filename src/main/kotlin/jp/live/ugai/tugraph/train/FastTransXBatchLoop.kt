package jp.live.ugai.tugraph.train

import jp.live.ugai.tugraph.demo.TripleLinks
import java.util.IdentityHashMap
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.locks.ReentrantLock
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

/** Shared sampling and batch barriers for the Fast-TransX projection models. */
internal class FastTransXBatchLoop(
    triples: List<TripleKey>,
    private val entityCount: Int,
    private val threads: Int,
    private val batchesPerEpoch: Int,
    private val seed: Int,
    private val name: String,
) {
    private data class Sample(
        val head: Int,
        val relation: Int,
        val tail: Int,
        val heads: IntArray,
        val tails: IntArray,
    )

    private val locks = Array(4096) { ReentrantLock() }
    private val updatesPerWorker = triples.size / batchesPerEpoch / threads + 1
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
        require(samples.isNotEmpty()) { "$name needs at least one training triple with an eligible corruption." }
    }

    fun train(
        epochs: Int,
        scratchSize: Int,
        lossFor: (Int, Int, Int, Int, Int, FloatArray) -> Float,
        update: (Int, Int, Int, Int, Int, FloatArray, Float) -> Unit,
        publish: () -> Unit,
    ) {
        val executor = Executors.newFixedThreadPool(threads)
        val random = Random(seed)
        val seeds = LongArray(threads)
        val workers =
            List(threads) { worker ->
                val stripes = IntArray(4)
                val projections = FloatArray(scratchSize)
                Callable {
                    val generator = Random(seeds[worker])
                    var loss = 0.0
                    repeat(updatesPerWorker) {
                        loss += sampleUpdate(samples[generator.nextInt(samples.size)], generator, stripes, projections, lossFor, update)
                    }
                    loss
                }
            }
        val updates = batchesPerEpoch.toLong() * threads * updatesPerWorker
        try {
            repeat(epochs) { epoch ->
                var loss = 0.0
                repeat(batchesPerEpoch) {
                    for (worker in seeds.indices) seeds[worker] = random.nextLong()
                    loss += executor.invokeAll(workers).sumOf { it.get() }
                    publish()
                }
                check(loss.isFinite()) { "Non-finite $name loss at epoch ${epoch + 1}." }
                println("$name epoch ${epoch + 1}: loss=${loss / updates}, updates=$updates")
            }
        } finally {
            executor.shutdownNow()
        }
    }

    private fun sampleUpdate(
        row: Sample,
        random: Random,
        stripes: IntArray,
        projections: FloatArray,
        lossFor: (Int, Int, Int, Int, Int, FloatArray) -> Float,
        update: (Int, Int, Int, Int, Int, FloatArray, Float) -> Unit,
    ): Float {
        val corruptHead = (random.nextBoolean() && row.heads.size < entityCount) || row.tails.size == entityCount
        val blocked = if (corruptHead) row.heads else row.tails
        val replacement = complementEntity(blocked, random.nextInt(entityCount - blocked.size))
        val negativeHead = if (corruptHead) replacement else row.head
        val negativeTail = if (corruptHead) row.tail else replacement
        val loss = lossFor(row.head, row.tail, row.relation, negativeHead, negativeTail, projections)
        stripes[0] = row.head and locks.lastIndex
        stripes[1] = row.tail and locks.lastIndex
        stripes[2] = replacement and locks.lastIndex
        stripes[3] = (row.relation + entityCount) and locks.lastIndex
        stripes.sort()
        for (i in stripes.indices) {
            if (i == 0 || stripes[i] != stripes[i - 1]) locks[stripes[i]].lock()
        }
        try {
            update(row.head, row.tail, row.relation, negativeHead, negativeTail, projections, loss)
            return loss.coerceAtLeast(0f)
        } finally {
            for (i in stripes.indices.reversed()) {
                if (i == 0 || stripes[i] != stripes[i - 1]) locks[stripes[i]].unlock()
            }
        }
    }
}

internal fun truncatedNormalTable(
    initialization: java.util.Random,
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

internal fun clipFastTransXRow(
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
