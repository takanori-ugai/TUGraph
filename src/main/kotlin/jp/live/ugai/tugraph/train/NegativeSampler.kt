package jp.live.ugai.tugraph.train

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.NEGATIVE_RESAMPLE_CAP
import jp.live.ugai.tugraph.TRIPLE
import java.util.Random
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CompletionException
import java.util.concurrent.Executors
import java.util.concurrent.ThreadLocalRandom

private const val MIN_PARALLEL_INDEX_TRIPLES = 65_536

/**
 * Generates negative samples for a batch of triples.
 *
 * Uses optional Bernoulli sampling per relation and avoids existing triples via [inputSet].
 *
 * @param numEntities Total number of entities available for sampling.
 * @param bernoulliProb Relation-specific probabilities for head corruption.
 * @param inputSet Set of known triples used to avoid false negatives.
 * @param filteredCorruptions Whether to prepare candidate counts for filtered corruptions.
 */
internal class NegativeSampler(
    private val numEntities: Long,
    private val bernoulliProb: Map<Long, Float>,
    private val inputSet: Set<TripleKey>,
    private val maxResample: Int = NEGATIVE_RESAMPLE_CAP,
    filteredCorruptions: Boolean = true,
    availableProcessors: Int = Runtime.getRuntime().availableProcessors(),
    directionalSeed: Long? = null,
) {
    private val directionalRandom = directionalSeed?.let(::Random)
    private val counts = if (filteredCorruptions) buildCorruptionCounts(availableProcessors) else null
    private val knownHeads get() = checkNotNull(counts).first
    private val knownTails get() = checkNotNull(counts).second

    // Each count map is independent. Both workers only read the trainer's completed host snapshot.
    private fun buildCorruptionCounts(availableProcessors: Int): Pair<Map<Pair<Long, Long>, Int>, Map<Pair<Long, Long>, Int>> {
        fun countHeads() = inputSet.groupingBy { it.rel to it.tail }.eachCount()

        fun countTails() = inputSet.groupingBy { it.head to it.rel }.eachCount()

        if (inputSet.size < MIN_PARALLEL_INDEX_TRIPLES || availableProcessors <= 1) {
            return countHeads() to countTails()
        }

        val worker = Executors.newSingleThreadExecutor { task -> Thread(task, "tugraph-negative-index") }
        try {
            val heads = CompletableFuture.supplyAsync(::countHeads, worker)
            val tails =
                try {
                    countTails()
                } catch (failure: Throwable) {
                    heads.handle { _, _ -> Unit }.join()
                    throw failure
                }
            return try {
                heads.join() to tails
            } catch (failure: CompletionException) {
                throw failure.cause ?: failure
            }
        } finally {
            worker.shutdown()
        }
    }

    fun hasNegative(triple: LongArray): Boolean =
        (knownHeads[triple[1] to triple[2]] ?: 0).toLong() < numEntities ||
            (knownTails[triple[0] to triple[1]] ?: 0).toLong() < numEntities

    /** Draws one uniform head-or-tail replacement per row, as in TransE Algorithm 1. */
    fun sampleTransECorruptions(
        manager: NDManager,
        input: NDArray,
    ): NDArray = sampleTransECorruptions(manager, input.toLongArray())

    fun sampleTransECorruptions(
        manager: NDManager,
        input: LongArray,
    ): NDArray = manager.create(sampleTransECorruptionsHost(input), Shape(input.size.toLong() / TRIPLE, TRIPLE))

    fun sampleTransECorruptionsHost(
        input: LongArray,
        checkCancelled: () -> Unit = {},
    ): LongArray {
        require(numEntities > 1L) { "TransE corruption requires at least two entities." }
        val random = ThreadLocalRandom.current()
        val rows = input.copyOf()
        for (start in rows.indices step TRIPLE.toInt()) {
            checkCancelled()
            val index = if (random.nextBoolean()) start else start + 2
            val replacement = random.nextLong(numEntities - 1)
            rows[index] = if (replacement < rows[index]) replacement else replacement + 1
        }
        return rows
    }

    fun hasBothCorruptions(triple: LongArray): Boolean =
        (knownHeads[triple[1] to triple[2]] ?: 0).toLong() < numEntities &&
            (knownTails[triple[0] to triple[1]] ?: 0).toLong() < numEntities

    /** Samples one head corruption and one tail corruption per training triple. */
    fun samplePaired(
        manager: NDManager,
        input: NDArray,
    ): NDArray = samplePaired(manager, input.toLongArray())

    fun samplePaired(
        manager: NDManager,
        input: LongArray,
    ): NDArray {
        val negatives = samplePairedHost(input)
        return manager.create(negatives, Shape(negatives.size / TRIPLE, TRIPLE))
    }

    fun samplePairedHost(
        flat: LongArray,
        checkCancelled: () -> Unit = {},
    ): LongArray {
        val negatives = LongArray(Math.multiplyExact(flat.size, 2))
        val random = ThreadLocalRandom.current()
        for (start in flat.indices step TRIPLE.toInt()) {
            checkCancelled()
            val head = flat[start]
            val relation = flat[start + 1]
            val tail = flat[start + 2]
            val base = start * 2
            negatives[base] = sampleReplacement(head, relation, tail, true, random, checkCancelled)
            negatives[base + 1] = relation
            negatives[base + 2] = tail
            negatives[base + 3] = head
            negatives[base + 4] = relation
            negatives[base + 5] = sampleReplacement(head, relation, tail, false, random, checkCancelled)
        }
        return negatives
    }

    private fun sampleReplacement(
        head: Long,
        relation: Long,
        tail: Long,
        replaceHead: Boolean,
        random: ThreadLocalRandom,
        checkCancelled: () -> Unit,
    ): Long {
        val original = if (replaceHead) head else tail

        fun isAvailable(id: Long): Boolean =
            id != original &&
                (if (replaceHead) TripleKey(id, relation, tail) else TripleKey(head, relation, id)) !in inputSet

        repeat(maxResample) {
            val candidate = random.nextLong(numEntities)
            if (isAvailable(candidate)) return candidate
        }
        val known = if (replaceHead) knownHeads[relation to tail] else knownTails[head to relation]
        val unchanged = if (TripleKey(head, relation, tail) in inputSet) 0 else 1
        val available = numEntities - (known ?: 0) - unchanged
        check(available > 0) { "No valid DistMult replacement for ($head, $relation, $tail)." }
        var selected = random.nextLong(available)
        for (candidate in 0 until numEntities) {
            if (candidate % 256L == 0L) checkCancelled()
            if (isAvailable(candidate)) {
                if (selected == 0L) return candidate
                selected--
            }
        }
        error("Could not select a valid DistMult replacement.")
    }

    private fun findNegative(
        head: Long,
        rel: Long,
        tail: Long,
        preferHead: Boolean,
        uniform: Boolean,
        checkCancelled: () -> Unit,
    ): TripleKey? {
        val random = ThreadLocalRandom.current()
        val start = if (uniform) 0L else random.nextLong(numEntities)
        for (replaceHead in listOf(preferHead, !preferHead)) {
            val original = if (replaceHead) head else tail
            var remaining = 0L
            if (uniform) {
                val known = if (replaceHead) knownHeads[rel to tail] else knownTails[head to rel]
                val unchanged = if (TripleKey(head, rel, tail) in inputSet) 0 else 1
                val validCount = numEntities - (known ?: 0) - unchanged
                if (validCount <= 0) continue
                remaining = random.nextLong(validCount)
            }
            for (offset in 0L until numEntities) {
                if (offset % 256L == 0L) checkCancelled()
                val id = (start + offset) % numEntities
                val candidate = if (replaceHead) TripleKey(id, rel, tail) else TripleKey(head, rel, id)
                if (id != original && candidate !in inputSet) {
                    if (remaining == 0L) return candidate
                    remaining--
                }
            }
        }
        return null
    }

    private fun sampleOnSide(
        triple: TripleKey,
        preferHead: Boolean,
        availableHeads: MutableMap<Pair<Long, Long>, LongArray>,
        availableTails: MutableMap<Pair<Long, Long>, LongArray>,
        checkCancelled: () -> Unit,
    ): TripleKey {
        val headKey = triple.rel to triple.tail
        val tailKey = triple.head to triple.rel
        val unchanged = if (triple in inputSet) 0 else 1
        val headChoices = numEntities - (knownHeads[headKey] ?: 0) - unchanged
        val tailChoices = numEntities - (knownTails[tailKey] ?: 0) - unchanged
        val replaceHead = if (preferHead) headChoices > 0 else tailChoices == 0L
        val choices = if (replaceHead) headChoices else tailChoices
        check(choices > 0) { "No valid negative exists for $triple." }

        fun candidate(id: Long): TripleKey = if (replaceHead) triple.copy(head = id) else triple.copy(tail = id)
        val original = if (replaceHead) triple.head else triple.tail
        val rng = directionalRandom ?: ThreadLocalRandom.current()
        val cache = if (replaceHead) availableHeads else availableTails
        val key = if (replaceHead) headKey else tailKey
        val available =
            cache[key] ?: run {
                repeat(maxResample) {
                    val id = rng.nextLong(numEntities)
                    val item = candidate(id)
                    if (id != original && item !in inputSet) return item
                }
                LongArray(Math.toIntExact(choices + unchanged)).also { ids ->
                    var index = 0
                    for (id in 0 until numEntities) {
                        if (id % 256L == 0L) checkCancelled()
                        if (candidate(id) !in inputSet) ids[index++] = id
                    }
                    cache[key] = ids
                }
            }
        val originalIndex = available.binarySearch(original)
        val rank = rng.nextInt(Math.toIntExact(choices))
        return candidate(available[if (originalIndex >= 0 && rank >= originalIndex) rank + 1 else rank])
    }

    /**
     * Samples negative triples for the provided batch.
     *
     * @param manager NDManager used to allocate the output array.
     * @param input NDArray of triples to corrupt (shape [batchSize, 3] or equivalent flat size).
     * @param numNegatives Number of negatives per positive triple.
     * @param useBernoulli Whether to use relation-specific Bernoulli corruption.
     * @return NDArray of negatives with shape [batchSize * numNegatives, 3].
     */
    fun sample(
        manager: NDManager,
        input: NDArray,
        numNegatives: Int,
        useBernoulli: Boolean,
        keepBernoulliSide: Boolean = false,
    ): NDArray {
        require(numEntities > 1L) { "numEntities must be > 1 for negative sampling, was $numEntities." }
        require(input.size() <= Int.MAX_VALUE.toLong()) { "Batch exceeds host array indexing capacity." }
        return sample(manager, input.toLongArray(), numNegatives, useBernoulli, keepBernoulliSide)
    }

    /** Sample from the host-side batch already materialized by the trainer. */
    fun sample(
        manager: NDManager,
        flat: LongArray,
        numNegatives: Int,
        useBernoulli: Boolean,
        keepBernoulliSide: Boolean = false,
        corruptHead: Boolean? = null,
    ): NDArray {
        val negatives = sampleHost(flat, numNegatives, useBernoulli, keepBernoulliSide, corruptHead)
        return manager.create(negatives, Shape(negatives.size / TRIPLE, TRIPLE))
    }

    /** Generate IDs without allocating any DJL resources. */
    fun sampleHost(
        flat: LongArray,
        numNegatives: Int,
        useBernoulli: Boolean,
        keepBernoulliSide: Boolean = false,
        corruptHead: Boolean? = null,
        checkCancelled: () -> Unit = {},
    ): LongArray {
        require(numEntities > 1L) { "numEntities must be > 1 for negative sampling, was $numEntities." }
        require(flat.size % TRIPLE == 0L) { "Input must contain complete triples." }
        val batchCount = flat.size / TRIPLE.toInt()

        val totalNegatives = batchCount.toLong() * numNegatives.toLong()
        val totalElements = totalNegatives * TRIPLE
        require(totalElements <= Int.MAX_VALUE.toLong()) {
            "Negative sample array exceeds Int capacity ($totalElements elements)."
        }
        val negatives = LongArray(totalElements.toInt())
        val availableHeads = HashMap<Pair<Long, Long>, LongArray>()
        val availableTails = HashMap<Pair<Long, Long>, LongArray>()
        for (i in 0 until batchCount) {
            val base = i * TRIPLE.toInt()
            val fst = flat[base]
            val sec = flat[base + 1]
            val trd = flat[base + 2]
            val headProb = if (useBernoulli) bernoulliProb[sec] ?: 0.5f else 0.5f
            for (n in 0 until numNegatives) {
                checkCancelled()
                val negBase = (i * numNegatives + n) * TRIPLE.toInt()
                if (corruptHead != null) {
                    val candidate = sampleOnSide(TripleKey(fst, sec, trd), corruptHead, availableHeads, availableTails, checkCancelled)
                    negatives[negBase] = candidate.head
                    negatives[negBase + 1] = candidate.rel
                    negatives[negBase + 2] = candidate.tail
                    continue
                }
                var replaceHeadFlag = ThreadLocalRandom.current().nextFloat() < headProb
                var ran: Long
                var checkTriplet = TripleKey(0L, 0L, 0L)
                var attempts = 0
                var found = false
                while (attempts < maxResample) {
                    ran = ThreadLocalRandom.current().nextLong(numEntities)
                    if (replaceHeadFlag) {
                        if (ran == fst) {
                            attempts += 1
                            continue
                        }
                        checkTriplet = TripleKey(ran, sec, trd)
                    } else {
                        if (ran == trd) {
                            attempts += 1
                            continue
                        }
                        checkTriplet = TripleKey(fst, sec, ran)
                    }
                    if (!inputSet.contains(checkTriplet)) {
                        found = true
                        break
                    }
                    if (!keepBernoulliSide) replaceHeadFlag = !replaceHeadFlag
                    attempts += 1
                }
                if (found) {
                    negatives[negBase] = checkTriplet.head
                    negatives[negBase + 1] = checkTriplet.rel
                    negatives[negBase + 2] = checkTriplet.tail
                } else {
                    val fallback =
                        findNegative(
                            fst,
                            sec,
                            trd,
                            preferHead = !keepBernoulliSide || replaceHeadFlag,
                            uniform = keepBernoulliSide,
                            checkCancelled = checkCancelled,
                        )
                    checkNotNull(fallback) { "No valid negative exists for ($fst, $sec, $trd)." }
                    negatives[negBase] = fallback.head
                    negatives[negBase + 1] = fallback.rel
                    negatives[negBase + 2] = fallback.tail
                }
            }
        }
        return negatives
    }
}
