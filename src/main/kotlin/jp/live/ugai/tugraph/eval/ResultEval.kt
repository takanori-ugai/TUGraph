package jp.live.ugai.tugraph.eval

import ai.djl.inference.Predictor
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.RESULT_EVAL_BATCH_SIZE
import jp.live.ugai.tugraph.RESULT_EVAL_ENTITY_CHUNK_SIZE
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TripleIdBounds

/**
 * A class for evaluating the results of a model.
 *
 * @property inputList The list of input triples.
 * @property manager The NDManager instance used for creating NDArrays.
 * @property predictor The Predictor instance for making predictions.
 * @property numEntities The number of entities in the data.
 */
open class ResultEval(
    /** Input triples used for evaluation. */
    val inputList: List<LongArray>,
    /** NDManager used to create NDArrays for evaluation. */
    val manager: NDManager,
    /** Predictor used to score candidate triples. */
    val predictor: Predictor<NDList, NDList>,
    /** Total number of entities in the knowledge graph. */
    val numEntities: Long,
    /** Whether higher scores indicate better ranking (e.g., ComplEx). */
    val higherIsBetter: Boolean = false,
    /** Whether to perform filtered evaluation by removing other true triples from candidate sets. */
    val filtered: Boolean = false,
    private val knownTriples: Iterable<LongArray> = inputList,
) : AutoCloseable {
    protected val col0Index = NDIndex(":, 0")
    protected val col1Index = NDIndex(":, 1")

    private data class PairKey(
        val a: Long,
        val b: Long,
    )

    private val tailFilter: Map<PairKey, IntArray> by lazy {
        val map = mutableMapOf<PairKey, MutableSet<Int>>()
        for (triple in knownTriples) {
            validateEvaluationTriple(triple)
            val head = triple[0]
            val rel = triple[1]
            val tail = triple[2].toInt()
            map.getOrPut(PairKey(head, rel)) { mutableSetOf() }.add(tail)
        }
        map.mapValues { (_, v) -> v.toIntArray() }
    }

    private val headFilter: Map<PairKey, IntArray> by lazy {
        val map = mutableMapOf<PairKey, MutableSet<Int>>()
        for (triple in knownTriples) {
            validateEvaluationTriple(triple)
            val rel = triple[1]
            val tail = triple[2]
            val head = triple[0].toInt()
            map.getOrPut(PairKey(rel, tail)) { mutableSetOf() }.add(head)
        }
        map.mapValues { (_, v) -> v.toIntArray() }
    }

    protected open fun predictGenerated(
        input: NDArray,
        relationUpperBound: Long,
    ): NDArray =
        if (predictor is TriplePredictor) {
            predictor.predictValidated(input, TripleIdBounds(numEntities, relationUpperBound)).singletonOrThrow()
        } else {
            predictor.predict(NDList(input)).singletonOrThrow()
        }

    /** Score the known alternatives with the same representation used for the raw ranks. */
    protected open fun scoreKnownAnswers(
        input: NDArray,
        relationUpperBound: Long,
    ): NDArray = predictGenerated(input, relationUpperBound)

    private fun validateEvaluationTriple(triple: LongArray) {
        require(triple.size == 3) { "Input must contain complete triples." }
        require(triple[0] in 0 until numEntities) { "Head ID out of range." }
        require(triple[2] in 0 until numEntities) { "Tail ID out of range." }
        require(triple[1] in 0 until Long.MAX_VALUE) { "Relation ID out of range." }
    }

    /** Subtract better-scoring known positives using bounded batches shared by several queries. */
    private fun applyFilteredRanks(
        rawRanks: IntArray,
        mode: EvalMode,
    ): IntArray {
        if (!filtered || inputList.isEmpty()) return rawRanks
        val known = if (mode == EvalMode.HEAD) headFilter else tailFilter
        val targetColumn = if (mode == EvalMode.HEAD) 0 else 2
        val adjusted = rawRanks.copyOf()
        val batchSize = maxOf(2, RESULT_EVAL_ENTITY_CHUNK_SIZE)
        val stride = TRIPLE.toInt()
        val rows = LongArray(batchSize * stride)
        val queryIndices = IntArray(batchSize / 2)
        val targetOffsets = IntArray(queryIndices.size)
        var rowCount = 0
        var groupCount = 0
        var relationUpperBound = 0L

        fun flush() {
            if (rowCount == 0) return
            val scores =
                manager.newSubManager().use { scope ->
                    val input = scope.create(rows.copyOf(rowCount * stride), Shape(rowCount.toLong(), TRIPLE))
                    scoreKnownAnswers(input, relationUpperBound).use { it.toFloatArray() }
                }
            require(scores.size == rowCount) { "Ranking requires one score per triple." }
            require(scores.all { it.isFinite() }) { "Ranking requires finite model scores." }
            for (group in 0 until groupCount) {
                val targetOffset = targetOffsets[group]
                val targetScore = scores[targetOffset]
                val end = if (group + 1 < groupCount) targetOffsets[group + 1] else rowCount
                var better = 0
                for (i in targetOffset + 1 until end) {
                    if (if (higherIsBetter) scores[i] > targetScore else scores[i] < targetScore) better++
                }
                val queryIndex = queryIndices[group]
                adjusted[queryIndex] = maxOf(1, adjusted[queryIndex] - better)
            }
            rowCount = 0
            groupCount = 0
            relationUpperBound = 0
        }

        for ((queryIndex, triple) in inputList.withIndex()) {
            validateEvaluationTriple(triple)
            val key = if (mode == EvalMode.HEAD) PairKey(triple[1], triple[2]) else PairKey(triple[0], triple[1])
            val candidates = known[key] ?: continue
            val target = triple[targetColumn].toInt()
            var hasTarget = false
            for (candidate in candidates) {
                if (candidate == target) continue
                if (rowCount == batchSize) {
                    flush()
                    hasTarget = false
                }
                if (!hasTarget) {
                    // Each group starts with its reference score, including groups resumed in a new batch.
                    if (rowCount + 2 > batchSize) flush()
                    queryIndices[groupCount] = queryIndex
                    targetOffsets[groupCount++] = rowCount
                    triple.copyInto(rows, rowCount++ * stride)
                    relationUpperBound = maxOf(relationUpperBound, triple[1] + 1)
                    hasTarget = true
                }
                val offset = rowCount++ * stride
                triple.copyInto(rows, offset)
                rows[offset + targetColumn] = candidate.toLong()
            }
        }
        flush()
        return adjusted
    }

    protected data class EvalBatch(
        val basePair: NDArray,
        val trueIds: IntArray,
        val trueEntityCol: NDArray,
        val batchSize: Int,
        private val closeables: List<NDArray>,
    ) : AutoCloseable {
        internal var relationUpperBound: Long? = null

        /**
         * Closes all managed resources.
         *
         * Calls `close()` on each entry in `closeables`.
         */
        override fun close() {
            closeables.forEach { it.close() }
        }
    }

    protected data class ChunkInput(
        val modelInput: NDArray,
        private val closeables: List<NDArray>,
    ) : AutoCloseable {
        /**
         * Closes all managed resources.
         *
         * Calls `close()` on each entry in `closeables`.
         */
        override fun close() {
            closeables.forEach { it.close() }
        }
    }

    protected enum class EvalMode {
        TAIL,
        HEAD,
    }

    /** Add strictly better candidates to each query's count, excluding its target by entity ID. */
    protected fun accumulateBetter(
        counts: NDArray,
        scores: NDArray,
        targetScores: NDArray,
        targetIds: NDArray,
        hostTargetIds: IntArray,
        chunkStart: Int,
    ) {
        val width = scores.shape[1].toInt()
        val better = if (higherIsBetter) scores.gt(targetScores) else scores.lt(targetScores)
        better.use {
            val chunkEnd = chunkStart.toLong() + width
            if (hostTargetIds.none { it >= chunkStart && it < chunkEnd }) {
                better.sum(intArrayOf(1)).use { counts.addi(it) }
                return
            }
            scores.manager.arange(0, width, 1, DataType.INT64).use { offsets ->
                offsets.add(chunkStart).use { candidateIds ->
                    targetIds.neq(candidateIds).use { otherEntities ->
                        better.logicalAnd(otherEntities).use { otherBetter ->
                            otherBetter.sum(intArrayOf(1)).use { counts.addi(it) }
                        }
                    }
                }
            }
        }
    }

    /**
     * Compute per-example ranks for the configured evaluation mode.
     *
     * The default implementation constructs model inputs for either tail or head prediction,
     * scores true and candidate entities in memory-efficient chunks, and returns a rank per input example.
     *
     * @param evalBatchSize Maximum number of input triples processed in an outer batch.
     * @param entityChunkSize Maximum number of candidate entities processed per inner chunk.
     * @param mode Evaluation mode determining whether to predict tails or heads.
     * @param buildBatch Function that builds an EvalBatch for input indices in [start, end).
     * @return An IntArray of ranks for each evaluated example where `1` indicates the top rank (best).
     */
    protected open fun computeRanks(
        evalBatchSize: Int,
        entityChunkSize: Int,
        mode: EvalMode,
        buildBatch: (start: Int, end: Int) -> EvalBatch,
    ): IntArray =
        when (mode) {
            EvalMode.TAIL -> {
                computeGeneratedRanksChunked(
                    evalBatchSize,
                    entityChunkSize,
                    buildBatch = buildBatch,
                    buildTrueInput = { basePair, trueEntityCol ->
                        basePair.concat(trueEntityCol, 1)
                    },
                    buildChunkInput = { basePair, entityChunk ->
                        val batchSize = basePair.shape[0]
                        val chunkSize = entityChunk.shape[0]
                        val repeatedHeadRel =
                            basePair.expandDims(1).use { expanded ->
                                expanded.repeat(1, chunkSize).use { it.reshape(batchSize * chunkSize, 2) }
                            }
                        val modelInput =
                            repeatedHeadRel.use { pairs ->
                                entityChunk.tile(longArrayOf(batchSize, 1)).use { entities ->
                                    pairs.concat(entities, 1)
                                }
                            }
                        ChunkInput(modelInput, listOf(modelInput))
                    },
                )
            }

            EvalMode.HEAD -> {
                computeGeneratedRanksChunked(
                    evalBatchSize,
                    entityChunkSize,
                    buildBatch = buildBatch,
                    buildTrueInput = { basePair, trueEntityCol ->
                        trueEntityCol.concat(basePair, 1)
                    },
                    buildChunkInput = { basePair, entityChunk ->
                        val batchSize = basePair.shape[0]
                        val chunkSize = entityChunk.shape[0]
                        val repeatedRelTail =
                            basePair.expandDims(1).use { expanded ->
                                expanded.repeat(1, chunkSize).use { it.reshape(batchSize * chunkSize, 2) }
                            }
                        val modelInput =
                            repeatedRelTail.use { pairs ->
                                entityChunk.tile(longArrayOf(batchSize, 1)).use { entities ->
                                    entities.concat(pairs, 1)
                                }
                            }
                        ChunkInput(modelInput, listOf(modelInput))
                    },
                )
            }
        }

    /**
     * Computes the rank of the true entity for each input triple by comparing its score
     * against scores of all candidate entities in chunks.
     *
     * The rank for an item is 1 plus the number of candidate entities whose score is strictly
     * better than the true entity's score. "Strictly better" means greater than the true score
     * when `higherIsBetter` is true, or less than the true score when `higherIsBetter` is false.
     *
     * @param evalBatchSize Maximum number of input triples processed per outer batch.
     * @param entityChunkSize Maximum number of candidate entities evaluated per inner chunk.
     * @param buildBatch Builds an EvalBatch for the half-open range [start, end).
     * @param buildTrueInput Constructs the model input used to compute the true-entity scores from a base pair
     *   and the column of true entity IDs.
     * @param buildChunkInput Constructs the per-chunk model input from a base pair and a column of candidate entity IDs.
     * @return A list of ranks (one Int per input triple, in inputList order).
     */
    protected fun computeRanksChunked(
        evalBatchSize: Int,
        entityChunkSize: Int,
        buildBatch: (start: Int, end: Int) -> EvalBatch,
        buildTrueInput: (basePair: NDArray, trueEntityCol: NDArray) -> NDArray,
        buildChunkInput: (basePair: NDArray, entityChunk: NDArray) -> ChunkInput,
    ): IntArray =
        computeGeneratedRanksChunked(evalBatchSize, entityChunkSize, buildBatch, buildTrueInput, buildChunkInput, validated = false)

    private fun computeGeneratedRanksChunked(
        evalBatchSize: Int,
        entityChunkSize: Int,
        buildBatch: (start: Int, end: Int) -> EvalBatch,
        buildTrueInput: (basePair: NDArray, trueEntityCol: NDArray) -> NDArray,
        buildChunkInput: (basePair: NDArray, entityChunk: NDArray) -> ChunkInput,
        validated: Boolean = javaClass == ResultEval::class.java,
    ): IntArray {
        val totalSize = inputList.size
        if (totalSize == 0) {
            return IntArray(0)
        }
        val ranks = IntArray(totalSize)
        var outIndex = 0
        val numEntitiesInt = numEntities.toInt()
        var start = 0
        while (start < totalSize) {
            val end = minOf(start + evalBatchSize, totalSize)
            val batch = buildBatch(start, end)
            batch.use {
                var trueInput: NDArray? = null
                var trueScores: NDArray? = null
                var trueScores2d: NDArray? = null
                var countBetter: NDArray? = null
                try {
                    trueInput = buildTrueInput(batch.basePair, batch.trueEntityCol)
                    val relationBound = if (validated) batch.relationUpperBound else null
                    trueScores =
                        if (relationBound != null) {
                            predictGenerated(trueInput, relationBound)
                        } else {
                            predictor.predict(NDList(trueInput)).singletonOrThrow()
                        }
                    requireFiniteScores(trueScores)
                    trueScores2d = trueScores.reshape(batch.batchSize.toLong(), 1)
                    countBetter = manager.zeros(Shape(batch.batchSize.toLong()), DataType.INT64)
                    val chunkSize = maxOf(1, entityChunkSize)
                    var chunkStart = 0
                    while (chunkStart < numEntitiesInt) {
                        val chunkEnd = minOf(chunkStart + chunkSize, numEntitiesInt)
                        val entityChunk =
                            manager
                                .arange(chunkStart, chunkEnd, 1, DataType.INT64)
                                .use { it.reshape((chunkEnd - chunkStart).toLong(), 1) }
                        entityChunk.use {
                            buildChunkInput(batch.basePair, entityChunk).use { chunkInput ->
                                val prediction =
                                    if (relationBound != null) {
                                        predictGenerated(chunkInput.modelInput, relationBound)
                                    } else {
                                        predictor.predict(NDList(chunkInput.modelInput)).singletonOrThrow()
                                    }
                                prediction.use {
                                    prediction.reshape(batch.batchSize.toLong(), (chunkEnd - chunkStart).toLong()).use { scores ->
                                        requireFiniteScores(scores)
                                        accumulateBetter(countBetter, scores, trueScores2d, batch.trueEntityCol, batch.trueIds, chunkStart)
                                    }
                                }
                            }
                        }
                        chunkStart = chunkEnd
                    }
                    val ranksNd = countBetter.add(1)
                    try {
                        val batchRanks = ranksNd.toLongArray()
                        for (rank in batchRanks) {
                            ranks[outIndex++] = rank.toInt()
                        }
                    } finally {
                        ranksNd.close()
                    }
                } finally {
                    countBetter?.close()
                    trueScores2d?.close()
                    trueScores?.close()
                    trueInput?.close()
                }
            }
            start = end
        }
        return if (outIndex == totalSize) ranks else ranks.copyOf(outIndex)
    }

    /**
     * Compute standard link-prediction metrics from a list of ranks.
     *
     * @param ranks List of 1-based ranks where each element is the rank of the true entity for a query.
     * @return A map with keys:
     *  - "HIT@1": proportion of ranks <= 1,
     *  - "HIT@3": proportion of ranks <= 3,
     *  - "HIT@10": proportion of ranks <= 10,
     *  - "HIT@100": proportion of ranks <= 100,
     *  - "MRR": mean reciprocal rank (mean of 1 / rank).
     */
    protected open fun computeMetrics(ranks: IntArray): Map<String, Float> {
        val total = ranks.size.toFloat()
        if (total == 0f) {
            return mapOf(
                "HIT@1" to 0f,
                "HIT@3" to 0f,
                "HIT@10" to 0f,
                "HIT@100" to 0f,
                "MRR" to 0f,
            )
        }
        var hit1 = 0
        var hit3 = 0
        var hit10 = 0
        var hit100 = 0
        var mrr = 0.0
        for (rank in ranks) {
            if (rank <= 1) hit1++
            if (rank <= 3) hit3++
            if (rank <= 10) hit10++
            if (rank <= 100) hit100++
            mrr += 1.0 / rank
        }
        return mapOf(
            "HIT@1" to hit1 / total,
            "HIT@3" to hit3 / total,
            "HIT@10" to hit10 / total,
            "HIT@100" to hit100 / total,
            "MRR" to (mrr / total).toFloat(),
        )
    }

    /**
     * Compute standard evaluation metrics for tail (object) prediction over the evaluator's input triples.
     *
     * If filtered evaluation is enabled on this ResultEval instance, metrics are computed using filtered ranks.
     *
     * @return A map with keys "HIT@1", "HIT@3", "HIT@10", "HIT@100", and "MRR". "HIT@k" is the proportion of examples
     *   whose rank is less than or equal to k; "MRR" is the mean reciprocal rank (mean of 1/rank).
     */
    fun getTailResult(): Map<String, Float> = computeMetrics(tailRanks())

    private fun tailRanks(): IntArray {
        require(numEntities <= Int.MAX_VALUE.toLong()) {
            "numEntities exceeds Int.MAX_VALUE; ResultEval uses Int indexing (numEntities=$numEntities)."
        }
        val evalBatchSize = maxOf(1, RESULT_EVAL_BATCH_SIZE)
        val entityChunkSize = maxOf(1, RESULT_EVAL_ENTITY_CHUNK_SIZE)

        val buildBatch = { start: Int, end: Int ->
            val batchSize = end - start
            val headArr = LongArray(batchSize)
            val relArr = LongArray(batchSize)
            val tailIds = IntArray(batchSize)
            for (i in 0 until batchSize) {
                val triple = inputList[start + i]
                validateEvaluationTriple(triple)
                headArr[i] = triple[0]
                relArr[i] = triple[1]
                tailIds[i] = triple[2].toInt()
            }
            val relationUpperBound = relArr.maxOrNull()!! + 1
            (predictor as? TriplePredictor)?.validateBounds(TripleIdBounds(numEntities, relationUpperBound))
            val headRel = manager.zeros(Shape(batchSize.toLong(), 2), DataType.INT64)
            val headCol = manager.create(headArr)
            val relCol = manager.create(relArr)
            headRel.set(col0Index, headCol)
            headRel.set(col1Index, relCol)
            val trueTailCol =
                manager
                    .create(LongArray(batchSize) { tailIds[it].toLong() })
                    .use { it.reshape(batchSize.toLong(), 1) }
            EvalBatch(
                basePair = headRel,
                trueIds = tailIds,
                trueEntityCol = trueTailCol,
                batchSize = batchSize,
                closeables = listOf(trueTailCol, headRel, headCol, relCol),
            ).also { it.relationUpperBound = relationUpperBound }
        }

        val ranks =
            computeRanks(
                evalBatchSize,
                entityChunkSize,
                EvalMode.TAIL,
                buildBatch,
            )

        return applyFilteredRanks(ranks, EvalMode.TAIL)
    }

    /**
     * Computes evaluation metrics for head prediction.
     *
     * @return A map containing the evaluation metrics: HIT@1, HIT@3, HIT@10, HIT@100, and MRR.
     */
    fun getHeadResult(): Map<String, Float> = computeMetrics(headRanks())

    private fun headRanks(): IntArray {
        require(numEntities <= Int.MAX_VALUE.toLong()) {
            "numEntities exceeds Int.MAX_VALUE; ResultEval uses Int indexing (numEntities=$numEntities)."
        }
        val evalBatchSize = maxOf(1, RESULT_EVAL_BATCH_SIZE)
        val entityChunkSize = maxOf(1, RESULT_EVAL_ENTITY_CHUNK_SIZE)

        val buildBatch = { start: Int, end: Int ->
            val batchSize = end - start
            val relArr = LongArray(batchSize)
            val tailArr = LongArray(batchSize)
            val headIds = IntArray(batchSize)
            for (i in 0 until batchSize) {
                val triple = inputList[start + i]
                validateEvaluationTriple(triple)
                relArr[i] = triple[1]
                tailArr[i] = triple[2]
                headIds[i] = triple[0].toInt()
            }
            val relationUpperBound = relArr.maxOrNull()!! + 1
            (predictor as? TriplePredictor)?.validateBounds(TripleIdBounds(numEntities, relationUpperBound))
            val relTail = manager.zeros(Shape(batchSize.toLong(), 2), DataType.INT64)
            val relCol = manager.create(relArr)
            val tailCol = manager.create(tailArr)
            relTail.set(col0Index, relCol)
            relTail.set(col1Index, tailCol)
            val trueHeadCol =
                manager
                    .create(LongArray(batchSize) { headIds[it].toLong() })
                    .use { it.reshape(batchSize.toLong(), 1) }
            EvalBatch(
                basePair = relTail,
                trueIds = headIds,
                trueEntityCol = trueHeadCol,
                batchSize = batchSize,
                closeables = listOf(trueHeadCol, relTail, relCol, tailCol),
            ).also { it.relationUpperBound = relationUpperBound }
        }

        val ranks =
            computeRanks(
                evalBatchSize,
                entityChunkSize,
                EvalMode.HEAD,
                buildBatch,
            )

        return applyFilteredRanks(ranks, EvalMode.HEAD)
    }

    internal fun complExMetrics(): Map<String, Double> {
        val ranks = headRanks() + tailRanks()
        require(ranks.isNotEmpty()) { "ComplEx evaluation needs at least one triple." }
        return mapOf(
            "MRR" to ranks.sumOf { 1.0 / it } / ranks.size,
            "Hits@1" to ranks.count { it <= 1 }.toDouble() / ranks.size,
            "Hits@3" to ranks.count { it <= 3 }.toDouble() / ranks.size,
            "Hits@10" to ranks.count { it <= 10 }.toDouble() / ranks.size,
        )
    }

    internal fun linkPredictionSummary(): Map<String, Double> {
        val heads = headRanks()
        val tails = tailRanks()
        val queryCount = heads.size.toLong() + tails.size
        require(queryCount > 0) { "Link prediction requires evaluation triples." }
        val totalRank = heads.sumOf { it.toLong() } + tails.sumOf { it.toLong() }
        val hits = heads.count { it <= 10 }.toLong() + tails.count { it <= 10 }
        return mapOf("MR" to totalRank.toDouble() / queryCount, "Hits@10" to hits.toDouble() / queryCount)
    }

    internal fun meanRank(): Double = (headRanks().average() + tailRanks().average()) / 2

    /**
     * Releases resources held by this evaluator by closing its NDManager.
     */
    override fun close() {
        manager.close()
    }
}
