package jp.live.ugai.tugraph.eval

import ai.djl.inference.Predictor
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.RotatE
import jp.live.ugai.tugraph.rotateDistance

class ResultEvalRotatE(
    inputList: List<LongArray>,
    manager: NDManager,
    predictor: Predictor<NDList, NDList>,
    numEntities: Long,
    val rotatE: RotatE,
    higherIsBetter: Boolean = false,
    filtered: Boolean = false,
    knownTriples: Iterable<LongArray> = inputList,
    private val totalDimension: Long = 2 * rotatE.dim,
) : ResultEval(inputList, manager, predictor, numEntities, higherIsBetter, filtered, knownTriples) {
    override fun scoreKnownAnswers(
        input: NDArray,
        relationUpperBound: Long,
    ): NDArray =
        if (totalDimension == 2 * rotatE.dim) {
            super.scoreKnownAnswers(input, relationUpperBound)
        } else {
            rotatE.score(input, rotatE.getEntities(), rotatE.getEdges(), totalDimension)
        }

    override fun computeMetrics(ranks: IntArray): Map<String, Float> =
        super.computeMetrics(ranks) +
            mapOf(
                "MR" to if (ranks.isEmpty()) 0f else ranks.average().toFloat(),
                "HIT@3" to if (ranks.isEmpty()) 0f else ranks.count { it <= 3 }.toFloat() / ranks.size,
            )

    /**
     * Compute 1-based ranks for each evaluation triple using the RotatE scoring function.
     *
     * @param evalBatchSize Maximum number of triples to process in a single evaluation batch.
     * @param entityChunkSize Number of candidate entities to compare at once when computing ranks (used to chunk entity set).
     * @param mode Whether to score by replacing the head or the tail (EvalMode.HEAD or EvalMode.TAIL).
     * @param buildBatch Function that builds an EvalBatch for the half-open index range [start, end).
     * @return An IntArray of 1-based ranks corresponding to entries in `inputList`. Returns an empty array when `inputList` is empty.
     */
    protected override fun computeRanks(
        evalBatchSize: Int,
        entityChunkSize: Int,
        mode: EvalMode,
        buildBatch: (start: Int, end: Int) -> EvalBatch,
    ): IntArray {
        val totalSize = inputList.size
        if (totalSize == 0) {
            return IntArray(0)
        }
        val ranks = IntArray(totalSize)
        var outIndex = 0
        val entities = rotatE.getEntities()
        val edges = rotatE.getEdges()
        val embDim2 = entities.shape[1].toInt()
        require(embDim2 % 2 == 0) { "RotatE embeddings must have even dimension (found $embDim2)." }
        require(totalDimension in 2L..embDim2.toLong() && totalDimension % 2L == 0L)
        val halfDim = embDim2 / 2
        val width = totalDimension / 2
        val realIndex = NDIndex(":, 0:$width")
        val imagIndex = NDIndex(":, $halfDim:${halfDim + width}")
        val chunkSize = maxOf(1, entityChunkSize)
        val numEntitiesInt = numEntities.toInt()
        var start = 0
        while (start < totalSize) {
            val end = minOf(start + evalBatchSize, totalSize)
            val batch = buildBatch(start, end)
            batch.use {
                val basePair = batch.basePair
                val trueEntityCol = batch.trueEntityCol
                val batchSize = batch.batchSize
                manager.newSubManager().use { batchManager ->
                    val baseCol0 = basePair.get(col0Index).also { it.attach(batchManager) }
                    val baseCol1 = basePair.get(col1Index).also { it.attach(batchManager) }
                    val trueIdsFlat =
                        trueEntityCol.reshape(batchSize.toLong()).also { it.attach(batchManager) }
                    val relIds = if (mode == EvalMode.TAIL) baseCol1 else baseCol0
                    val fixedIds = if (mode == EvalMode.TAIL) baseCol0 else baseCol1
                    val rels = edges.get(relIds).also { it.attach(batchManager) }.get(realIndex)
                    val fixed = entities.get(fixedIds).also { it.attach(batchManager) }
                    val rCos = rels.cos().also { it.attach(batchManager) }
                    val rSin = rels.sin().also { it.attach(batchManager) }
                    val fRe = fixed.get(realIndex).also { it.attach(batchManager) }
                    val fIm = fixed.get(imagIndex).also { it.attach(batchManager) }
                    val trueEmb = entities.get(trueIdsFlat).also { it.attach(batchManager) }
                    val tRe = trueEmb.get(realIndex).also { it.attach(batchManager) }
                    val tIm = trueEmb.get(imagIndex).also { it.attach(batchManager) }
                    val headRe = if (mode == EvalMode.TAIL) fRe else tRe
                    val headIm = if (mode == EvalMode.TAIL) fIm else tIm
                    val tailRe = if (mode == EvalMode.TAIL) tRe else fRe
                    val tailIm = if (mode == EvalMode.TAIL) tIm else fIm
                    val rotRe = headRe.mul(rCos).sub(headIm.mul(rSin)).also { it.attach(batchManager) }
                    val rotIm = headRe.mul(rSin).add(headIm.mul(rCos)).also { it.attach(batchManager) }
                    val trueScore =
                        rotRe
                            .sub(tailRe)
                            .use { real ->
                                rotIm.sub(tailIm).use { imaginary ->
                                    rotateDistance(real, imaginary, intArrayOf(1))
                                }
                            }.use { it.reshape(batchSize.toLong(), 1) }
                    val countBetter = batchManager.zeros(Shape(batchSize.toLong()), DataType.INT64)
                    val rotReExp = rotRe.expandDims(1).also { it.attach(batchManager) }
                    val rotImExp = rotIm.expandDims(1).also { it.attach(batchManager) }
                    requireFiniteScores(trueScore)
                    val cosExp = rCos.expandDims(1).also { it.attach(batchManager) }
                    val sinExp = rSin.expandDims(1).also { it.attach(batchManager) }
                    val fixedReExp = fRe.expandDims(1).also { it.attach(batchManager) }
                    val fixedImExp = fIm.expandDims(1).also { it.attach(batchManager) }
                    var chunkStart = 0
                    while (chunkStart < numEntitiesInt) {
                        val chunkEnd = minOf(chunkStart + chunkSize, numEntitiesInt)
                        entities.get(NDIndex("$chunkStart:$chunkEnd, :")).use { entityChunk ->
                            batchManager.newSubManager().use { chunkManager ->
                                val eRe = entityChunk.get(realIndex).also { it.attach(chunkManager) }
                                val eIm = entityChunk.get(imagIndex).also { it.attach(chunkManager) }
                                val reExp = eRe.expandDims(0).also { it.attach(chunkManager) }
                                val imExp = eIm.expandDims(0).also { it.attach(chunkManager) }
                                val diffRe =
                                    if (mode == EvalMode.TAIL) {
                                        rotReExp.sub(reExp)
                                    } else {
                                        reExp.mul(cosExp).sub(imExp.mul(sinExp)).sub(fixedReExp)
                                    }.also { it.attach(chunkManager) }
                                val diffIm =
                                    if (mode == EvalMode.TAIL) {
                                        rotImExp.sub(imExp)
                                    } else {
                                        reExp.mul(sinExp).add(imExp.mul(cosExp)).sub(fixedImExp)
                                    }.also { it.attach(chunkManager) }
                                val scores = rotateDistance(diffRe, diffIm, intArrayOf(2))
                                scores.use { sc ->
                                    requireFiniteScores(sc)
                                    accumulateBetter(countBetter, sc, trueScore, trueEntityCol, batch.trueIds, chunkStart)
                                }
                            }
                        }
                        chunkStart = chunkEnd
                    }
                    val ranksNd = countBetter.add(1)
                    val batchRanks = ranksNd.toLongArray()
                    ranksNd.close()
                    for (rank in batchRanks) {
                        ranks[outIndex++] = rank.toInt()
                    }
                }
            }
            start = end
        }
        return if (outIndex == totalSize) ranks else ranks.copyOf(outIndex)
    }
}
