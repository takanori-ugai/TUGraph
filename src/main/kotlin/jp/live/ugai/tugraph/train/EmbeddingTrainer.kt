package jp.live.ugai.tugraph.train

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.Trainer
import jp.live.ugai.tugraph.BATCH_SIZE
import jp.live.ugai.tugraph.COMPLEX_L2
import jp.live.ugai.tugraph.ComplEx
import jp.live.ugai.tugraph.DISTMULT_L2
import jp.live.ugai.tugraph.DistMult
import jp.live.ugai.tugraph.EVAL_EVERY
import jp.live.ugai.tugraph.HyperComplEx
import jp.live.ugai.tugraph.NEGATIVE_SAMPLES
import jp.live.ugai.tugraph.QuatE
import jp.live.ugai.tugraph.RotatE
import jp.live.ugai.tugraph.SELF_ADVERSARIAL_TEMP
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.TransR
import jp.live.ugai.tugraph.TripleIdBounds
import jp.live.ugai.tugraph.TripleScoringBlock
import jp.live.ugai.tugraph.readLongIds
import jp.live.ugai.tugraph.tripleIdCapacity
import jp.live.ugai.tugraph.withValidatedTripleIds
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.runBlocking
import java.util.concurrent.Executors
import kotlin.math.min

/**
 * Orchestrates training for a knowledge-graph embedding model.
 *
 * @param manager NDManager used to allocate and own training arrays.
 * @param rawTriples NDArray containing training triples (shape [numTriples, 3] or flat multiple of 3).
 * @param numOfEntities Number of entities in the dataset.
 * @param trainer DJL trainer configured with the model and optimizer.
 * @param epoch Number of epochs to train.
 * @param enableMatryoshka Enables Matryoshka loss for supported blocks when true.
 * @param prefetchNegatives Prepares the next batch on a CPU worker while the current batch trains.
 */
class EmbeddingTrainer(
    private val manager: NDManager,
    rawTriples: NDArray,
    private val numOfEntities: Long,
    private val trainer: Trainer,
    private val epoch: Int,
    private val enableMatryoshka: Boolean = false,
    private val prefetchNegatives: Boolean = System.getenv("TUGRAPH_PREFETCH_NEGATIVES")?.toBoolean() ?: true,
) : java.io.Closeable {
    private val triples: LongArray
    private val validatedBounds: TripleIdBounds
    private val distMult = trainer.model.block as? DistMult

    private val logger = org.slf4j.LoggerFactory.getLogger(EmbeddingTrainer::class.java)

    /** Per-epoch loss values collected during training. */
    private val _lossList = mutableListOf<Float>()
    val lossList: List<Float> get() = _lossList
    private val numOfTriples: Long

    /** Materialized triples used for negative sampling. */
    private val _inputList = mutableListOf<LongArray>()
    val inputList: List<LongArray> get() = _inputList
    private val inputSet: Set<TripleKey>

    private val bernoulliProb: Map<Long, Float>
    private val sampler: NegativeSampler
    private val losses = EmbeddingLosses(trainer)

    init {
        val capacity = tripleIdCapacity(trainer.model.block)
        require(capacity == null || numOfEntities <= capacity.entities) { "Entity count exceeds model capacity." }
        val numRelations = capacity?.relations ?: Long.MAX_VALUE
        require(rawTriples.size() % TRIPLE == 0L) { "Input must contain complete triples." }
        require(rawTriples.dataType == DataType.INT64 || rawTriples.dataType == DataType.INT32) { "Triple IDs must be integers." }
        val tripleCount = rawTriples.size() / TRIPLE
        require(rawTriples.size() <= Int.MAX_VALUE.toLong()) {
            "Dataset exceeds host array indexing capacity (numOfTriples=$tripleCount)."
        }
        // Own a host snapshot: the negative sampler needs these IDs anyway, and callers may mutate rawTriples.
        val flat = rawTriples.readLongIds()
        val totalTriples = tripleCount.toInt()
        var maxRelation = -1L
        val relCounts = mutableMapOf<Long, Int>()
        val headSets = mutableMapOf<Long, MutableSet<Long>>()
        val tailSets = mutableMapOf<Long, MutableSet<Long>>()
        val inputSetMutable = HashSet<TripleKey>(totalTriples * 2)

        var idx = 0
        repeat(totalTriples) {
            val head = flat[idx]
            val rel = flat[idx + 1]
            val tail = flat[idx + 2]
            idx += 3
            require(head in 0 until numOfEntities && tail in 0 until numOfEntities) { "Entity ID out of range." }
            require(rel in 0 until numRelations) { "Relation ID out of range." }
            maxRelation = maxOf(maxRelation, rel)
            val triple = longArrayOf(head, rel, tail)
            _inputList.add(triple)
            inputSetMutable.add(TripleKey(head, rel, tail))
            relCounts[rel] = (relCounts[rel] ?: 0) + 1
            headSets.getOrPut(rel) { mutableSetOf() }.add(head)
            tailSets.getOrPut(rel) { mutableSetOf() }.add(tail)
        }
        validatedBounds = TripleIdBounds(numOfEntities, maxRelation + 1)
        inputSet = inputSetMutable
        bernoulliProb =
            relCounts.mapValues { (rel, count) ->
                val heads = headSets[rel]?.size ?: 1
                val tails = tailSets[rel]?.size ?: 1
                val tph = count.toFloat() / heads
                val hpt = count.toFloat() / tails
                tph / (tph + hpt)
            }
        sampler = NegativeSampler(numOfEntities, bernoulliProb, inputSet)
        val usable =
            if (distMult != null) inputList.filter(sampler::hasBothCorruptions) else inputList.filter(sampler::hasNegative)
        numOfTriples = usable.size.toLong()
        triples =
            if (usable.isEmpty() || usable.size == totalTriples) {
                flat
            } else {
                logger.warn("Skipping {} triples without the required negative candidates.", totalTriples - usable.size)
                LongArray(usable.size * TRIPLE.toInt()).also { filtered ->
                    usable.forEachIndexed { index, row -> row.copyInto(filtered, index * TRIPLE.toInt()) }
                }
            }
    }

    /**
     * Trains the embedding model for the configured number of epochs.
     *
     * The loop batches triples, generates negatives, computes the configured loss, and updates parameters.
     * It also tracks metrics, applies post-update normalization/projection when needed, and logs anomalies.
     */
    fun training() = training(BATCH_SIZE)

    fun training(batchSize: Int) = train(batchSize)

    internal fun trainingWithValidation(shouldStop: (Int) -> Boolean) = train(BATCH_SIZE, shouldStop)

    private fun train(
        batchSize: Int,
        shouldStop: ((Int) -> Boolean)? = null,
    ) {
        validateInputs()
        require(batchSize > 0) { "Batch size must be positive." }
        val plan = buildTrainingPlan(batchSize)
        if (prefetchNegatives && plan.numTriplesInt > plan.batchSize) {
            // The caller can be on Dispatchers.Default. Sampling must have an independent worker.
            Executors
                .newSingleThreadExecutor { work -> Thread(work, "tugraph-negative-prefetch") }
                .asCoroutineDispatcher()
                .use { worker -> trainEpochs(plan, shouldStop, worker) }
        } else {
            trainEpochs(plan, shouldStop, null)
        }
    }

    private fun trainEpochs(
        plan: TrainingPlan,
        shouldStop: ((Int) -> Boolean)?,
        worker: CoroutineDispatcher?,
    ) {
        val state = TrainingState()
        val logEvery = maxOf(1, epoch / 500L)
        for (epochIndex in 1..epoch) {
            val epochLoss = trainEpoch(plan, state, worker)
            val trainAvg = epochLoss / numOfTriples
            val checkValidation = epochIndex % plan.evalEvery == 0 || epochIndex == epoch
            if (checkValidation && shouldStop == null) {
                state.lastValidate =
                    evaluateEpochLoss(plan)
            }
            maybeLogEpoch(epochIndex, trainAvg, logEvery)
            _lossList.add(epochLoss)
            reportMetrics(trainAvg, state.lastValidate)
            trainer.notifyListeners { listener -> listener.onEpoch(trainer) }
            if (checkValidation && shouldStop?.invoke(epochIndex) == true) break
        }
    }

    private fun validateInputs() {
        val numTriplesInt = numOfTriples.toInt()
        require(numTriplesInt > 0) { "No triples with valid negative candidates are available for training." }
    }

    private fun buildTrainingPlan(requestedBatchSize: Int): TrainingPlan {
        val batchSize = if (distMult != null) (numOfTriples.toInt() - 1) / DISTMULT_BATCHES_PER_EPOCH + 1 else requestedBatchSize
        val evalEvery = maxOf(1, EVAL_EVERY)
        val numNegatives = if (distMult != null) 2 else maxOf(1, NEGATIVE_SAMPLES)
        val numTriplesInt = numOfTriples.toInt()
        val adapter = ModelAdapter.from(trainer.model.block)
        val block = adapter.block
        val useSimilarityLoss =
            when (block) {
                is ComplEx -> true
                else -> false
            }
        val higherIsBetter =
            when (block) {
                is ComplEx, is DistMult, is QuatE, is HyperComplEx -> true
                is TripleScoringBlock -> block.higherIsBetter
                else -> false
            }
        val useSelfAdversarial =
            when (block) {
                is ComplEx -> true
                else -> false
            } &&
                SELF_ADVERSARIAL_TEMP > 0.0f
        val useMatryoshkaSupported =
            when (block) {
                is RotatE, is QuatE -> true
                else -> false
            }
        val useMatryoshka =
            if (enableMatryoshka) {
                if (!useMatryoshkaSupported && logger.isWarnEnabled) {
                    logger.warn("Matryoshka enabled for unsupported block {}.", block::class.simpleName)
                }
                useMatryoshkaSupported
            } else {
                false
            }
        val useBernoulli =
            when (block) {
                is TransE, is TransR -> true
                is TripleScoringBlock -> block.useBernoulliSampling
                else -> false
            }
        val regWeight =
            when (block) {
                is ComplEx -> COMPLEX_L2
                is DistMult -> DISTMULT_L2
                else -> 0.0f
            }
        return TrainingPlan(
            batchSize = batchSize,
            evalEvery = evalEvery,
            numNegatives = numNegatives,
            numTriplesInt = numTriplesInt,
            adapter = adapter,
            useSimilarityLoss = useSimilarityLoss,
            higherIsBetter = higherIsBetter,
            useSelfAdversarial = useSelfAdversarial,
            useMatryoshka = useMatryoshka,
            useBernoulli = useBernoulli,
            regWeight = regWeight,
        )
    }

    private data class PreparedBatch(
        val start: Int,
        val end: Int,
        val positives: LongArray,
        val negatives: LongArray,
    )

    private fun prepareBatch(
        plan: TrainingPlan,
        batch: IntRange,
        checkCancelled: () -> Unit = {},
    ): PreparedBatch {
        val start = batch.first
        val end = batch.last + 1
        val positives = triples.copyOfRange(start * TRIPLE.toInt(), end * TRIPLE.toInt())
        val negatives =
            if (distMult != null) {
                sampler.samplePairedHost(positives, checkCancelled)
            } else {
                sampler
                    .sampleHost(
                        positives,
                        plan.numNegatives,
                        plan.useBernoulli,
                        keepBernoulliSide = plan.adapter.block is TransR,
                        checkCancelled = checkCancelled,
                    )
            }
        return PreparedBatch(start, end, positives, negatives)
    }

    private fun trainEpoch(
        plan: TrainingPlan,
        state: TrainingState,
        worker: CoroutineDispatcher?,
    ): Float {
        if (worker != null) return trainPrefetchedEpoch(plan, state, worker)
        var epochLoss = 0f
        for (batch in epochBatches(plan)) {
            epochLoss += trainAndStep(plan, state, prepareBatch(plan, batch))
        }
        return epochLoss
    }

    private fun trainPrefetchedEpoch(
        plan: TrainingPlan,
        state: TrainingState,
        worker: CoroutineDispatcher,
    ): Float =
        runBlocking {
            var epochLoss = 0f
            val batches = epochBatches(plan).iterator()
            val first = batches.next()
            var pending = async(worker) { prepareBatch(plan, first) { ensureActive() } }
            while (true) {
                val batch = pending.await()
                val next = if (batches.hasNext()) batches.next() else null
                if (next != null) pending = async(worker) { prepareBatch(plan, next) { ensureActive() } }
                epochLoss += trainAndStep(plan, state, batch)
                if (next == null) break
            }
            epochLoss
        }

    private fun trainAndStep(
        plan: TrainingPlan,
        state: TrainingState,
        batch: PreparedBatch,
    ): Float {
        val loss = trainBatch(plan, state, batch)
        stepAndPostUpdate(plan, batch.start, batch.end)
        return loss
    }

    private fun epochBatches(plan: TrainingPlan): Sequence<IntRange> =
        sequence {
            var start = 0
            var batchesRemaining = min(DISTMULT_BATCHES_PER_EPOCH, plan.numTriplesInt)
            while (start < plan.numTriplesInt) {
                val remaining = plan.numTriplesInt - start
                val size = if (distMult != null) (remaining - 1) / batchesRemaining + 1 else min(plan.batchSize, remaining)
                val end = start + size
                yield(start until end)
                start = end
                batchesRemaining--
            }
        }

    private fun <T> withValidatedBatch(
        sample: NDArray,
        negatives: NDArray,
        action: () -> T,
    ): T = withValidatedTripleIds(trainer.model.block, validatedBounds, sample, negatives, action = action)

    private fun trainBatch(
        plan: TrainingPlan,
        state: TrainingState,
        batch: PreparedBatch,
    ): Float {
        val (start, end, positives, negatives) = batch
        var batchLossSum = 0f
        manager.newSubManager().use { batchManager ->
            val sample = batchManager.create(positives, Shape((end - start).toLong(), TRIPLE))
            val negativeSample = batchManager.create(negatives, Shape(negatives.size / TRIPLE, TRIPLE))
            trainer.newGradientCollector().use { gc ->
                if (plan.adapter is HyperComplExAdapter) {
                    val hyperBlock = plan.adapter.block
                    val lossResult =
                        withValidatedBatch(sample, negativeSample) {
                            losses.computeHyperComplExLossWithScores(
                                hyperBlock,
                                sample,
                                negativeSample,
                                plan.numNegatives,
                                training = true,
                            )
                        }
                    try {
                        lossResult.loss.use { lossValue ->
                            if (!state.firstNanReported && logger.isWarnEnabled) {
                                lossResult.posScores.isNaN().any().use { posNaNArr ->
                                    lossResult.negScores.isNaN().any().use { negNaNArr ->
                                        lossValue.isNaN().any().use { lossNaNArr ->
                                            val posNaN = posNaNArr.getBoolean()
                                            val negNaN = negNaNArr.getBoolean()
                                            val lossNaN = lossNaNArr.getBoolean()
                                            if (posNaN || negNaN || lossNaN) {
                                                logger.warn(
                                                    "NaN detected in batch {}:{} (posScores={}, negScores={}, loss={})",
                                                    start,
                                                    end,
                                                    posNaN,
                                                    negNaN,
                                                    lossNaN,
                                                )
                                                logger.warn("Sample: {}", sample)
                                                logger.warn("Negative sample: {}", negativeSample)
                                                state.firstNanReported = true
                                            }
                                        }
                                    }
                                }
                            }
                            lossValue.mean().use { meanLoss ->
                                val batchLoss = meanLoss.getFloat()
                                lossValue.sum().use { lossSum ->
                                    batchLossSum += lossSum.getFloat()
                                }
                                trainer.metrics?.addMetric("train_loss", batchLoss)
                                trainer.metrics?.addMetric("train_L1Loss", batchLoss)
                                val lossForBackward =
                                    if (hyperBlock.mixedPrecision) {
                                        meanLoss.mul(hyperBlock.lossScale)
                                    } else {
                                        meanLoss
                                    }
                                try {
                                    gc.backward(lossForBackward)
                                } finally {
                                    if (lossForBackward !== meanLoss) {
                                        lossForBackward.close()
                                    }
                                }
                                if (hyperBlock.mixedPrecision) {
                                    hyperBlock.unscaleGradients(hyperBlock.lossScale)
                                }
                            }
                        }
                    } finally {
                        lossResult.posScores.close()
                        lossResult.negScores.close()
                    }
                } else {
                    withValidatedBatch(sample, negativeSample) { trainer.forward(NDList(sample, negativeSample)) }.use { f0 ->
                        f0.forEach { it.attach(batchManager) }
                        val pos = f0[0]
                        val neg =
                            f0[1].reshape(pos.shape[0], plan.numNegatives.toLong()).also {
                                it.attach(batchManager)
                            }
                        val batchLoss =
                            if (distMult != null) {
                                losses.computeDistMultLoss(pos, neg)
                            } else if (plan.useMatryoshka) {
                                withValidatedBatch(sample, negativeSample) {
                                    losses.computeMatryoshkaLoss(
                                        plan.adapter.block,
                                        sample,
                                        negativeSample,
                                        plan.numNegatives,
                                        plan.useSimilarityLoss,
                                        plan.useSelfAdversarial,
                                        plan.higherIsBetter,
                                    )
                                }
                            } else {
                                computeBatchLoss(plan, pos, neg)
                            }
                        val lossValue = addTrainingPenalty(plan, batchLoss)
                        if (!state.firstNanReported && logger.isWarnEnabled) {
                            pos.isNaN().any().use { posNaNArr ->
                                neg.isNaN().any().use { negNaNArr ->
                                    lossValue.isNaN().any().use { lossNaNArr ->
                                        val posNaN = posNaNArr.getBoolean()
                                        val negNaN = negNaNArr.getBoolean()
                                        val lossNaN = lossNaNArr.getBoolean()
                                        if (posNaN || negNaN || lossNaN) {
                                            logger.warn(
                                                "NaN detected in batch {}:{} (pos={}, neg={}, loss={})",
                                                start,
                                                end,
                                                posNaN,
                                                negNaN,
                                                lossNaN,
                                            )
                                            logger.warn("Sample: {}", sample)
                                            logger.warn("Negative sample: {}", negativeSample)
                                            state.firstNanReported = true
                                        }
                                    }
                                }
                            }
                        }
                        try {
                            lossValue.mean().use { meanLoss ->
                                val batchLoss = meanLoss.getFloat()
                                lossValue.sum().use { lossSum ->
                                    batchLossSum += lossSum.getFloat()
                                    gc.backward(if (distMult != null || plan.adapter.block is TransR) lossSum else meanLoss)
                                }
                                trainer.metrics?.addMetric("train_loss", batchLoss)
                                trainer.metrics?.addMetric("train_L1Loss", batchLoss)
                            }
                        } finally {
                            lossValue.close()
                        }
                    }
                }
            }
        }
        return batchLossSum
    }

    private fun stepAndPostUpdate(
        plan: TrainingPlan,
        start: Int,
        end: Int,
    ) {
        val stepCompleted =
            try {
                trainer.step()
                true
            } catch (e: IllegalStateException) {
                // DJL throws an IllegalStateException with this message when gradients are all zeros (observed in 0.26.x).
                if (e.message?.contains("Gradient values are all zeros") == true) {
                    logger.debug("Skipping trainer.step() due to zero gradients in batch {}:{}", start, end)
                    false
                } else {
                    throw e
                }
            }
        if (stepCompleted) {
            plan.adapter.postUpdateHook()
        }
    }

    private fun maybeLogEpoch(
        epochIndex: Int,
        trainAvg: Float,
        logEvery: Long,
    ) {
        if (epochIndex % logEvery == 0L) {
            logger.debug("Epoch {} finished. (L2Loss: {})", epochIndex, trainAvg)
        }
    }

    private fun reportMetrics(
        trainAvg: Float,
        lastValidate: Float,
    ) {
        if (!lastValidate.isNaN()) {
            trainer.metrics?.addMetric("validate_loss", lastValidate)
            trainer.metrics?.addMetric("validate_L1Loss", lastValidate)
        }
        trainer.notifyListeners { listener ->
            if (listener is HingeLossLoggingListener) {
                listener.updateEvaluations(trainAvg, lastValidate)
            }
        }
    }

    /**
     * Releases resources held by this trainer by closing the underlying NDManager.
     *
     * After calling this method, NDArrays attached to this manager are invalid and must not be used.
     */
    override fun close() {
        manager.close()
    }

    /**
     * Computes the average loss over the provided triples using the current model and plan settings.
     *
     * Uses the same negative sampling and loss configuration as training, without gradient updates.
     *
     * @param plan Training settings used to evaluate the loss.
     * @return The average loss per triple.
     */
    private fun evaluateEpochLoss(plan: TrainingPlan): Float {
        var lossSum = 0f
        for (batch in epochBatches(plan)) {
            val start = batch.first
            val end = batch.last + 1
            manager.newSubManager().use { batchManager ->
                val ids = triples.copyOfRange(start * TRIPLE.toInt(), end * TRIPLE.toInt())
                val sample = batchManager.create(ids, Shape((end - start).toLong(), TRIPLE))
                val negativeSample = sampleNegatives(batchManager, ids, plan)
                if (plan.adapter is HyperComplExAdapter) {
                    val lossValue =
                        withValidatedBatch(sample, negativeSample) {
                            losses.computeHyperComplExLoss(
                                plan.adapter.block,
                                sample,
                                negativeSample,
                                plan.numNegatives,
                                training = false,
                            )
                        }
                    lossValue.use { lv ->
                        lv.sum().use { lossSumNd ->
                            lossSum += lossSumNd.getFloat()
                        }
                    }
                } else {
                    withValidatedBatch(sample, negativeSample) { trainer.evaluate(NDList(sample, negativeSample)) }.use { f0 ->
                        f0.forEach { it.attach(batchManager) }
                        val pos = f0[0]
                        val neg =
                            f0[1].reshape(pos.shape[0], plan.numNegatives.toLong()).also {
                                it.attach(batchManager)
                            }
                        val batchLoss =
                            if (distMult != null) {
                                losses.computeDistMultLoss(pos, neg)
                            } else if (plan.useMatryoshka) {
                                withValidatedBatch(sample, negativeSample) {
                                    losses.computeMatryoshkaLoss(
                                        plan.adapter.block,
                                        sample,
                                        negativeSample,
                                        plan.numNegatives,
                                        plan.useSimilarityLoss,
                                        plan.useSelfAdversarial,
                                        plan.higherIsBetter,
                                    )
                                }
                            } else {
                                computeBatchLoss(plan, pos, neg)
                            }
                        val lossValue = addTrainingPenalty(plan, batchLoss)
                        try {
                            lossValue.sum().use { lossSumNd ->
                                lossSum += lossSumNd.getFloat()
                            }
                        } finally {
                            lossValue.close()
                        }
                    }
                }
            }
        }
        return lossSum / plan.numTriplesInt
    }

    private fun sampleNegatives(
        manager: NDManager,
        ids: LongArray,
        plan: TrainingPlan,
    ): NDArray =
        if (distMult != null) {
            sampler.samplePaired(manager, ids)
        } else {
            sampler.sample(manager, ids, plan.numNegatives, plan.useBernoulli, keepBernoulliSide = plan.adapter.block is TransR)
        }

    private fun computeBatchLoss(
        plan: TrainingPlan,
        pos: NDArray,
        neg: NDArray,
    ): NDArray =
        (plan.adapter.block as? TripleScoringBlock)?.trainingLoss(pos, neg)
            ?: losses.computeLossFromScores(pos, neg, plan.useSimilarityLoss, plan.useSelfAdversarial, plan.higherIsBetter)

    private fun addTrainingPenalty(
        plan: TrainingPlan,
        loss: NDArray,
    ): NDArray {
        val penalty =
            if (plan.regWeight >
                0f
            ) {
                computeL2Reg(plan.regWeight, loss.size())
            } else {
                (plan.adapter.block as? TripleScoringBlock)?.trainingPenalty()
            }
        return if (penalty == null) loss else penalty.use { loss.use { scores -> scores.add(it) } }
    }

    private fun computeL2Reg(
        regWeight: Float,
        batchSize: Long,
    ): NDArray {
        distMult?.let { model ->
            // The penalty is distributed across the examples before the batch is summed.
            return model.getEdges().square().use { squares -> squares.sum().use { it.mul(regWeight / batchSize) } }
        }
        val block = trainer.model.block
        val pow0 =
            block.parameters
                .valueAt(0)
                .array
                .pow(2)
        val pow1 =
            block.parameters
                .valueAt(1)
                .array
                .pow(2)
        return try {
            pow0.sum().use { reg1 ->
                pow1.sum().use { reg2 ->
                    reg1.add(reg2).use { sum ->
                        sum.mul(regWeight)
                    }
                }
            }
        } finally {
            pow0.close()
            pow1.close()
        }
    }

    private companion object {
        const val DISTMULT_BATCHES_PER_EPOCH = 10
    }
}
