package jp.live.ugai.tugraph.train

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.Trainer
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.BATCH_SIZE
import jp.live.ugai.tugraph.BoxE
import jp.live.ugai.tugraph.COMPLEX_L2
import jp.live.ugai.tugraph.ComplEx
import jp.live.ugai.tugraph.DISTMULT_L2
import jp.live.ugai.tugraph.DistMult
import jp.live.ugai.tugraph.EVAL_EVERY
import jp.live.ugai.tugraph.HyperComplEx
import jp.live.ugai.tugraph.LineaRE
import jp.live.ugai.tugraph.NEGATIVE_SAMPLES
import jp.live.ugai.tugraph.QuatE
import jp.live.ugai.tugraph.RotatE
import jp.live.ugai.tugraph.SELF_ADVERSARIAL_TEMP
import jp.live.ugai.tugraph.TRANSE_MAX_EPOCHS
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.TransR
import jp.live.ugai.tugraph.TripleIdBounds
import jp.live.ugai.tugraph.TripleScoringBlock
import jp.live.ugai.tugraph.eval.NonFiniteTransEScore
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import jp.live.ugai.tugraph.readLongIds
import jp.live.ugai.tugraph.tripleIdCapacity
import jp.live.ugai.tugraph.withValidatedTripleIds
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.runBlocking
import java.util.Random
import java.util.concurrent.Executors
import java.util.concurrent.ThreadLocalRandom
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
    rotateSeed: Int? = null,
    lineareSeed: Int? = null,
) : java.io.Closeable {
    private val shuffleRandom = (rotateSeed ?: lineareSeed)?.toLong()?.let(::Random)
    private val triples: LongArray
    private val validatedBounds: TripleIdBounds
    private val transE = trainer.model.block as? TransE
    private val transEBatchIndices: IntArray?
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
            if (transE == null) {
                relCounts[rel] = (relCounts[rel] ?: 0) + 1
                headSets.getOrPut(rel) { mutableSetOf() }.add(head)
                tailSets.getOrPut(rel) { mutableSetOf() }.add(tail)
            }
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
        sampler =
            NegativeSampler(
                numOfEntities,
                bernoulliProb,
                inputSet,
                filteredCorruptions = transE == null,
                directionalSeed = (rotateSeed ?: lineareSeed)?.toLong(),
            )
        val usable =
            when {
                transE != null -> inputList
                distMult != null -> inputList.filter(sampler::hasBothCorruptions)
                else -> inputList.filter(sampler::hasNegative)
            }
        transEBatchIndices = transE?.let { IntArray(totalTriples) { it } }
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
    private fun defaultBatchSize(): Int =
        when (val block = trainer.model.block) {
            is RotatE -> block.batchSize
            is BoxE -> block.batchSize
            else -> BATCH_SIZE
        }

    fun training() = training(defaultBatchSize())

    fun training(batchSize: Int) = train(batchSize, epoch)

    internal fun trainingWithValidation(shouldStop: (Int) -> Boolean) = train(BATCH_SIZE, epoch, shouldStop)

    /**
     * Selects the TransE parameters with the lowest raw mean validation rank.
     * Patience counts consecutive validation checks without a strict improvement.
     */
    fun training(
        validationTriples: List<LongArray>,
        patience: Int = 5,
    ) {
        val block = requireNotNull(transE) { "Mean-rank early stopping is supported for TransE." }
        validateInputs()
        require(epoch > 0 && patience > 0) { "Epochs and validation patience must be positive." }
        require(validationTriples.isNotEmpty()) { "TransE early stopping requires validation triples." }
        for (row in validationTriples) {
            require(row.size.toLong() == TRIPLE) { "Validation rows must contain three IDs." }
            val (head, relation, tail) = row
            require(head in 0 until numOfEntities && relation in 0 until block.numEdge && tail in 0 until numOfEntities) {
                "Validation triple must use the model's entity and relation IDs: ${row.contentToString()}."
            }
            require(TripleKey(head, relation, tail) !in inputSet) {
                "Validation triple also appears in the training set: ${row.contentToString()}."
            }
        }

        val entities = block.getEntities()
        val relations = block.getEdges()
        manager.newSubManager().use { snapshots ->
            val bestEntities = entities.duplicate().also { it.attach(snapshots) }
            val bestRelations = relations.duplicate().also { it.attach(snapshots) }
            val allRows = NDIndex(":")
            var bestRank = Double.POSITIVE_INFINITY
            var bestEpoch = 0
            var checksWithoutImprovement = 0
            trainer.model.newPredictor(NoopTranslator(), entities.device).use { predictor ->
                train(BATCH_SIZE, minOf(epoch, TRANSE_MAX_EPOCHS), shouldStop = { epochIndex ->
                    val rank =
                        try {
                            ResultEvalTransE(
                                validationTriples,
                                snapshots.newSubManager(),
                                predictor,
                                numOfEntities,
                                block,
                                checkFiniteScores = true,
                            ).use { it.meanRank() }
                        } catch (e: NonFiniteTransEScore) {
                            logger.warn("Skipping TransE checkpoint at epoch {}: {}", epochIndex, e.message)
                            Double.POSITIVE_INFINITY
                        }
                    if (rank.isFinite()) {
                        logger.info("TransE epoch {} raw validation mean rank: {}", epochIndex, rank)
                        trainer.metrics?.addMetric("validation_mean_rank", rank)
                    }
                    if (rank < bestRank) {
                        bestRank = rank
                        bestEpoch = epochIndex
                        checksWithoutImprovement = 0
                        bestEntities.set(allRows, entities)
                        bestRelations.set(allRows, relations)
                    } else {
                        checksWithoutImprovement++
                    }
                    checksWithoutImprovement >= patience
                })
            }
            check(bestEpoch > 0) { "No TransE checkpoint had finite validation scores." }
            entities.set(allRows, bestEntities)
            relations.set(allRows, bestRelations)
            logger.info("Restored TransE parameters from epoch {} (raw validation mean rank {}).", bestEpoch, bestRank)
        }
    }

    internal fun training(onEpoch: (Int) -> Unit) = train(defaultBatchSize(), epoch, onEpoch = onEpoch)

    private fun train(
        batchSize: Int,
        maxEpochs: Int,
        shouldStop: ((Int) -> Boolean)? = null,
        onEpoch: (Int) -> Unit = {},
    ) {
        validateInputs()
        require(batchSize > 0) { "Batch size must be positive." }
        val plan = buildTrainingPlan(batchSize)
        if (prefetchNegatives && plan.numTriplesInt > plan.batchSize) {
            // The caller can be on Dispatchers.Default. Sampling must have an independent worker.
            Executors
                .newSingleThreadExecutor { work -> Thread(work, "tugraph-negative-prefetch") }
                .asCoroutineDispatcher()
                .use { worker -> trainEpochs(plan, maxEpochs, shouldStop, onEpoch, worker) }
        } else {
            trainEpochs(plan, maxEpochs, shouldStop, onEpoch, null)
        }
    }

    private fun trainEpochs(
        plan: TrainingPlan,
        maxEpochs: Int,
        shouldStop: ((Int) -> Boolean)?,
        onEpoch: (Int) -> Unit,
        worker: CoroutineDispatcher?,
    ) {
        val state = TrainingState()
        val logEvery = maxOf(1, maxEpochs / 500L)
        val updatesPerEpoch = (plan.numTriplesInt - 1) / plan.batchSize + 1
        val samplesPerEpoch =
            if (transE != null) updatesPerEpoch.toLong() * plan.batchSize else numOfTriples
        for (epochIndex in 1..maxEpochs) {
            val epochLoss = trainEpoch(plan, state, epochIndex, worker)
            val trainAvg = epochLoss / samplesPerEpoch
            val checkValidation = epochIndex % plan.evalEvery == 0 || epochIndex == maxEpochs
            if (checkValidation && shouldStop == null) {
                state.lastValidate =
                    evaluateEpochLoss(plan, epochIndex)
            }
            maybeLogEpoch(epochIndex, trainAvg, logEvery)
            _lossList.add(epochLoss)
            reportMetrics(trainAvg, state.lastValidate)
            trainer.notifyListeners { listener -> listener.onEpoch(trainer) }
            onEpoch(epochIndex)
            if (checkValidation && shouldStop?.invoke(epochIndex) == true) break
        }
    }

    private fun validateInputs() {
        val numTriplesInt = numOfTriples.toInt()
        require(numTriplesInt > 0) { "No triples with valid negative candidates are available for training." }
        transE?.let { block ->
            val device = trainer.devices.singleOrNull()
            require(device == manager.device && device == block.getEntities().device && device == block.getEdges().device) {
                "TransE training requires one device shared by the trainer, batches, and embedding parameters."
            }
        }
    }

    private fun buildTrainingPlan(requestedBatchSize: Int): TrainingPlan {
        val batchSize =
            when {
                distMult != null -> (numOfTriples.toInt() - 1) / DISTMULT_BATCHES_PER_EPOCH + 1
                transE != null -> minOf(requestedBatchSize, numOfTriples.toInt())
                else -> requestedBatchSize
            }
        val evalEvery = maxOf(1, EVAL_EVERY)
        val numNegatives =
            when {
                distMult != null -> 2
                transE != null -> 1
                trainer.model.block is RotatE -> (trainer.model.block as RotatE).numNegatives
                trainer.model.block is BoxE -> (trainer.model.block as BoxE).numNegatives
                trainer.model.block is LineaRE -> (trainer.model.block as LineaRE).numNegatives
                else -> maxOf(1, NEGATIVE_SAMPLES)
            }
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
                is RotatE, is QuatE, is DistMult -> true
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
                is TransR -> true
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
        val lineare: LineaREDirectionalBatch?,
    )

    private fun prepareBatch(
        plan: TrainingPlan,
        batch: IntRange,
        corruptHead: Boolean?,
        checkCancelled: () -> Unit = {},
    ): PreparedBatch {
        val start = batch.first
        val end = batch.last + 1
        val positives =
            if (transEBatchIndices != null) {
                sampleTransEBatch(transEBatchIndices, plan.batchSize)
            } else {
                triples.copyOfRange(start * TRIPLE.toInt(), end * TRIPLE.toInt())
            }
        val negatives =
            when {
                transE != null -> {
                    sampler.sampleTransECorruptionsHost(positives, checkCancelled)
                }

                distMult != null -> {
                    sampler.samplePairedHost(positives, checkCancelled)
                }

                else -> {
                    sampler
                        .sampleHost(
                            positives,
                            plan.numNegatives,
                            plan.useBernoulli,
                            keepBernoulliSide = plan.adapter.block is TransR,
                            corruptHead = corruptHead,
                            checkCancelled = checkCancelled,
                        )
                }
            }
        val lineare =
            if ((plan.adapter.block as? LineaRE)?.reuseDirectionalScores == true) {
                LineaREDirectionalBatch.pack(positives, negatives, plan.numNegatives)
            } else {
                null
            }
        return PreparedBatch(start, end, positives, negatives, lineare)
    }

    private fun trainEpoch(
        plan: TrainingPlan,
        state: TrainingState,
        epochIndex: Int,
        worker: CoroutineDispatcher?,
    ): Float {
        if (plan.adapter.block is RotatE || plan.adapter.block is LineaRE) shuffleTrainingTriples()
        val batchesPerEpoch = (plan.numTriplesInt - 1) / plan.batchSize + 1
        val firstBatch = (epochIndex - 1L) * batchesPerEpoch
        if (worker != null) return trainPrefetchedEpoch(plan, state, firstBatch, worker)
        var epochLoss = 0f
        for ((index, batch) in epochBatches(plan).withIndex()) {
            epochLoss += trainAndStep(plan, state, prepareBatch(plan, batch, plan.alternatingHeadBatch(firstBatch + index)))
        }
        return epochLoss
    }

    private fun trainPrefetchedEpoch(
        plan: TrainingPlan,
        state: TrainingState,
        firstBatch: Long,
        worker: CoroutineDispatcher,
    ): Float =
        runBlocking {
            var epochLoss = 0f
            val batches = epochBatches(plan).iterator()
            val first = batches.next()
            var nextIndex = firstBatch

            fun prefetch(
                rows: IntRange,
                index: Long,
            ) = async(worker) { prepareBatch(plan, rows, plan.alternatingHeadBatch(index)) { ensureActive() } }
            var pending = prefetch(first, nextIndex++)
            while (true) {
                val batch = pending.await()
                val next = if (batches.hasNext()) batches.next() else null
                if (next != null) pending = prefetch(next, nextIndex++)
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
        transE?.normalize()
        val loss = trainBatch(plan, state, batch)
        stepAndPostUpdate(plan, batch.start, batch.end)
        return loss
    }

    private fun shuffleTrainingTriples() {
        val random = shuffleRandom ?: ThreadLocalRandom.current()
        for (row in (numOfTriples.toInt() - 1) downTo 1) {
            val other = random.nextInt(row + 1)
            for (column in 0 until TRIPLE.toInt()) {
                val left = row * TRIPLE.toInt() + column
                val right = other * TRIPLE.toInt() + column
                val id = triples[left]
                triples[left] = triples[right]
                triples[right] = id
            }
        }
    }

    private fun TrainingPlan.alternatingHeadBatch(batch: Long): Boolean? =
        when (adapter.block) {
            is RotatE, is LineaRE -> batch % 2 == 0L
            else -> null
        }

    /** Draws a fresh minibatch without replacement using a partial Fisher–Yates shuffle. */
    private fun sampleTransEBatch(
        indices: IntArray,
        batchSize: Int,
    ): LongArray {
        val random = ThreadLocalRandom.current()
        val rows = LongArray(batchSize * TRIPLE.toInt())
        for (i in 0 until batchSize) {
            val selected = random.nextInt(i, indices.size)
            val rowIndex = indices[selected]
            indices[selected] = indices[i]
            indices[i] = rowIndex
            _inputList[rowIndex].copyInto(rows, i * TRIPLE.toInt())
        }
        return rows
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
            val sample = batchManager.create(positives, Shape(positives.size / TRIPLE, TRIPLE))
            val negativeSample by lazy(LazyThreadSafetyMode.NONE) {
                batchManager.create(negatives, Shape(negatives.size / TRIPLE, TRIPLE))
            }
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
                    val scores =
                        batch.lineare?.let { trainer.forward(it.inputs(batchManager)) }
                            ?: scoreBatch(plan, sample, negativeSample, training = true)
                    scores.use { f0 ->
                        f0.forEach { it.attach(batchManager) }
                        val pos = f0[0]
                        val neg =
                            f0[1].reshape(pos.shape[0], plan.numNegatives.toLong()).also {
                                it.attach(batchManager)
                            }
                        val batchLoss =
                            if (distMult != null) {
                                losses.computeDistMultLoss(pos, neg, f0)
                            } else if (plan.useMatryoshka) {
                                val block = plan.adapter.block
                                if (block is RotatE && f0.size == 4) {
                                    rotateReusedMatryoshkaLoss(block, f0, plan.numNegatives)
                                } else {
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
                                    gc
                                        .backward(
                                            if (usesSummedLoss(plan)) lossSum else meanLoss,
                                        )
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
    private fun evaluateEpochLoss(
        plan: TrainingPlan,
        epochIndex: Int,
    ): Float {
        val batchesPerEpoch = (plan.numTriplesInt - 1) / plan.batchSize + 1
        val firstBatch = (epochIndex - 1L) * batchesPerEpoch
        var lossSum = 0f
        for (batch in epochBatches(plan)) {
            val start = batch.first
            val end = batch.last + 1
            manager.newSubManager().use { batchManager ->
                val ids = triples.copyOfRange(start * TRIPLE.toInt(), end * TRIPLE.toInt())
                val sample = batchManager.create(ids, Shape((end - start).toLong(), TRIPLE))
                val negativeSample =
                    sampleNegatives(batchManager, ids, plan, plan.alternatingHeadBatch(firstBatch + start.toLong() / plan.batchSize))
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
                    scoreBatch(plan, sample, negativeSample, training = false).use { f0 ->
                        f0.forEach { it.attach(batchManager) }
                        val pos = f0[0]
                        val neg =
                            f0[1].reshape(pos.shape[0], plan.numNegatives.toLong()).also {
                                it.attach(batchManager)
                            }
                        val batchLoss =
                            if (distMult != null) {
                                losses.computeDistMultLoss(pos, neg, f0)
                            } else if (plan.useMatryoshka) {
                                val block = plan.adapter.block
                                if (block is RotatE && f0.size == 4) {
                                    rotateReusedMatryoshkaLoss(block, f0, plan.numNegatives)
                                } else {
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
        corruptHead: Boolean?,
    ): NDArray =
        when {
            transE != null -> {
                sampler.sampleTransECorruptions(manager, ids)
            }

            distMult != null -> {
                sampler.samplePaired(manager, ids)
            }

            else -> {
                sampler.sample(
                    manager,
                    ids,
                    plan.numNegatives,
                    plan.useBernoulli,
                    corruptHead = corruptHead,
                    keepBernoulliSide = plan.adapter.block is TransR,
                )
            }
        }

    private fun scoreBatch(
        plan: TrainingPlan,
        sample: NDArray,
        negativeSample: NDArray,
        training: Boolean,
    ): NDList =
        withValidatedBatch(sample, negativeSample) {
            val inputs =
                if (distMult != null && plan.useMatryoshka) {
                    distMult.nestedTrainingInputs(sample, negativeSample)
                } else {
                    NDList(sample, negativeSample)
                }
            if (training) trainer.forward(inputs) else trainer.evaluate(inputs)
        }

    private fun computeBatchLoss(
        plan: TrainingPlan,
        pos: NDArray,
        neg: NDArray,
    ): NDArray =
        when (val block = plan.adapter.block) {
            is RotatE -> rotateLoss(block, pos, neg)
            is TripleScoringBlock -> block.trainingLoss(pos, neg)
            else -> null
        } ?: losses.computeLossFromScores(pos, neg, plan.useSimilarityLoss, plan.useSelfAdversarial, plan.higherIsBetter)

    private fun usesSummedLoss(plan: TrainingPlan): Boolean =
        transE != null || distMult != null || plan.adapter.block is TransR ||
            (plan.adapter.block as? TripleScoringBlock)?.sumRankingLoss == true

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
                val block = plan.adapter.block as? TripleScoringBlock
                block?.trainingPenalty()?.let { value ->
                    // The scalar penalty contributes once when the model sums the per-example loss.
                    if (block.sumRankingLoss) value.use { it.div(loss.size()) } else value
                }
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
