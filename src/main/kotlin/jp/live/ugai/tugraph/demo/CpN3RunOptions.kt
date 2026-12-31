package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.CpN3
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.train.TripleKey
import jp.live.ugai.tugraph.train.applyAdagradStep
import kotlin.random.Random

/** Settings for reciprocal CP with N3 regularization. */
data class CpN3RunOptions(
    val rank: Long = 200,
    val batchSize: Int = 100,
    val learningRate: Float = 0.1f,
    val regularization: Float = 0.05f,
    val initSize: Float = 0.001f,
) {
    init {
        require(rank > 0 && batchSize > 0) { "CP-N3 rank and batch size must be positive." }
        require(learningRate.isFinite() && learningRate > 0f) { "CP-N3 learning rate must be finite and positive." }
        require(regularization.isFinite() && regularization > 0f) { "CP-N3 regularization must be finite and positive." }
        require(initSize.isFinite() && initSize > 0f) { "CP-N3 initialization scale must be finite and positive." }
    }
}

internal fun runCpN3(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    reportTraining: Boolean,
    afterTraining: (Block, TriplesInfo) -> Unit,
): List<LinkPredictionResult> {
    val settings = options.cpN3 ?: CpN3RunOptions()
    val entities = Math.toIntExact(data.numEntities)
    // Bound the logits allocation without sampling any candidates.
    val batchSize = minOf(settings.batchSize, (2_000_000 / entities).coerceAtLeast(1))
    println("CP-N3 batch size: requested=${settings.batchSize}, effective=$batchSize")
    val block = CpN3(data.numEntities, data.numRelations, settings.rank, settings.initSize, settings.regularization)

    Model.newInstance("cp-n3", manager.device).use { model ->
        model.block = block
        if (!loadModelInput(manager, options, data, block)) {
            block.initialize(manager, DataType.FLOAT32, Shape(batchSize.toLong(), TRIPLE))
            val random = options.seed?.let(::Random) ?: Random.Default
            trainFastCpN3(manager, data, block, settings, batchSize, options.epochs, random)
        }
        saveModelOutput(options, data, block)
        afterTraining(block, data.train)
        val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
        val splits = if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
        return splits.map { (split, triples) ->
            rankCpN3(manager, block, split, triples.keys(), known, entities, data.numRelations, batchSize)
        }
    }
}

private const val CP_N3_ADAGRAD_EPSILON = 1e-10f

private fun trainFastCpN3(
    manager: NDManager,
    data: EmbeddingDataset,
    block: CpN3,
    settings: CpN3RunOptions,
    batchSize: Int,
    epochs: Int,
    random: Random,
) {
    val train = data.train.keys()
    val order = IntArray(Math.multiplyExact(train.size, 2)) { it }
    val subjects =
        block.parameters
            .get("subjects")
            .array
            .also { it.setRequiresGradient(false) }
    val predicates =
        block.parameters
            .get("predicates")
            .array
            .also { it.setRequiresGradient(false) }
    val objects =
        block.parameters
            .get("objects")
            .array
            .also { it.setRequiresGradient(true) }
    // CP's subject and predicate factors are disjoint, so one compact table can update both.
    val predicateOffset = subjects.shape[0]
    val rowNumbers = HashMap<Long, Long>()
    val maxBatchCount = minOf(batchSize, order.size)
    val batchIds = LongArray(Math.multiplyExact(maxBatchCount, TRIPLE.toInt() + 2))
    val selectedIds = LongArray(Math.multiplyExact(maxBatchCount, 2))
    manager.newSubManager().use { state ->
        val queryFactors = if (manager.device.isGpu) subjects.concat(predicates).also { it.attach(state) } else null
        val subjectHistory = state.zeros((queryFactors ?: subjects).shape)
        val predicateHistory = if (queryFactors == null) state.zeros(predicates.shape) else null
        val objectHistory = state.zeros(objects.shape)
        repeat(epochs) { epoch ->
            order.shuffle(random)
            var lossSum = 0.0
            for (start in order.indices step batchSize) {
                val count = minOf(batchSize, order.size - start)
                state.newSubManager().use { scope ->
                    val triples: NDArray
                    val subjectRows: CpN3FactorRows
                    val predicateRows: CpN3FactorRows
                    if (queryFactors == null) {
                        val subjectIds = LinkedHashMap<Long, Long>()
                        val predicateIds = LinkedHashMap<Long, Long>()
                        triples =
                            cpBatch(scope, count) { row, ids, offset ->
                                val index = order[start + row]
                                cpWriteTriple(train[index % train.size], index >= train.size, data.numRelations, ids, offset)
                                ids[offset] = subjectIds.getOrPut(ids[offset]) { subjectIds.size.toLong() }
                                ids[offset + 1] = predicateIds.getOrPut(ids[offset + 1]) { predicateIds.size.toLong() }
                            }
                        subjectRows = CpN3FactorRows(scope, subjects, subjectHistory, scope.create(subjectIds.keys.toLongArray()))
                        predicateRows =
                            CpN3FactorRows(scope, predicates, checkNotNull(predicateHistory), scope.create(predicateIds.keys.toLongArray()))
                    } else {
                        val tripleLength = count * TRIPLE.toInt()
                        rowNumbers.clear()

                        fun compact(id: Long): Long =
                            rowNumbers.getOrPut(id) {
                                selectedIds[rowNumbers.size] = id
                                rowNumbers.size.toLong()
                            }
                        for (row in 0 until count) {
                            val index = order[start + row]
                            val offset = row * TRIPLE.toInt()
                            cpWriteTriple(train[index % train.size], index >= train.size, data.numRelations, batchIds, offset)
                            batchIds[offset] = compact(batchIds[offset])
                            batchIds[offset + 1] = compact(batchIds[offset + 1] + predicateOffset)
                        }
                        val selectedCount = rowNumbers.size
                        selectedIds.copyInto(batchIds, tripleLength, endIndex = selectedCount)
                        val (tripleIds, queryIds) =
                            scope.create(batchIds.copyOf(tripleLength + selectedCount)).split(longArrayOf(tripleLength.toLong()))
                        triples = tripleIds.reshape(count.toLong(), TRIPLE)
                        subjectRows = CpN3FactorRows(scope, queryFactors, subjectHistory, queryIds)
                        predicateRows = subjectRows
                    }
                    manager.engine.newGradientCollector().use { collector ->
                        block.trainingScores(triples, subjectRows.weights, predicateRows.weights, objects).use { output ->
                            val labels = triples.get(":, 2").reshape(-1, 1)
                            val fit =
                                output[0]
                                    .logSoftmax(1)
                                    .gather(labels, 1)
                                    .mean()
                                    .neg()
                            val loss = fit.add(output[1])
                            val scalar = loss.getFloat()
                            check(scalar.isFinite()) { "Non-finite CP-N3 loss in epoch ${epoch + 1}." }
                            collector.backward(loss)
                            lossSum += scalar * count
                        }
                    }
                    subjectRows.step(settings.learningRate)
                    if (predicateRows !== subjectRows) predicateRows.step(settings.learningRate)
                    objects.gradient.use { gradient ->
                        applyAdagradStep(objects, gradient, objectHistory, settings.learningRate, CP_N3_ADAGRAD_EPSILON)
                        gradient.muli(0f)
                    }
                }
            }
            println("CP-N3 epoch ${epoch + 1}: loss=${lossSum / order.size}")
        }
        queryFactors?.split(longArrayOf(predicateOffset))?.use { factors ->
            factors[0].copyTo(subjects)
            factors[1].copyTo(predicates)
        }
    }
}

/** Only the observed factor rows need gradients and AdaGrad updates. */
private class CpN3FactorRows(
    scope: NDManager,
    private val table: NDArray,
    private val history: NDArray,
    ids: NDArray,
) {
    private val index = NDIndex("{}", ids)
    val weights: NDArray = table.get(scope, index).also { it.setRequiresGradient(true) }
    private val batchHistory = history.get(scope, index)

    fun step(learningRate: Float) {
        weights.gradient.use { gradient ->
            applyAdagradStep(weights, gradient, batchHistory, learningRate, CP_N3_ADAGRAD_EPSILON)
        }
        table.set(index, weights)
        history.set(index, batchHistory)
    }
}

internal fun rankCpN3(
    manager: NDManager,
    block: CpN3,
    split: EvaluationSplit,
    triples: List<TripleKey>,
    known: TripleLinks?,
    entities: Int,
    relations: Long,
    batchSize: Int,
): LinkPredictionResult =
    rankAllCandidates(split, triples, known, entities, batchSize, countTies = true) { head, batch ->
        manager.newSubManager().use { scope ->
            val input =
                cpBatch(scope, batch.size) { row, ids, offset ->
                    cpWriteTriple(batch[row], head, relations, ids, offset)
                }
            block.candidates(ParameterStore(scope, false), input).toFloatArray()
        }
    }

private fun cpBatch(
    scope: NDManager,
    count: Int,
    fill: (row: Int, ids: LongArray, offset: Int) -> Unit,
): NDArray {
    val width = TRIPLE.toInt()
    val ids = LongArray(Math.multiplyExact(count, width))
    repeat(count) { row -> fill(row, ids, row * width) }
    return scope.create(ids, Shape(count.toLong(), TRIPLE))
}

private fun cpWriteTriple(
    triple: TripleKey,
    reciprocal: Boolean,
    relations: Long,
    ids: LongArray,
    offset: Int,
) {
    ids[offset] = if (reciprocal) triple.tail else triple.head
    ids[offset + 1] = if (reciprocal) triple.rel + relations else triple.rel
    ids[offset + 2] = if (reciprocal) triple.head else triple.tail
}
