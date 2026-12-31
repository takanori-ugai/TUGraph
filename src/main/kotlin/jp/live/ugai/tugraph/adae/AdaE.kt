package jp.live.ugai.tugraph.adae

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.norm.Dropout
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.DenseAdagrad
import java.io.DataInputStream
import java.io.DataOutputStream
import kotlin.math.sqrt

/** Shared ComplEx factors with a learned prefix length for each entity. */
internal class AdaE(
    private val manager: NDManager,
    frequencies: IntArray,
    relations: Long,
    private val dimension: Int,
    private val hidden: Int,
    learningRate: Float,
) {
    private val width = dimension.toLong() * 2
    private val buckets = frequencies.map { 63L - java.lang.Long.numberOfLeadingZeros(it.toLong() + 1) }
    private val bucketIds = manager.create(buckets.toLongArray())
    private val positions = manager.create(LongArray(dimension) { it.toLong() })
    private val entities = manager.randomUniform(0f, 1f, Shape(frequencies.size.toLong(), width), DataType.FLOAT32)
    private val relation = manager.randomUniform(0f, 1f, Shape(relations, width), DataType.FLOAT32)
    private val embeddingParameters = listOf(entities, relation)
    private val padding = entities.mean(intArrayOf(1), true)
    private val previous = manager.create(LongArray(frequencies.size) { dimension.toLong() })
    private val bucketEmbedding = xavier(buckets.max() + 1, hidden.toLong())
    private val first = xavier(width + hidden, hidden.toLong())
    private val firstBias = manager.zeros(Shape(hidden.toLong()))
    private val second = xavier(hidden.toLong(), hidden.toLong())
    private val secondBias = manager.zeros(Shape(hidden.toLong()))
    private val output = xavier(hidden.toLong(), dimension.toLong())
    private val outputBias = manager.zeros(Shape(dimension.toLong()))
    private val picker = listOf(bucketEmbedding, first, firstBias, second, secondBias, output, outputBias)
    private val parameters = embeddingParameters + picker
    private val state = parameters + listOf(padding, previous)
    private val embeddingOptimizer = DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(learningRate)).build()
    private val pickerOptimizer = DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(learningRate)).build()
    private val real = NDIndex(":, 0:$dimension")
    private val imaginary = NDIndex(":, $dimension:")

    private fun xavier(
        input: Long,
        output: Long,
    ): NDArray {
        val bound = sqrt(6f / (input + output))
        return manager.randomUniform(-bound, bound, Shape(input, output), DataType.FLOAT32)
    }

    private fun align(
        features: NDArray,
        mask: NDArray,
    ): NDArray {
        val bothHalves = mask.concat(mask, 1)
        return features.sub(padding).mul(bothHalves).add(padding)
    }

    private fun select(
        scope: NDManager,
        temperature: Float,
        training: Boolean,
    ): Pair<NDArray, NDArray> {
        val oldMask = previous.expandDims(1).gt(positions).toType(DataType.FLOAT32, false)
        val semantics = align(entities.stopGradient(), oldMask)
        val inputs = bucketEmbedding.get(bucketIds).concat(semantics, 1)
        val hidden1 = Activation.tanh(inputs.matMul(first).add(firstBias))
        val dropped1 = Dropout.dropout(hidden1, 0.2f, training).head()
        val hidden2 = Activation.tanh(dropped1.matMul(second).add(secondBias))
        val dropped2 = Dropout.dropout(hidden2, 0.2f, training).head()
        val logits = dropped2.matMul(output).add(outputBias)
        val perturbed =
            if (training) {
                val uniform = scope.randomUniform(0f, 1f, logits.shape, DataType.FLOAT32).clip(1e-6f, 1f - 1e-6f)
                logits.sub(uniform.log().neg().log())
            } else {
                logits
            }
        val chosen = perturbed.argMax(1)
        val hard = chosen.oneHot(dimension).toType(DataType.FLOAT32, false)
        val selection =
            if (training) {
                val soft = perturbed.div(temperature).softmax(1)
                hard.add(soft.sub(soft.stopGradient()))
            } else {
                hard
            }
        // Suffix sums multiply the selections by the triangular prefix mask without allocating it.
        val mask = selection.flip(1).cumSum(1).flip(1)
        return align(entities, mask) to chosen.add(1)
    }

    fun scores(
        factors: NDArray,
        fixedIds: NDArray,
        relationIds: NDArray,
        predictHead: Boolean,
    ): NDArray {
        val fixed = factors.get(fixedIds)
        val r = relation.get(relationIds).also { it.attach(fixedIds.manager) }
        val a = fixed.get(real)
        val b = fixed.get(imaginary)
        val c = r.get(real)
        val d = r.get(imaginary)
        val query =
            if (predictHead) {
                a.mul(c).add(b.mul(d)).concat(b.mul(c).sub(a.mul(d)), 1)
            } else {
                a.mul(c).sub(b.mul(d)).concat(a.mul(d).add(b.mul(c)), 1)
            }
        return query.matMul(factors.transpose())
    }

    /** First-order bilevel update with the other parameter group frozen. */
    fun update(
        triples: LongArray,
        temperature: Float,
        updatePicker: Boolean,
    ): Float =
        manager.newSubManager().use { scope ->
            scope.tempAttachAll(*state.toTypedArray(), bucketIds, positions)
            val active = if (updatePicker) picker else embeddingParameters
            val optimizer = if (updatePicker) pickerOptimizer else embeddingOptimizer
            active.forEach { it.setRequiresGradient(true) }
            try {
                val rows = scope.create(triples, Shape(triples.size.toLong() / 3, 3))
                val h = rows.get(":, 0")
                val r = rows.get(":, 1")
                val t = rows.get(":, 2")
                val loss =
                    manager.engine.newGradientCollector().use { collector ->
                        val (factors, sizes) = select(scope, temperature, training = true)
                        val tailLoss = targetLoss(scores(factors, h, r, false), t)
                        val headLoss = targetLoss(scores(factors, t, r, true), h)
                        val combined = tailLoss.add(headLoss).mul(0.5f)
                        collector.backward(combined)
                        sizes.copyTo(previous)
                        combined.getFloat()
                    }
                check(loss.isFinite()) { "Non-finite AdaE training loss." }
                active.forEachIndexed { i, parameter ->
                    parameter.gradient.use { gradient ->
                        optimizer.update("adae-$i", parameter, gradient)
                        gradient.muli(0f)
                    }
                }
                loss
            } finally {
                active.forEach { it.setRequiresGradient(false) }
            }
        }

    private fun targetLoss(
        scores: NDArray,
        target: NDArray,
    ): NDArray =
        scores
            .logSoftmax(1)
            .gather(target.reshape(-1, 1), 1)
            .mean()
            .neg()

    fun inference(scope: NDManager): Pair<NDArray, IntArray> {
        scope.tempAttachAll(*state.toTypedArray(), bucketIds, positions)
        val (factors, sizes) = select(scope, 1f, training = false)
        return factors to sizes.toLongArray().map(Long::toInt).toIntArray()
    }

    fun save(output: DataOutputStream) {
        NDList(state).encode(output)
    }

    fun load(input: DataInputStream) {
        manager.newSubManager().use { scope ->
            NDList.decode(scope, input).use { saved ->
                require(saved.size == state.size) { "Invalid AdaE checkpoint." }
                saved.zip(state).forEach { (source, target) ->
                    require(source.shape == target.shape && source.dataType == target.dataType) {
                        "AdaE checkpoint parameters differ from the requested model settings."
                    }
                    source.copyTo(target)
                }
            }
        }
    }
}
