package jp.live.ugai.tugraph.customize

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.DenseAdagrad
import java.io.DataInputStream
import java.io.DataOutputStream
import kotlin.math.exp
import kotlin.math.sqrt

/** Frequency-conditioned dimension selection with a ComplEx scoring head. */
internal class CustomizE(
    private val manager: NDManager,
    frequencies: IntArray,
    numRelations: Int,
    private val dimensions: List<Int>,
    selectorWidth: Long = 32,
) {
    init {
        require(frequencies.isNotEmpty() && frequencies.all { it >= 0 })
        require(numRelations > 0 && selectorWidth > 0)
        require(dimensions.isNotEmpty() && dimensions == dimensions.distinct().sorted() && dimensions.first() > 0)
    }

    private val width = 2L * dimensions.last()
    private val buckets = frequencies.map { 63L - java.lang.Long.numberOfLeadingZeros(it.toLong() + 1) }.toLongArray()
    private val bucketCount = (buckets.max() + 1).toInt()
    private val bucketIds = manager.create(buckets)
    private val selector =
        listOf(
            parameter(Shape(bucketCount.toLong(), selectorWidth)),
            parameter(Shape(selectorWidth, selectorWidth)),
            parameter(Shape(selectorWidth), zeros = true),
            parameter(Shape(selectorWidth, dimensions.size.toLong())),
            parameter(Shape(dimensions.size.toLong()), zeros = true),
        )
    private val weights =
        dimensions.flatMap { dimension ->
            listOf(
                parameter(Shape(frequencies.size.toLong(), 2L * dimension)),
                parameter(Shape(2L * dimension, width)),
                parameter(Shape(width), zeros = true),
            )
        } + parameter(Shape(numRelations.toLong(), width))

    internal fun saveParameters(output: DataOutputStream) {
        output.writeInt(dimensions.size)
        dimensions.forEach(output::writeInt)
        NDList(listOf(bucketIds) + selector + weights).encode(output)
    }

    internal fun loadParameters(input: DataInputStream) {
        require(input.readInt() == dimensions.size && dimensions.all { it == input.readInt() }) {
            "CustomizE checkpoint dimensions differ from this run."
        }
        manager.newSubManager().use { scope ->
            NDList.decode(scope, input).use { saved ->
                check(saved.size == 1 + selector.size + weights.size) { "Invalid CustomizE checkpoint." }
                require(saved[0].toLongArray().contentEquals(buckets)) { "CustomizE checkpoint entity buckets differ." }
                (selector + weights).forEachIndexed { index, target ->
                    val source = saved[index + 1]
                    require(source.shape == target.shape && source.dataType == target.dataType) {
                        "CustomizE checkpoint parameter shape or type differs."
                    }
                    source.copyTo(target)
                }
            }
        }
    }

    internal fun parameterDataTypes() = (selector + weights).map { it.dataType }

    private val real =
        ai.djl.ndarray.index
            .NDIndex(":, 0:${width / 2}")
    private val imaginary =
        ai.djl.ndarray.index
            .NDIndex(":, ${width / 2}:")
    private val featureAxis = intArrayOf(1)

    private fun parameter(
        shape: Shape,
        zeros: Boolean = false,
    ): NDArray =
        (if (zeros) manager.zeros(shape) else manager.randomNormal(0f, 0.01f, shape, ai.djl.ndarray.types.DataType.FLOAT32))
            .also { it.setRequiresGradient(true) }

    fun bucketLogits(ids: NDArray): NDArray =
        selector[0]
            .get(ids)
            .matMul(selector[1])
            .add(selector[2])
            .maximum(0f)
            .matMul(selector[3])
            .add(selector[4])

    fun selectedDimensions(): IntArray =
        manager.newSubManager().use { scope ->
            scope.tempAttachAll(*selector.toTypedArray())
            val choices = bucketLogits(scope.create(LongArray(bucketCount) { it.toLong() })).argMax(1).toLongArray()
            IntArray(buckets.size) { dimensions[choices[buckets[it].toInt()].toInt()] }
        }

    private fun vectors(
        ids: NDArray,
        parameters: List<NDArray>,
        temperature: Float,
    ): NDArray {
        val logits = bucketLogits(bucketIds.get(ids))
        val soft = logits.div(temperature).softmax(1)
        val hard = logits.argMax(1).oneHot(dimensions.size)
        val selection = hard.add(soft.sub(soft.stopGradient()))
        var result = ids.manager.zeros(Shape(ids.size(), width))
        for (i in dimensions.indices) {
            val projected = parameters[3 * i].get(ids).matMul(parameters[3 * i + 1]).add(parameters[3 * i + 2])
            val centered = projected.sub(projected.mean(featureAxis, true))
            val normalized =
                centered.div(
                    centered
                        .square()
                        .mean(featureAxis, true)
                        .add(1e-5f)
                        .sqrt(),
                )
            result = result.add(normalized.mul(selection.get(":, $i").expandDims(1)))
        }
        return result
    }

    private fun score(
        head: NDArray,
        relation: NDArray,
        tail: NDArray,
    ): NDArray {
        val hr = head.get(real)
        val hi = head.get(imaginary)
        val rr = relation.get(real)
        val ri = relation.get(imaginary)
        return hr
            .mul(rr)
            .sub(hi.mul(ri))
            .mul(tail.get(real))
            .add(hr.mul(ri).add(hi.mul(rr)).mul(tail.get(imaginary)))
            .sum(featureAxis)
    }

    fun scoreTriples(
        scope: NDManager,
        rows: List<LongArray>,
    ): FloatArray {
        scope.tempAttachAll(bucketIds, *selector.toTypedArray(), *weights.toTypedArray())
        val triples = scope.create(rows.flatMap { it.asIterable() }.toLongArray(), Shape(rows.size.toLong(), 3))
        return score(
            vectors(triples.get(":, 0"), weights, 0.01f),
            weights.last().get(triples.get(":, 1")),
            vectors(triples.get(":, 2"), weights, 0.01f),
        ).toFloatArray()
    }

    private fun loss(
        scope: NDManager,
        batch: TrainingBatch,
        parameters: List<NDArray>,
        temperature: Float,
        regularization: Float,
    ): NDArray {
        val triples = scope.create(batch.triples, Shape(batch.labels.size.toLong(), 3))
        val h = vectors(triples.get(":, 0"), parameters, temperature)
        val r = parameters.last().get(triples.get(":, 1"))
        val t = vectors(triples.get(":, 2"), parameters, temperature)
        val logistic = Activation.softPlus(score(h, r, t).mul(scope.create(batch.labels)).neg()).mean()
        return logistic.add(
            h
                .square()
                .add(r.square())
                .add(t.square())
                .sum(featureAxis)
                .mean()
                .mul(regularization),
        )
    }

    data class TrainingBatch(
        val triples: LongArray,
        val labels: FloatArray,
    )

    inner class BilevelTrainer(
        learningRate: Float = 0.15f,
        private val regularization: Float = 0f,
    ) {
        private val innerOptimizer = DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(learningRate)).build()
        private val outerOptimizer = DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(learningRate)).build()
        private val virtualStep = learningRate
        private var iteration = 0L

        init {
            require(learningRate.isFinite() && learningRate > 0)
            require(regularization.isFinite() && regularization >= 0)
        }

        private fun gradients(
            scope: NDManager,
            batch: TrainingBatch,
            parameters: List<NDArray>,
            targets: List<NDArray>,
            temperature: Float,
        ): Pair<Float, List<NDArray>> =
            scope.newSubManager().use { step ->
                step.tempAttachAll(bucketIds, *selector.toTypedArray(), *parameters.toTypedArray())
                val value =
                    manager.engine.newGradientCollector().use { collector ->
                        val loss = loss(step, batch, parameters, temperature, regularization)
                        collector.backward(loss)
                        loss.getFloat()
                    }
                val derivatives = targets.map { parameter -> parameter.gradient.duplicate().also { it.attach(scope) } }
                for (parameter in parameters + selector) {
                    if (parameter.hasGradient()) parameter.gradient.use { it.muli(0f) }
                }
                value to derivatives
            }

        /** DARTS-style central difference for the mixed derivative of the inner loss. */
        fun step(
            inner: TrainingBatch,
            outer: TrainingBatch,
        ): Pair<Float, Float> =
            manager.newSubManager().use { scope ->
                val temperature = maxOf(0.01f, exp(-0.0003 * iteration).toFloat())
                val (_, innerGradient) = gradients(scope, inner, weights, weights, temperature)
                val virtual = weights.zip(innerGradient).map { (w, g) -> g.mul(-virtualStep).add(w).also { it.setRequiresGradient(true) } }
                val (outerLoss, outerGradient) = gradients(scope, outer, virtual, selector + virtual, temperature)
                val direction = outerGradient.drop(selector.size)
                val norm =
                    sqrt(
                        direction.sumOf {
                            it
                                .square()
                                .sum()
                                .getFloat()
                                .toDouble()
                        },
                    )
                val direct = outerGradient.take(selector.size)
                val corrected =
                    if (norm > 0.0) {
                        val epsilon = (0.01 / norm).toFloat()

                        fun perturbed(signedEpsilon: Float): List<NDArray> {
                            val shifted =
                                weights.zip(direction).map { (w, g) ->
                                    g.mul(signedEpsilon).add(w).also { it.setRequiresGradient(true) }
                                }
                            return gradients(scope, inner, shifted, selector, temperature).second
                        }
                        val plus = perturbed(epsilon)
                        val minus = perturbed(-epsilon)
                        direct.indices.map { i -> direct[i].sub(plus[i].sub(minus[i]).mul(virtualStep / (2f * epsilon))) }
                    } else {
                        direct
                    }
                selector.forEachIndexed { i, parameter -> outerOptimizer.update("selector-$i", parameter, corrected[i]) }
                val (innerLoss, updated) = gradients(scope, inner, weights, weights, temperature)
                weights.forEachIndexed { i, parameter -> innerOptimizer.update("embedding-$i", parameter, updated[i]) }
                iteration++
                innerLoss to outerLoss
            }
    }
}
