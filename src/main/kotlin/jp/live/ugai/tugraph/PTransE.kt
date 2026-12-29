package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.NormalInitializer

/** Composition of the relation embeddings along an ordered path. */
enum class PTransEComposition { ADD, MUL, RNN }

internal class PTransE(
    entities: Long,
    relations: Long,
    dim: Long,
    private val composition: PTransEComposition,
) : TripleScoringBlock(entities, 2 * relations, dim, higherIsBetter = false) {
    private val recurrent = if (composition == PTransEComposition.RNN) weight("recurrent", 2 * dim, dim) else null

    init {
        val initializer = NormalInitializer(1f / dim)
        this.entities.initializer = initializer
        this.relations.initializer = initializer
    }

    fun initializeWeights() {
        project()
        recurrent?.array?.let { array ->
            val width = Math.toIntExact(dimension)
            val values = FloatArray(Math.toIntExact(2 * dimension * dimension))
            for (row in 0 until 2 * width) values[row * width + row % width] = 1f
            array.set(values)
        }
    }

    fun project() {
        for (table in listOf(entities.array, relations.array)) {
            table.norm(featureAxis, true).use { norms -> norms.maximum(1f).use { table.divi(it) } }
        }
    }

    fun clearGradients() {
        getParameters().values().forEach { parameter ->
            val array = parameter.array
            if (array.hasGradient()) array.gradient.use { it.muli(0f) }
        }
    }

    override fun score(
        parameterStore: ParameterStore,
        training: Boolean,
        head: NDArray,
        relation: NDArray,
        tail: NDArray,
        headIds: NDArray,
        relationIds: NDArray,
        tailIds: NDArray,
    ): NDArray =
        head
            .add(relation)
            .sub(tail)
            .abs()
            .sum(featureAxis)

    /** Columns are the positive relation, corrupted relation, and one or two path steps. */
    fun pathLoss(
        store: ParameterStore,
        input: NDArray,
        weights: NDArray,
        margin: Float,
        twoSteps: Boolean,
    ): NDArray {
        val table = store.getValue(relations, input.device, true)

        fun row(column: Int): NDArray = table.get(input.get(":, $column")).also { it.attach(input.manager) }

        val first = row(2)
        val path = if (twoSteps) compose(first, row(3), recurrent?.let { store.getValue(it, input.device, true) }) else first
        val positive = path.sub(row(0)).abs().sum(featureAxis)
        val negative = path.sub(row(1)).abs().sum(featureAxis)
        return positive
            .sub(negative)
            .add(margin)
            .maximum(0f)
            .mul(weights)
            .sum()
    }

    fun composePaths(
        store: ParameterStore,
        input: NDArray,
    ): NDArray {
        val table = store.getValue(relations, input.device, false)
        val first = table.get(input.get(":, 0")).also { it.attach(input.manager) }
        val second = table.get(input.get(":, 1")).also { it.attach(input.manager) }
        return compose(first, second, recurrent?.let { store.getValue(it, input.device, false) })
    }

    private fun compose(
        first: NDArray,
        second: NDArray,
        matrix: NDArray?,
    ): NDArray =
        when (composition) {
            PTransEComposition.ADD -> first.add(second)
            PTransEComposition.MUL -> first.mul(second)
            PTransEComposition.RNN -> first.concat(second, 1).matMul(checkNotNull(matrix))
        }

    fun candidateDistances(
        head: Boolean,
        fixed: NDArray,
        forward: NDArray,
        reverse: NDArray,
    ): NDArray {
        val scope = fixed.manager
        val table = entities.array
        val fixedVector = table.get(fixed).also { it.attach(scope) }
        val forwardVector = relations.array.get(forward).also { it.attach(scope) }
        val reverseVector = relations.array.get(reverse).also { it.attach(scope) }
        val first = if (head) fixedVector.sub(forwardVector) else fixedVector.add(forwardVector)
        val second = if (head) fixedVector.add(reverseVector) else fixedVector.sub(reverseVector)
        val candidates = table.reshape(Shape(1, table.shape[0], dimension)).also { it.attach(scope) }
        return first
            .expandDims(1)
            .sub(candidates)
            .abs()
            .sum(intArrayOf(2))
            .add(
                second
                    .expandDims(1)
                    .sub(candidates)
                    .abs()
                    .sum(intArrayOf(2)),
            )
    }

    fun relationVectors(): FloatArray = relations.array.toFloatArray()
}
