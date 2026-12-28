package jp.live.ugai.tugraph

import ai.djl.Device
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Parameter
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import ai.djl.util.PairList
import kotlin.math.PI

/**
 * A class representing the RotatE model.
 *
 * @property numEnt The number of entities.
 * @property numEdge The number of edges.
 * @property dim The dimensionality of the embeddings (per real/imag component).
 */
class RotatE(
    /** Number of entities in the graph. */
    val numEnt: Long,
    /** Number of relations in the graph. */
    val numEdge: Long,
    /** Embedding dimensionality per complex component. */
    val dim: Long,
    val gamma: Float = 12f,
    val adversarialTemperature: Float = 1f,
    val numNegatives: Int = 256,
    val batchSize: Int = 512,
    internal val matryoshka: RotatEMatryoshkaOptions? = null,
) : AbstractBlock() {
    private val entities: Parameter
    private val edges: Parameter
    private val headIndex = NDIndex(":, 0")
    private val relationIndex = NDIndex(":, 1")
    private val tailIndex = NDIndex(":, 2")
    private val sumAxis = intArrayOf(1)
    internal val prefixTotalDimension: Long get() = MATRYOSHKA_ROTATE_DIMS.first()

    private fun reusePrefixScores(inputCount: Int): Boolean =
        inputCount == 2 && matryoshka?.reuseScores == true && prefixTotalDimension < 2 * dim

    init {
        require(dim > 0L && gamma.isFinite() && gamma > 0f)
        require(adversarialTemperature.isFinite() && adversarialTemperature > 0f)
        require(numNegatives > 1 && batchSize > 0)
        val bound = (gamma + 2f) / dim
        entities =
            addParameter(
                Parameter
                    .builder()
                    .setName("entities")
                    .setType(Parameter.Type.WEIGHT)
                    .optShape(Shape(numEnt, dim * 2))
                    .optInitializer(UniformInitializer(bound))
                    .build(),
            )
        edges =
            addParameter(
                Parameter
                    .builder()
                    .setName("edges")
                    .setType(Parameter.Type.WEIGHT)
                    // Standard RotatE uses relation phases in [-pi, pi].
                    .optInitializer(UniformInitializer(PI.toFloat()))
                    .optShape(Shape(numEdge, dim))
                    .build(),
            )
    }

    /**
     * Compute RotatE scores for one or two batches of triples.
     *
     * Processes the first element of `inputs` as the positive triple batch and, if present,
     * the second element as an additional batch. Returns an NDList containing one 1-D score
     * array per input batch, with each element holding per-triple scores.
     *
     * @param inputs NDList whose first element is a batch of triples (head, relation, tail) and
     *               whose optional second element is an additional batch of triples.
     * @return An NDList where each element is a 1-D NDArray of per-triple scores corresponding
     *         to the input batches.
     */
    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val positive = inputs[0]
        val device = positive.device
        val entitiesArr = parameterStore.getValue(entities, device, training)
        val edgesArr = parameterStore.getValue(edges, device, training)
        if (reusePrefixScores(inputs.size)) {
            val positiveScores = nestedScores(positive, entitiesArr, edgesArr)
            val negativeScores = nestedScores(inputs[1], entitiesArr, edgesArr)
            return NDList(positiveScores[0], negativeScores[0], positiveScores[1], negativeScores[1])
        }
        val ret = NDList(model(positive, entitiesArr, edgesArr))
        if (inputs.size > 1) {
            ret.add(model(inputs[1], entitiesArr, edgesArr))
        }
        return ret
    }

    /**
     * Compute RotatE scores for a batch of triples using the provided entity and relation embeddings.
     *
     * Scores are sums of complex residual magnitudes (lower is better).
     *
     * @param input NDArray of triples where each row is (head, relation, tail) indices.
     * @param entities NDArray of entity embeddings with real and imaginary components concatenated.
     * @param edges NDArray of relation phase embeddings (radians).
     * @return An NDArray of shape (numTriples) containing the RotatE score for each triple.
     */
    fun model(
        input: NDArray,
        entities: NDArray,
        edges: NDArray,
    ): NDArray = score(input, entities, edges, dim * 2)

    /**
     * Compute RotatE scores for a batch of triples with a configurable total embedding dimension.
     *
     * The score is the sum of complex residual magnitudes for the phase rotation (lower is better).
     *
     * @param input NDArray of triples where each row is (head, relation, tail) indices.
     * @param entities NDArray of entity embeddings with real and imaginary components concatenated.
     * @param edges NDArray of relation phase embeddings (radians).
     * @param totalDim Total number of entity embedding dimensions to use (must be even).
     * @return An NDArray of shape (numTriples) containing the RotatE score for each triple.
     */
    fun score(
        input: NDArray,
        entities: NDArray,
        edges: NDArray,
        totalDim: Long,
    ): NDArray {
        validateTripleIds(input, entities.shape[0], edges.shape[0])
        return scoreValidated(input, entities, edges, totalDim)
    }

    internal fun scoreValidated(
        input: NDArray,
        entities: NDArray,
        edges: NDArray,
        totalDim: Long,
    ): NDArray = scoreDistances(input, entities, edges, totalDim, false).singletonOrThrow()

    private fun nestedScores(
        input: NDArray,
        entities: NDArray,
        edges: NDArray,
    ): NDList = scoreDistances(input, entities, edges, 2 * dim, true)

    private fun scoreDistances(
        input: NDArray,
        entities: NDArray,
        edges: NDArray,
        totalDim: Long,
        includePrefix: Boolean,
    ): NDList {
        require(totalDim in 2..dim * 2 && totalDim % 2L == 0L) {
            "RotatE totalDim must be positive, even and at most ${dim * 2}, was $totalDim."
        }
        val numTriples = input.size() / TRIPLE
        val realDim = totalDim / 2L
        val realIndex = NDIndex(":, 0:$realDim")
        val imagIndex = NDIndex(":, $dim:${dim + realDim}")
        val parent = input.manager
        return parent.newSubManager().use { sm ->
            val triples = input.reshape(numTriples, TRIPLE).also { it.attach(sm) }
            val headIds = triples.get(headIndex).also { it.attach(sm) }
            val relationIds = triples.get(relationIndex).also { it.attach(sm) }
            val tailIds = triples.get(tailIndex).also { it.attach(sm) }

            val heads = entities.get(headIds).also { it.attach(sm) }
            val relations = edges.get(relationIds).also { it.attach(sm) }
            val tails = entities.get(tailIds).also { it.attach(sm) }

            val hRe = heads.get(realIndex).also { it.attach(sm) }
            val hIm = heads.get(imagIndex).also { it.attach(sm) }
            val tRe = tails.get(realIndex).also { it.attach(sm) }
            val tIm = tails.get(imagIndex).also { it.attach(sm) }

            val rPhase = relations.get(NDIndex(":, 0:$realDim")).also { it.attach(sm) }
            val rCos = rPhase.cos().also { it.attach(sm) }
            val rSin = rPhase.sin().also { it.attach(sm) }
            val rotRe = hRe.mul(rCos).sub(hIm.mul(rSin)).also { it.attach(sm) }
            val rotIm = hRe.mul(rSin).add(hIm.mul(rCos)).also { it.attach(sm) }
            val diffRe = rotRe.sub(tRe).also { it.attach(sm) }
            val diffIm = rotIm.sub(tIm).also { it.attach(sm) }
            if (includePrefix) {
                val magnitudes = NDArrays.stack(NDList(diffRe, diffIm)).norm(intArrayOf(0))
                val full = magnitudes.sum(sumAxis).also { it.attach(parent) }
                val prefix = magnitudes.get(NDIndex(":, 0:${prefixTotalDimension / 2}")).sum(sumAxis).also { it.attach(parent) }
                NDList(full, prefix)
            } else {
                NDList(rotateDistance(diffRe, diffIm, sumAxis).also { it.attach(parent) })
            }
        }
    }

    /**
     * Determine the output tensor shapes produced by this block for the given input shapes.
     *
     * @param inputs Array of input Shapes; the first element represents a flattened list of triple IDs (length is 3 * numTriples).
     * @return An array of one or two Shape objects, each a 1-D Shape of length numTriples (number of triples derived from inputs[0]).
     */
    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> {
        val numTriples = inputs[0].size() / TRIPLE
        val outShape = Shape(numTriples)
        return if (inputs.size > 1) {
            val negative = Shape(inputs[1].size() / TRIPLE)
            if (reusePrefixScores(inputs.size)) arrayOf(outShape, negative, outShape, negative) else arrayOf(outShape, negative)
        } else {
            arrayOf(outShape)
        }
    }

    /**
     * Access the entities embedding parameter array.
     *
     * @return The NDArray containing entity embeddings with shape (numEnt, dim * 2).
     */
    fun getEntities(): NDArray = getParameters().get("entities").array

    /**
     * Retrieve the entities embedding parameter array for the specified device and mode.
     *
     * The returned array has shape (numEnt, dim*2) where the second dimension concatenates real and imaginary components.
     *
     * @param parameterStore Source used to fetch the parameter value.
     * @param device Device on which the array should reside.
     * @param training Whether to return the parameter prepared for training.
     * @return An NDArray of entity embeddings with real and imaginary parts concatenated across the last dimension.
     */
    fun getEntities(
        parameterStore: ParameterStore,
        device: Device,
        training: Boolean,
    ): NDArray = parameterStore.getValue(entities, device, training)

    /**
     * Retrieve the relation (edge) embedding parameters.
     *
     * @return NDArray of shape (numEdge, dim) containing the relation phase embeddings.
     */
    fun getEdges(): NDArray = getParameters().get("edges").array

    /**
     * Get relation (edge) embeddings for the specified device and training mode.
     *
     * @param parameterStore The ParameterStore used to fetch the parameter.
     * @param device The Device on which the embeddings should reside.
     * @param training `true` to fetch parameters for training, `false` for inference.
     * @return An NDArray of shape (numEdge, dim) containing relation embeddings.
     */
    fun getEdges(
        parameterStore: ParameterStore,
        device: Device,
        training: Boolean,
    ): NDArray = parameterStore.getValue(edges, device, training)
}

internal fun rotateDistance(
    real: NDArray,
    imaginary: NDArray,
    axes: IntArray,
): NDArray =
    NDArrays.stack(NDList(real, imaginary)).use { components ->
        components.norm(intArrayOf(0)).use { it.sum(axes) }
    }
