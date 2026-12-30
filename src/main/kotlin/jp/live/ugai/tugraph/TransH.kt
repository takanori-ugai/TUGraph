package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore

/** TransH scores translations on relation-specific hyperplanes. */
class TransH(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    private val constraintWeight: Float = 0.01f,
    private val orthogonalityTolerance: Float = 0.001f,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = false) {
    init {
        require(dimension >= 2) { "TransH needs at least two dimensions for its relation hyperplanes." }
        require(constraintWeight.isFinite() && constraintWeight >= 0f)
        require(orthogonalityTolerance in 0f..1f)
    }

    override val sumRankingLoss: Boolean = true

    override val useBernoulliSampling: Boolean = true

    private val normals = weight("normals", numRelations, dimension)

    override fun initialize(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val initialized = isInitialized
        super.initialize(manager, dataType, *inputShapes)
        if (initialized) return
        manager.newSubManager().use { scope ->
            normals.array.set(NDIndex(":"), normalized(normals.array, scope))
        }
    }

    override fun trainingPenalty(): NDArray =
        entities.array.manager.newSubManager().use { scope ->
            val normal = normalized(normals.array, scope)
            val translation = relations.array
            val entityNormSquared =
                entities.array
                    .square()
                    .also { it.attach(scope) }
                    .sum(featureAxis)
            val scalePenalty = entityNormSquared.sub(1f).maximum(0f).sum()
            val alignmentSquared = normal.mul(translation).sum(featureAxis).square()
            val translationNormSquared =
                translation
                    .square()
                    .also { it.attach(scope) }
                    .sum(featureAxis)
                    .maximum(1e-12f)
            val toleranceSquared = orthogonalityTolerance * orthogonalityTolerance
            val orthogonalityPenalty =
                alignmentSquared
                    .div(translationNormSquared)
                    .sub(toleranceSquared)
                    .maximum(0f)
                    .sum()
            scalePenalty.add(orthogonalityPenalty).mul(constraintWeight).also { it.attach(entities.array.manager) }
        }

    internal fun loadFastTransXWeights(
        manager: NDManager,
        entityValues: FloatArray,
        relationValues: FloatArray,
        normalValues: FloatArray,
    ) {
        manager.create(entityValues, entities.array.shape).use { it.copyTo(entities.array) }
        manager.create(relationValues, relations.array.shape).use { it.copyTo(relations.array) }
        manager.create(normalValues, normals.array.shape).use { it.copyTo(normals.array) }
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
    ): NDArray {
        val normalTable = parameterStore.getValue(normals, head.device, training)
        val normal = normalTable.get(relationIds).also { it.attach(head.manager) }
        return project(tail, normal)
            .sub(project(head, normal))
            .sub(relation)
            .abs()
            .sum(featureAxis)
    }

    private fun normalized(
        array: NDArray,
        scope: NDManager,
    ): NDArray {
        val squared = array.square().also { it.attach(scope) }
        return array
            .div(squared.sum(featureAxis, true).maximum(1e-12f).sqrt())
            .also { it.attach(scope) }
    }

    private fun project(
        embedding: NDArray,
        normal: NDArray,
    ): NDArray = embedding.sub(embedding.mul(normal).sum(featureAxis, true).mul(normal))
}
