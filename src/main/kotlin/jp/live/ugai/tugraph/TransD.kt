package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore

/** TransD with dynamic projection from entity space to relation space. */
class TransD(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    private val relationDimension: Long = dimension,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = false, relationDimension = relationDimension) {
    override val sumRankingLoss: Boolean = true

    private val entityProjection = weight("entityProjection", numEntities, dimension)
    private val relationProjection = weight("relationProjection", numRelations, relationDimension)

    internal fun initializeFromTransE(
        sourceEntities: NDArray,
        sourceRelations: NDArray,
    ) {
        require(sourceEntities.shape == entities.array.shape && sourceRelations.shape == relations.array.shape) {
            "TransE checkpoint shapes must match the TransD entity and relation tables."
        }

        fun copy(
            source: NDArray,
            target: NDArray,
        ) {
            source.toType(target.dataType, true).use { target.set(NDIndex(":"), it) }
        }

        copy(sourceEntities, entities.array)
        copy(sourceRelations, relations.array)
        // Zero one factor of the outer product so the initial maps are identity and can learn.
        relationProjection.array.muli(0f)
    }

    internal fun loadFastTransXWeights(
        manager: NDManager,
        entityValues: FloatArray,
        relationValues: FloatArray,
        entityDirections: FloatArray,
        relationDirections: FloatArray,
    ) {
        manager.create(entityValues, entities.array.shape).use { it.copyTo(entities.array) }
        manager.create(relationValues, relations.array.shape).use { it.copyTo(relations.array) }
        manager.create(entityDirections, entityProjection.array.shape).use { it.copyTo(entityProjection.array) }
        manager.create(relationDirections, relationProjection.array.shape).use { it.copyTo(relationProjection.array) }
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
        val device = head.device
        val projections = parameterStore.getValue(entityProjection, device, training)
        val relationProjections = parameterStore.getValue(relationProjection, device, training)
        val scope = head.manager
        val headProjection = projections.get(headIds).also { it.attach(scope) }
        val tailProjection = projections.get(tailIds).also { it.attach(scope) }
        val direction = relationProjections.get(relationIds).also { it.attach(scope) }
        val projectedHead = project(head, headProjection, direction)
        val projectedTail = project(tail, tailProjection, direction)
        return projectedHead
            .add(relation)
            .sub(projectedTail)
            .abs()
            .sum(featureAxis)
    }

    private fun project(
        embedding: NDArray,
        projection: NDArray,
        direction: NDArray,
    ): NDArray {
        val identityMapped =
            when {
                relationDimension < dimension -> {
                    embedding.get(NDIndex(":, 0:$relationDimension"))
                }

                relationDimension > dimension -> {
                    embedding.concat(
                        embedding.manager.zeros(Shape(embedding.shape[0], relationDimension - dimension), embedding.dataType),
                        1,
                    )
                }

                else -> {
                    embedding
                }
            }
        return identityMapped.add(embedding.mul(projection).sum(featureAxis, true).mul(direction))
    }
}
