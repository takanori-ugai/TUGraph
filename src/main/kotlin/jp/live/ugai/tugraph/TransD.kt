package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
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
            .add(boundToUnitBall(relation))
            .sub(projectedTail)
            .square()
            .sum(featureAxis)
    }

    private fun project(
        embedding: NDArray,
        projection: NDArray,
        direction: NDArray,
    ): NDArray {
        val bounded = boundToUnitBall(embedding)
        val identityMapped =
            when {
                relationDimension < dimension -> {
                    bounded.get(NDIndex(":, 0:$relationDimension"))
                }

                relationDimension > dimension -> {
                    bounded.concat(
                        bounded.manager.zeros(Shape(bounded.shape[0], relationDimension - dimension), bounded.dataType),
                        1,
                    )
                }

                else -> {
                    bounded
                }
            }
        return boundToUnitBall(identityMapped.add(bounded.mul(projection).sum(featureAxis, true).mul(direction)))
    }

    private fun boundToUnitBall(embedding: NDArray): NDArray =
        embedding.div(
            embedding
                .square()
                .sum(featureAxis, true)
                .maximum(1f)
                .sqrt(),
        )
}
