package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.training.ParameterStore

/** TransD with equal entity and relation embedding dimensions. */
class TransD(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = false) {
    private val entityProjection = weight("entityProjection", numEntities, dimension)
    private val relationProjection = weight("relationProjection", numRelations, dimension)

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
            .square()
            .sum(featureAxis)
    }

    private fun project(
        embedding: NDArray,
        projection: NDArray,
        direction: NDArray,
    ): NDArray = embedding.add(embedding.mul(projection).sum(featureAxis, true).mul(direction))
}
