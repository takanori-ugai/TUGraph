package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.training.ParameterStore

/** TransH scores translations on relation-specific hyperplanes. */
class TransH(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = false) {
    private val normals = weight("normals", numRelations, dimension)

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
        val unitNormal =
            normal.div(
                normal
                    .square()
                    .sum(featureAxis, true)
                    .maximum(1e-12f)
                    .sqrt(),
            )
        return project(head, unitNormal)
            .add(project(relation, unitNormal))
            .sub(project(tail, unitNormal))
            .square()
            .sum(featureAxis)
    }

    private fun project(
        embedding: NDArray,
        normal: NDArray,
    ): NDArray = embedding.sub(embedding.mul(normal).sum(featureAxis, true).mul(normal))
}
