package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer

/** PairRE with normalized entities and independent head and tail relation projections. */
class PairRE(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = 200,
    private val margin: Float = 6f,
) : TripleScoringBlock(
        numEntities,
        numRelations,
        dimension,
        higherIsBetter = true,
        relationDimension = Math.multiplyExact(dimension, 2L),
    ) {
    init {
        require(margin.isFinite() && margin > 0f)
        val initializer = UniformInitializer((margin + 2f) / dimension)
        entities.initializer = initializer
        relations.initializer = initializer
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
        val (headProjection, tailProjection) = relation.split(2, 1)
        val projectedHead = unitEmbeddingRows(head, featureAxis).mul(headProjection)
        val projectedTail = unitEmbeddingRows(tail, featureAxis).mul(tailProjection)
        return projectedHead
            .sub(projectedTail)
            .abs()
            .sum(featureAxis)
            .neg()
            .add(margin)
    }
}
