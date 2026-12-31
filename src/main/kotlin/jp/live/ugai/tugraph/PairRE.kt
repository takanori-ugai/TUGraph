package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import jp.live.ugai.tugraph.train.TripleKey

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

    internal fun scoreTrainingBatch(
        scope: NDManager,
        store: ParameterStore,
        triples: List<TripleKey>,
        negativeIds: LongArray,
        negatives: Int,
        corruptHead: Boolean,
    ): NDList {
        val (fixed, varied, relation) =
            normalizedCorruptionBatch(
                scope,
                store.getValue(entities, scope.device, true),
                store.getValue(relations, scope.device, true),
                triples,
                negativeIds,
                negatives,
                corruptHead,
            )
        val (headProjection, tailProjection) = relation.split(2, 1)
        val fixedProjection = if (corruptHead) tailProjection else headProjection
        val variedProjection = if (corruptHead) headProjection else tailProjection
        val fixedValue = fixed.mul(fixedProjection).expandDims(1)
        val variedValue = varied.mul(variedProjection.expandDims(1))
        val scores =
            variedValue
                .sub(fixedValue)
                .abs()
                .sum(intArrayOf(2))
                .neg()
                .add(margin)
        return splitCorruptionScores(scores)
    }
}
