package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import jp.live.ugai.tugraph.train.TripleKey

enum class TripleREVariant { V1, V2, V3 }

/** TripleRE with normalized entity embeddings and three relation vectors per relation. */
class TripleRE(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = 200,
    private val variant: TripleREVariant = TripleREVariant.V1,
    private val margin: Float = 6f,
    private val projectionOffset: Float = 1f,
) : TripleScoringBlock(
        numEntities,
        numRelations,
        if (variant == TripleREVariant.V3) Math.multiplyExact(dimension, 3L) else dimension,
        higherIsBetter = true,
        relationDimension = Math.multiplyExact(dimension, 3L),
    ) {
    init {
        require(margin.isFinite() && margin > 0f)
        require(projectionOffset.isFinite())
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
    ): NDArray =
        scoreNormalized(
            unitEmbeddingRows(head, featureAxis),
            unitEmbeddingRows(tail, featureAxis),
            relation,
            axis = 1,
        )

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
        val fixedRows = fixed.expandDims(1)
        val head = if (corruptHead) varied else fixedRows
        val tail = if (corruptHead) fixedRows else varied
        return splitCorruptionScores(scoreNormalized(head, tail, relation.expandDims(1), axis = 2))
    }

    private fun scoreNormalized(
        h: NDArray,
        t: NDArray,
        relation: NDArray,
        axis: Int,
    ): NDArray {
        val (headProjection, translation, tailProjection) = relation.split(3, axis)
        val residual =
            if (variant == TripleREVariant.V3) {
                val (h1, h2, h3) = h.split(3, axis)
                val (t1, t2, t3) = t.split(3, axis)
                h1.mul(t2).sub(t1.mul(h2)).add(project(h3, t3, headProjection, tailProjection))
            } else {
                project(h, t, headProjection, tailProjection)
            }
        return residual
            .add(translation)
            .abs()
            .sum(intArrayOf(axis))
            .neg()
            .add(margin)
    }

    private fun project(
        head: NDArray,
        tail: NDArray,
        headProjection: NDArray,
        tailProjection: NDArray,
    ): NDArray {
        val offset = if (variant == TripleREVariant.V1) 0f else projectionOffset
        return head.mul(headProjection.add(offset)).sub(tail.mul(tailProjection.add(offset)))
    }
}
