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

    internal fun scoreCorruptions(
        store: ParameterStore,
        triples: NDArray,
        candidateIds: NDArray,
        corruptHead: Boolean,
    ): NDArray {
        val parent = triples.manager
        val batch = triples.shape[0]
        val candidates = candidateIds.shape[1]
        return parent.newSubManager().use { scope ->
            scope.tempAttachAll(triples, candidateIds)
            val table = store.getValue(entities, triples.device, true)
            val edges = store.getValue(relations, triples.device, true)
            val relation = edges.get(triples.get(":, 1")).also { it.attach(scope) }
            val (headProjection, tailProjection) = relation.split(2, 1)
            val fixedIds = triples.get(if (corruptHead) ":, 2" else ":, 0")
            val fixed = table.get(fixedIds).also { it.attach(scope) }
            val replacements = table.get(candidateIds.reshape(-1)).also { it.attach(scope) }
            val fixedProjection = if (corruptHead) tailProjection else headProjection
            val variedProjection = if (corruptHead) headProjection else tailProjection
            val fixedValue = unitEmbeddingRows(fixed, featureAxis).mul(fixedProjection).expandDims(1)
            val variedValue =
                unitEmbeddingRows(replacements, featureAxis)
                    .reshape(batch, candidates, dimension)
                    .mul(variedProjection.expandDims(1))
            variedValue
                .sub(fixedValue)
                .abs()
                .sum(intArrayOf(2))
                .neg()
                .add(margin)
                .also { it.attach(parent) }
        }
    }
}
