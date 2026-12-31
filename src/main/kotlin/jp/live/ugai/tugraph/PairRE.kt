package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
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
        val batch = triples.size.toLong()
        val candidates = negatives + 1L
        val fixed = LongArray(triples.size)
        val varied = LongArray(Math.addExact(triples.size, negativeIds.size))
        val relationIds = LongArray(triples.size)
        for ((index, triple) in triples.withIndex()) {
            val offset = index * (negatives + 1)
            val fixedId = if (corruptHead) triple.tail else triple.head
            val positiveId = if (corruptHead) triple.head else triple.tail
            relationIds[index] = triple.rel
            fixed[index] = fixedId
            varied[offset] = positiveId
            for (negative in 0 until negatives) {
                varied[offset + 1 + negative] = negativeIds[index * negatives + negative]
            }
        }
        val table = store.getValue(entities, scope.device, true)
        val edges = store.getValue(relations, scope.device, true)
        val normalized =
            if (table.shape[0] <= varied.size) {
                unitEmbeddingRows(table, featureAxis)
            } else {
                normalizeBatchEntities(scope, table, fixed, varied)
            }.also { it.attach(scope) }
        val relation = edges.get(scope.create(relationIds)).also { it.attach(scope) }
        val (headProjection, tailProjection) = relation.split(2, 1)
        val fixedProjection = if (corruptHead) tailProjection else headProjection
        val variedProjection = if (corruptHead) headProjection else tailProjection
        val fixedValue = normalized.get(scope.create(fixed)).mul(fixedProjection).expandDims(1)
        val variedValue =
            normalized
                .get(scope.create(varied))
                .reshape(Shape(batch, candidates, dimension))
                .mul(variedProjection.expandDims(1))
        val scores =
            variedValue
                .sub(fixedValue)
                .abs()
                .sum(intArrayOf(2))
                .neg()
                .add(margin)
        return NDList(scores.get(":, 0"), scores.get(":, 1:"))
    }

    /** Compact sparse batches so repeated IDs share a single differentiable normalization. */
    private fun normalizeBatchEntities(
        scope: NDManager,
        table: NDArray,
        fixed: LongArray,
        varied: LongArray,
    ): NDArray {
        val entityRows = HashMap<Long, Long>()
        for (ids in listOf(fixed, varied)) {
            for (index in ids.indices) {
                ids[index] = entityRows.getOrPut(ids[index]) { entityRows.size.toLong() }
            }
        }
        val unique = LongArray(entityRows.size)
        for ((id, row) in entityRows) unique[row.toInt()] = id
        return unitEmbeddingRows(table.get(scope.create(unique)).also { it.attach(scope) }, featureAxis)
    }
}
