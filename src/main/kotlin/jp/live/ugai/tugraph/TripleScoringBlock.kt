package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Parameter
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import ai.djl.util.PairList
import kotlin.math.sqrt

/** Shared embedding lookup and batched scoring for knowledge graph triples. */
abstract class TripleScoringBlock(
    numEntities: Long,
    numRelations: Long,
    protected val dimension: Long,
    val higherIsBetter: Boolean,
) : AbstractBlock() {
    private val headIndex = NDIndex(":, 0")
    private val relationIndex = NDIndex(":, 1")
    private val tailIndex = NDIndex(":, 2")
    protected val featureAxis = intArrayOf(1)

    init {
        require(numEntities > 0 && numRelations > 0 && dimension > 0)
        setInitializer(UniformInitializer(1f / sqrt(dimension.toDouble()).toFloat()), Parameter.Type.WEIGHT)
    }

    private val entities = weight("entities", numEntities, dimension)
    private val relations = weight("relations", numRelations, dimension)

    protected fun weight(
        name: String,
        vararg dimensions: Long,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(Shape(*dimensions))
                .build(),
        )

    final override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val outputs = NDList(inputs.size)
        for (input in inputs) {
            val parent = input.manager
            val output =
                parent.newSubManager().use { scope ->
                    val triples = input.reshape(input.size() / TRIPLE, TRIPLE).also { it.attach(scope) }
                    val heads = triples.get(headIndex)
                    val relations = triples.get(relationIndex)
                    val tails = triples.get(tailIndex)
                    val entityTable = parameterStore.getValue(entities, input.device, training)
                    val relationTable = parameterStore.getValue(this.relations, input.device, training)
                    val head = entityTable.get(heads).also { it.attach(scope) }
                    val relation = relationTable.get(relations).also { it.attach(scope) }
                    val tail = entityTable.get(tails).also { it.attach(scope) }
                    score(parameterStore, training, head, relation, tail, heads, relations, tails).also { it.attach(parent) }
                }
            outputs.add(output)
        }
        return outputs
    }

    protected abstract fun score(
        parameterStore: ParameterStore,
        training: Boolean,
        head: NDArray,
        relation: NDArray,
        tail: NDArray,
        headIds: NDArray,
        relationIds: NDArray,
        tailIds: NDArray,
    ): NDArray

    final override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = Array(inputs.size) { Shape(inputs[it].size() / TRIPLE) }
}
