package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Parameter
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.NormalInitializer
import ai.djl.util.PairList

/** Canonical polyadic decomposition with independent subject, relation, and object factors. */
internal class CpN3(
    private val entities: Long,
    relations: Long,
    rank: Long,
    initSize: Float,
    private val regularization: Float,
) : AbstractBlock() {
    private val subjects = factor("subjects", Shape(entities, rank), initSize)
    private val predicates = factor("predicates", Shape(Math.multiplyExact(2L, relations), rank), initSize)
    private val objects = factor("objects", Shape(entities, rank), initSize)

    private fun factor(
        name: String,
        shape: Shape,
        initSize: Float,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(shape)
                .optInitializer(NormalInitializer(initSize))
                .build(),
        )

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = arrayOf(Shape(inputs.single()[0], entities), Shape())

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList = score(parameterStore, inputs.singletonOrThrow(), training, includePenalty = true)

    fun candidates(
        store: ParameterStore,
        triples: NDArray,
    ): NDArray = score(store, triples, training = false, includePenalty = false).singletonOrThrow()

    internal fun trainingScores(
        triples: NDArray,
        subjectTable: NDArray,
        predicateTable: NDArray,
        objectTable: NDArray,
    ): NDList = score(triples, subjectTable, predicateTable, objectTable, includePenalty = true)

    private fun score(
        store: ParameterStore,
        triples: NDArray,
        training: Boolean,
        includePenalty: Boolean,
    ): NDList =
        score(
            triples,
            store.getValue(subjects, triples.device, training),
            store.getValue(predicates, triples.device, training),
            store.getValue(objects, triples.device, training),
            includePenalty,
        )

    private fun score(
        triples: NDArray,
        subjectTable: NDArray,
        predicateTable: NDArray,
        objectTable: NDArray,
        includePenalty: Boolean,
    ): NDList {
        val parent = triples.manager
        return parent.newSubManager().use { scope ->
            scope.tempAttachAll(triples)
            val subject = subjectTable.get(triples.get(":, 0")).also { it.attach(scope) }
            val predicate = predicateTable.get(triples.get(":, 1")).also { it.attach(scope) }
            val query = subject.mul(predicate)
            val output = NDList(query.matMul(objectTable.transpose().also { it.attach(scope) }))
            if (includePenalty) {
                val target = objectTable.get(triples.get(":, 2")).also { it.attach(scope) }
                val cubicNorm =
                    subject
                        .abs()
                        .pow(3)
                        .sum()
                        .add(predicate.abs().pow(3).sum())
                        .add(target.abs().pow(3).sum())
                output.add(cubicNorm.mul(regularization / triples.shape[0]))
            }
            output.also { it.attach(parent) }
        }
    }
}
