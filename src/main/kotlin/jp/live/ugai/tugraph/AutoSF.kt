package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Parameter
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import ai.djl.util.PairList
import kotlin.math.sqrt

/** Dataset-specific structures and training defaults from the authors' evaluate.py. */
enum class AutoSFProfile(
    val cliName: String,
    val dimension: Int,
    val batchSize: Int,
    val learningRate: Float,
    val decay: Float,
    val regularization: Float,
    tailOrder: List<Int>,
    vararg extraTerms: Term,
) {
    FB15K("fb15k", 2048, 256, 0.704f, 0.991f, 3.49e-5f, listOf(3, 2, 1, 0), Term(0, 1, 1, 1), Term(1, 2, 0, 1)),
    FB15K_237("fb15k-237", 2048, 512, 0.178f, 0.991f, 0.00252f, listOf(2, 1, 3, 0)),
    WN18(
        "wn18",
        1024,
        256,
        0.109f,
        0.991f,
        0.0003245f,
        listOf(3, 2, 1, 0),
        Term(3, 3, 2, -1),
        Term(2, 0, 3, -1),
        Term(0, 1, 1, 1),
        Term(1, 2, 0, 1),
        Term(2, 2, 0, -1),
        Term(0, 1, 2, -1),
    ),
    WN18RR(
        "wn18rr",
        512,
        512,
        0.471f,
        0.99f,
        5.92e-5f,
        listOf(1, 0, 2, 3),
        Term(1, 3, 1, 1),
        Term(0, 3, 0, 1),
        Term(3, 0, 2, -1),
        Term(2, 1, 3, -1),
        Term(3, 1, 1, -1),
        Term(1, 0, 3, -1),
    ),
    YAGO3_10(
        "yago3-10",
        1024,
        2048,
        0.9514f,
        0.991f,
        0.0002178f,
        listOf(0, 1, 2, 3),
        Term(3, 1, 1, -1),
        Term(1, 2, 3, -1),
    ),
    ;

    data class Term(
        val head: Int,
        val relation: Int,
        val tail: Int,
        val sign: Int,
    )

    internal val terms = tailOrder.mapIndexed { index, tail -> Term(index, index, tail, 1) } + extraTerms
}

/** Four-block bilinear scoring with a shared entity table for both directions. */
class AutoSF(
    private val numEntities: Long,
    numRelations: Long,
    private val profile: AutoSFProfile = AutoSFProfile.FB15K,
    dimension: Int = profile.dimension,
) : AbstractBlock() {
    init {
        require(numEntities > 0 && numRelations > 0)
        require(dimension > 0 && dimension % 4 == 0) { "AutoSF dimension must be a positive multiple of four." }
    }

    private val entities = embedding("entities", numEntities, dimension)
    private val relations = embedding("relations", numRelations, dimension)
    private val byHead = profile.terms.groupBy { it.head }
    private val byTail = profile.terms.groupBy { it.tail }

    private fun embedding(
        name: String,
        rows: Long,
        dimension: Int,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(Shape(rows, dimension.toLong()))
                .optInitializer(UniformInitializer(sqrt(6.0 / (rows.toDouble() + dimension)).toFloat()))
                .build(),
        )

    internal fun projectEntities() {
        val table = entities.array
        table.norm(intArrayOf(1), true).use { norms ->
            norms.maximum(1f).use { divisors -> table.divi(divisors) }
        }
    }

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> {
        val shape = inputs.single()
        require(shape.dimension() == 2 && shape[1] == TRIPLE) { "Expected a batch of (head, relation, tail) triples." }
        val scores = Shape(shape[0], numEntities)
        return arrayOf(scores, scores, Shape())
    }

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val triples = inputs.singletonOrThrow()
        getOutputShapes(arrayOf(triples.shape))
        val parent = triples.manager
        return parent.newSubManager().use { scope ->
            val scoped = triples.reshape(triples.shape).also { it.attach(scope) }
            val table = parameterStore.getValue(entities, triples.device, training)
            val relation = lookup(parameterStore.getValue(relations, triples.device, training), scoped, 1)
            val relationBlocks = relation.split(4, 1)
            val candidates = table.transpose().also { it.attach(scope) }
            val tails = project(lookup(table, scoped, 0), relationBlocks, false).matMul(candidates)
            val heads = project(lookup(table, scoped, 2), relationBlocks, true).matMul(candidates)
            NDList(heads, tails, relation.square().sum()).also { it.attach(parent) }
        }
    }

    internal fun candidates(
        store: ParameterStore,
        triples: NDArray,
        predictHead: Boolean,
    ): NDArray {
        val parent = triples.manager
        return parent.newSubManager().use { scope ->
            val scoped = triples.reshape(triples.shape).also { it.attach(scope) }
            val table = store.getValue(entities, triples.device, false)
            val relation = lookup(store.getValue(relations, triples.device, false), scoped, 1)
            val fixed = lookup(table, scoped, if (predictHead) 2 else 0)
            val candidates = table.transpose().also { it.attach(scope) }
            project(fixed, relation.split(4, 1), predictHead).matMul(candidates).also { it.attach(parent) }
        }
    }

    private fun lookup(
        table: NDArray,
        triples: NDArray,
        column: Int,
    ): NDArray = table.get(triples.get(":, $column")).also { it.attach(triples.manager) }

    private fun project(
        fixed: NDArray,
        relations: NDList,
        predictHead: Boolean,
    ): NDArray {
        val blocks = fixed.split(4, 1)
        val groups = if (predictHead) byHead else byTail
        val output =
            (0..3).map { target ->
                groups
                    .getValue(target)
                    .map { term ->
                        val entity = if (predictHead) term.tail else term.head
                        blocks[entity].mul(relations[term.relation]).mul(term.sign)
                    }.reduce { sum, value -> sum.add(value) }
            }
        return ai.djl.ndarray.NDArrays
            .concat(NDList(output), 1)
    }
}
