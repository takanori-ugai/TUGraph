package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.Parameter
import ai.djl.nn.convolutional.Conv2d
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.BatchNorm
import ai.djl.nn.norm.Dropout
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.UniformInitializer
import ai.djl.util.PairList
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.math.sqrt

enum class CompGCNComposition {
    SUBTRACTION,
    MULTIPLICATION,
    CORRELATION,
}

enum class CompGCNDecoder {
    TRANSE,
    DISTMULT,
    CONVE,
}

/** Fixed, directional training adjacency. Each row contributes to its source vertex. */
internal class CompGCNAdjacency(
    manager: NDManager,
    entityCount: Int,
    rows: List<TripleKey>,
) {
    private data class Group(
        val neighbors: NDArray,
        val relations: NDArray,
        val normalizers: NDArray,
        val degree: Long,
    )

    private val order: NDArray
    private val groups: List<Group>

    init {
        val edges = rows.groupBy { it.head }
        val incomingDegrees = rows.groupingBy { it.tail }.eachCount()
        val byDegree = edges.entries.groupBy { it.value.size }
        val restore = LongArray(entityCount) { edges.size.toLong() }
        var position = 0L
        groups =
            byDegree.flatMap { (degree, group) ->
                group.chunked((8192 / degree).coerceAtLeast(1)).map { vertices ->
                    for (vertex in vertices) restore[vertex.key.toInt()] = position++
                    val links = vertices.flatMap { it.value }
                    Group(
                        manager.create(links.map { it.tail }.toLongArray()),
                        manager.create(links.map { it.rel }.toLongArray()),
                        manager.create(
                            FloatArray(links.size) { i ->
                                val incomingDegree = incomingDegrees.getValue(links[i].tail)
                                (1.0 / sqrt(degree.toDouble() * incomingDegree)).toFloat()
                            },
                            Shape(links.size.toLong(), 1),
                        ),
                        degree.toLong(),
                    )
                }
            }
        order = manager.create(restore)
    }

    fun aggregate(
        scope: NDManager,
        entities: NDArray,
        relations: NDArray,
        composition: CompGCNComposition,
    ): NDArray {
        val width = entities.shape[1]
        val parts =
            groups.map { group ->
                val nearby = entities.get(group.neighbors).also { it.attach(scope) }
                val edgeRelations = relations.get(group.relations).also { it.attach(scope) }
                val messages = composeCompGCN(nearby, edgeRelations, composition)
                messages
                    .mul(group.normalizers)
                    .reshape(-1, group.degree, width)
                    .sum(intArrayOf(1))
            }
        val zero = scope.zeros(Shape(1, width), entities.dataType)
        return NDArrays.concat(NDList(parts + zero)).get(order)
    }

    fun aggregateCorrelation(
        scope: NDManager,
        conjugateEntities: NDArray,
        relations: NDArray,
        width: Long,
    ): NDArray {
        val frequencies = conjugateEntities.shape[1]
        val parts =
            groups.map { group ->
                val nearby = conjugateEntities.get(group.neighbors).also { it.attach(scope) }
                val edgeRelations = relations.get(group.relations).also { it.attach(scope) }
                nearby
                    .mul(edgeRelations)
                    .mul(group.normalizers)
                    .reshape(-1, group.degree, frequencies)
                    .sum(intArrayOf(1))
            }
        // The inverse transform is linear, so take it after the weighted edge reduction.
        val reduced =
            if (parts.isEmpty()) {
                scope.zeros(Shape(1, width), DataType.FLOAT32)
            } else {
                val spectra = NDArrays.concat(NDList(parts))
                val spatial = spectra.irfft(width, 1)
                spatial.concat(scope.zeros(Shape(1, width), spatial.dataType), 0)
            }
        return reduced.get(order)
    }
}

internal fun composeCompGCN(
    entities: NDArray,
    relations: NDArray,
    composition: CompGCNComposition,
): NDArray =
    when (composition) {
        CompGCNComposition.SUBTRACTION -> {
            entities.sub(relations)
        }

        CompGCNComposition.MULTIPLICATION -> {
            entities.mul(relations)
        }

        CompGCNComposition.CORRELATION -> {
            entities
                .rfft(entities.shape[1], 1)
                .conj()
                .mul(relations.rfft(entities.shape[1], 1))
                .irfft(entities.shape[1], 1)
        }
    }

internal class CompGCN(
    private val numEntities: Long,
    numRelations: Long,
    private val width: Long,
    layers: Int,
    bases: Int,
    private val original: CompGCNAdjacency,
    private val inverse: CompGCNAdjacency,
    private val composition: CompGCNComposition,
    private val decoder: CompGCNDecoder,
    gridHeight: Long,
) : AbstractBlock() {
    private val relationRows = if (decoder == CompGCNDecoder.TRANSE && bases == 0) numRelations else 2 * numRelations
    private val nodeTable = weight("entities", numEntities, width)
    private val relationTable = weight("relations", if (bases > 0) bases.toLong() else relationRows, width)
    private val basisWeights = if (bases > 0) weight("basisWeights", relationRows, bases.toLong()) else null
    private val tailBias =
        if (decoder == CompGCNDecoder.TRANSE) {
            null
        } else {
            addParameter(
                Parameter
                    .builder()
                    .setName("tailBias")
                    .setType(Parameter.Type.BIAS)
                    .optShape(Shape(numEntities))
                    .build(),
            )
        }
    private val graphLayers =
        List(layers) { index ->
            addChildBlock("gcn$index", Layer(width, original, inverse, composition))
        }
    private val conv = if (decoder == CompGCNDecoder.CONVE) addChildBlock("convE", CompGCNConvE(width, gridHeight)) else null

    private fun weight(
        name: String,
        rows: Long,
        cols: Long,
    ): Parameter = addParameter(matrixParameter(name, rows, cols))

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        for (layer in graphLayers) layer.initialize(manager, dataType, Shape(numEntities, width), Shape(relationRows, width))
        conv?.initialize(manager, dataType, Shape(1, width), Shape(1, width))
    }

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = arrayOf(Shape(inputs[0][0], numEntities))

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val queries = inputs.singletonOrThrow()
        val owner = queries.manager
        return owner.newSubManager().use { scope ->
            scope.tempAttachAll(queries)
            val encoded = encode(scope, parameterStore, training)
            NDList(score(queries, encoded, parameterStore, training).also { it.attach(owner) })
        }
    }

    data class Encoding(
        val entities: NDArray,
        val relations: NDArray,
    )

    fun encode(
        scope: NDManager,
        store: ParameterStore,
        training: Boolean,
    ): Encoding {
        var entities = store.getValue(nodeTable, scope.device, training).get(":, :").also { it.attach(scope) }
        var relations = store.getValue(relationTable, scope.device, training).get(":, :").also { it.attach(scope) }
        relations =
            when {
                basisWeights != null -> {
                    store
                        .getValue(basisWeights, scope.device, training)
                        .get(":, :")
                        .also { it.attach(scope) }
                        .matMul(relations)
                }

                decoder == CompGCNDecoder.TRANSE -> {
                    relations.concat(relations.neg(), 0)
                }

                else -> {
                    relations
                }
            }
        for (layer in graphLayers) {
            val updated = layer.forward(store, NDList(entities, relations), training)
            entities = Dropout.dropout(updated[0], 0.3f, training).head()
            relations = updated[1]
        }
        return Encoding(entities, relations)
    }

    fun score(
        queries: NDArray,
        encoding: Encoding,
        store: ParameterStore,
        training: Boolean,
    ): NDArray {
        val scope = queries.manager
        val head = encoding.entities.get(queries.get(":, 0")).also { it.attach(scope) }
        val relation = encoding.relations.get(queries.get(":, 1")).also { it.attach(scope) }
        if (decoder == CompGCNDecoder.TRANSE) {
            val candidates = encoding.entities.expandDims(0).also { it.attach(scope) }
            return head
                .add(relation)
                .expandDims(1)
                .sub(candidates)
                .abs()
                .sum(intArrayOf(2))
                .neg()
                .add(40f)
        }
        val query = conv?.forward(store, NDList(head, relation), training)?.head() ?: head.mul(relation)
        val bias = store.getValue(checkNotNull(tailBias), queries.device, training)
        val candidates = encoding.entities.transpose().also { it.attach(scope) }
        return query.matMul(candidates).add(bias)
    }

    private class Layer(
        width: Long,
        private val original: CompGCNAdjacency,
        private val inverse: CompGCNAdjacency,
        private val composition: CompGCNComposition,
    ) : AbstractBlock() {
        private val originalWeight = addParameter(matrixParameter("original", width, width))
        private val inverseWeight = addParameter(matrixParameter("inverse", width, width))
        private val loopWeight = addParameter(matrixParameter("loop", width, width))
        private val loopRelation = addParameter(matrixParameter("loopRelation", 1, width))
        private val relationWeight = addParameter(matrixParameter("relationWeight", width, width))
        private val norm = addChildBlock("norm", BatchNorm.builder().build())

        override fun initializeChildBlocks(
            manager: NDManager,
            dataType: DataType,
            vararg inputShapes: Shape,
        ) {
            norm.initialize(manager, dataType, inputShapes[0])
        }

        override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = inputs.copyOf()

        override fun forwardInternal(
            parameterStore: ParameterStore,
            inputs: NDList,
            training: Boolean,
            params: PairList<String, Any>?,
        ): NDList {
            val entities = inputs[0]
            val relations = inputs[1]
            val scope = entities.manager
            val width = entities.shape[1]

            fun weights(parameter: Parameter) = parameterStore.getValue(parameter, entities.device, training)
            val loopRelation = weights(loopRelation)
            val (originalMessages, inverseMessages, loopMessages) =
                if (composition == CompGCNComposition.CORRELATION) {
                    val conjugateEntities = entities.rfft(width, 1).conj()
                    val relationSpectra = relations.rfft(width, 1)
                    val loopSpectrum = loopRelation.rfft(width, 1).also { it.attach(scope) }
                    Triple(
                        original.aggregateCorrelation(scope, conjugateEntities, relationSpectra, width),
                        inverse.aggregateCorrelation(scope, conjugateEntities, relationSpectra, width),
                        conjugateEntities.mul(loopSpectrum).irfft(width, 1),
                    )
                } else {
                    val loop = loopRelation.repeat(0, entities.shape[0]).also { it.attach(scope) }
                    Triple(
                        original.aggregate(scope, entities, relations, composition),
                        inverse.aggregate(scope, entities, relations, composition),
                        composeCompGCN(entities, loop, composition),
                    )
                }
            val forward = originalMessages.matMul(weights(originalWeight))
            val backward = inverseMessages.matMul(weights(inverseWeight))
            val loops = loopMessages.matMul(weights(loopWeight))
            val aggregate =
                Dropout
                    .dropout(forward, 0.1f, training)
                    .head()
                    .add(Dropout.dropout(backward, 0.1f, training).head())
                    .add(loops)
                    .div(3f)
            val normalized = norm.forward(parameterStore, NDList(aggregate), training && entities.shape[0] > 1).head()
            return NDList(Activation.tanh(normalized), relations.matMul(weights(relationWeight)))
        }
    }
}

private fun matrixParameter(
    name: String,
    rows: Long,
    cols: Long,
): Parameter =
    Parameter
        .builder()
        .setName(name)
        .setType(Parameter.Type.WEIGHT)
        .optInitializer(UniformInitializer(sqrt(6.0 / (rows.toDouble() + cols)).toFloat()))
        .optShape(Shape(rows, cols))
        .build()

private class CompGCNConvE(
    private val width: Long,
    private val gridHeight: Long,
) : AbstractBlock() {
    private val gridWidth = width / gridHeight
    private val filters = 16
    private val conv =
        addChildBlock(
            "conv",
            Conv2d
                .builder()
                .setFilters(filters)
                .setKernelShape(Shape(3, 3))
                .build(),
        )
    private val projection = addChildBlock("projection", Linear.builder().setUnits(width).build())
    private val inputNorm = addChildBlock("inputNorm", BatchNorm.builder().build())
    private val featureNorm = addChildBlock("featureNorm", BatchNorm.builder().build())
    private val hiddenNorm = addChildBlock("hiddenNorm", BatchNorm.builder().build())
    private val features = filters * (2 * gridHeight - 2) * (gridWidth - 2)

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val grid = Shape(1, 1, 2 * gridHeight, gridWidth)
        inputNorm.initialize(manager, dataType, grid)
        conv.initialize(manager, dataType, grid)
        featureNorm.initialize(manager, dataType, conv.getOutputShapes(arrayOf(grid))[0])
        projection.initialize(manager, dataType, Shape(1, features))
        hiddenNorm.initialize(manager, dataType, Shape(1, width))
    }

    override fun getOutputShapes(inputs: Array<Shape>): Array<Shape> = arrayOf(inputs[0])

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val batch = inputs[0].shape[0]

        fun run(
            block: AbstractBlock,
            tensor: NDArray,
            train: Boolean = training,
        ) = block.forward(parameterStore, NDList(tensor), train).head()

        val grid = inputs[0].expandDims(2).concat(inputs[1].expandDims(2), 2).reshape(batch, 1, 2 * gridHeight, gridWidth)
        val maps = Activation.relu(run(featureNorm, run(conv, run(inputNorm, grid))))
        val hidden = run(projection, Dropout.dropout(maps, 0.3f, training).head().reshape(batch, features))
        return NDList(Activation.relu(run(hiddenNorm, Dropout.dropout(hidden, 0.3f, training).head(), training && batch > 1)))
    }
}
