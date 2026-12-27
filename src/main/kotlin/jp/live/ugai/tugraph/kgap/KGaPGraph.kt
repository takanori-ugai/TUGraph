package jp.live.ugai.tugraph.kgap

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.convolutional.Conv2d
import ai.djl.training.ParameterStore
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.math.ceil
import kotlin.math.sqrt

internal fun NDManager.kgapWeight(vararg dimensions: Long): NDArray =
    randomNormal(0f, 0.02f, Shape(*dimensions), DataType.FLOAT32).also { it.setRequiresGradient(true) }

internal fun kgapUpdate(
    optimizer: Optimizer,
    weights: List<NDArray>,
) {
    weights.forEachIndexed { i, weight ->
        weight.gradient.use { gradient ->
            optimizer.update("kgap-$i", weight, gradient)
            gradient.muli(0f)
        }
    }
}

/** Disentangled neighborhood aggregation and cluster-level link prediction. */
internal class KGaPGraph(
    private val manager: NDManager,
    private val text: NDArray,
    private val entities: Int,
    private val relations: Int,
    train: List<TripleKey>,
    private val width: Long,
    private val clusters: Long,
    layers: Int,
    private val useConvE: Boolean,
) {
    private val featureAxis = intArrayOf(-1)
    private val textProjection = manager.kgapWeight(text.shape[1], width)
    private val loop = manager.kgapWeight(1, width)
    private val projection = List(layers) { manager.kgapWeight(relations + 1L, clusters, width) }
    private val update = List(layers) { manager.kgapWeight(width, width) }
    private val side = ceil(sqrt(width.toDouble())).toLong()
    private val conv =
        if (useConvE) {
            Conv2d
                .builder()
                .setFilters(32)
                .setKernelShape(Shape(3, 3))
                .optPadding(Shape(1, 1))
                .build()
                .also { it.initialize(manager, DataType.FLOAT32, Shape(1, 1, 2 * side, side)) }
        } else {
            null
        }
    private val output = if (useConvE) manager.kgapWeight(64 * side * side, width) else null
    private val bias = if (useConvE) manager.kgapWeight(width) else null
    private val weights =
        listOf(textProjection, loop) + projection + update +
            listOfNotNull(output, bias) +
            conv
                ?.parameters
                ?.values()
                .orEmpty()
                .map { it.array }

    internal fun parameterDataTypes() = weights.map { it.dataType }

    private val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.0001f)).build()

    private data class Neighborhood(
        val sources: NDArray,
        val neighbors: NDArray,
        val relations: NDArray,
        val degree: Long,
    )

    private val neighborhoods: List<Neighborhood>
    private val originalOrder: NDArray

    init {
        val bySource =
            (train.distinct() + List(entities) { TripleKey(it.toLong(), relations.toLong(), it.toLong()) })
                .groupBy { it.head }
        val degrees = bySource.entries.groupBy { it.value.size }
        originalOrder =
            manager.create(
                degrees.values
                    .flatten()
                    .map { it.key }
                    .withIndex()
                    .sortedBy { it.value }
                    .map { it.index.toLong() }
                    .toLongArray(),
            )
        neighborhoods =
            degrees.map { (degree, group) ->
                val edges = group.flatMap { it.value }
                Neighborhood(
                    manager.create(group.map { it.key }.toLongArray()),
                    manager.create(edges.map { it.tail }.toLongArray()),
                    manager.create(edges.map { it.rel }.toLongArray()),
                    degree.toLong(),
                )
            }
    }

    private fun attach(scope: NDManager) {
        scope.tempAttachAll(text, originalOrder, *weights.toTypedArray())
    }

    private fun structure(): NDList {
        val projected = text.matMul(textProjection)
        var entityVectors = projected.get("0:$entities, :").expandDims(1).broadcast(entities.toLong(), clusters, width)
        var relationVectors = projected.get("$entities:, :").concat(loop)
        for (layer in projection.indices) {
            val groups =
                neighborhoods.map { group ->
                    val count = group.sources.size()
                    val relationProjection = projection[layer].get(group.relations).reshape(count, group.degree, clusters, width)
                    val center = entityVectors.get(group.sources).expandDims(1).mul(relationProjection)
                    val neighbor = entityVectors.get(group.neighbors).reshape(count, group.degree, clusters, width).mul(relationProjection)
                    val attention =
                        center
                            .mul(neighbor)
                            .sum(featureAxis)
                            .softmax(1)
                            .expandDims(-1)
                    val relation = relationVectors.get(group.relations).reshape(count, group.degree, 1, width)
                    neighbor
                        .sub(relation)
                        .mul(attention)
                        .sum(intArrayOf(1))
                        .tanh()
                }
            entityVectors = NDArrays.concat(NDList(groups)).get(originalOrder)
            relationVectors = relationVectors.matMul(update[layer])
        }
        return NDList(entityVectors, relationVectors.get("0:$relations, :"))
    }

    fun embeddings(): NDList =
        manager.newSubManager().use { scope ->
            attach(scope)
            structure().also { it.attach(manager) }
        }

    private fun scores(
        scope: NDManager,
        embeddings: NDList,
        triples: List<TripleKey>,
    ): NDArray {
        val table = embeddings[0].swapAxes(0, 1)
        val head = embeddings[0].get(scope.create(triples.map { it.head }.toLongArray()))
        val relation = embeddings[1].get(scope.create(triples.map { it.rel }.toLongArray())).expandDims(1)
        val query =
            if (conv != null) {
                val paddedWidth = side * side

                fun grid(values: NDArray): NDArray {
                    val padded =
                        if (paddedWidth == width) {
                            values
                        } else {
                            values.concat(scope.zeros(Shape(triples.size.toLong(), clusters, paddedWidth - width)), 2)
                        }
                    return padded.reshape(-1, 1, side, side)
                }
                val input = grid(head).concat(grid(relation.broadcast(head.shape)), 2)
                val features = conv.forward(ParameterStore(scope, false), NDList(input), true).singletonOrThrow()
                features
                    .maximum(0f)
                    .reshape(-1, 64 * side * side)
                    .matMul(output!!)
                    .add(bias!!)
                    .maximum(0f)
                    .reshape(head.shape)
            } else {
                head.add(relation)
            }.swapAxes(0, 1)
        val dots = query.matMul(table.swapAxes(1, 2))
        return if (conv != null) {
            dots.swapAxes(0, 1)
        } else {
            val queryNorm = query.square().sum(featureAxis, true)
            val tableNorm = table.square().sum(featureAxis).expandDims(1)
            queryNorm
                .add(tableNorm)
                .sub(dots.mul(2f))
                .maximum(0f)
                .neg()
                .add(12f)
                .swapAxes(0, 1)
        }
    }

    fun step(triples: List<TripleKey>): Float {
        val value =
            manager.newSubManager().use { scope ->
                attach(scope)
                manager.engine.newGradientCollector().use { collector ->
                    val scores = scores(scope, structure(), triples).reshape(-1, entities.toLong())
                    val labels = scope.create(LongArray(triples.size * clusters.toInt()) { triples[it / clusters.toInt()].tail })
                    val logs = scores.logSoftmax(1)
                    val observed = logs.gather(labels.reshape(-1, 1), 1).mean()
                    val top = scores.stopGradient().topK(maxOf(1, (entities + 99) / 100), 1)
                    val confidence = top[0].div(1.5f).softmax(1)
                    val soft =
                        logs
                            .gather(top[1], 1)
                            .mul(confidence)
                            .sum(intArrayOf(1))
                            .mean()
                    val loss = observed.add(soft).mul(-0.5f)
                    collector.backward(loss)
                    loss.getFloat()
                }
            }
        kgapUpdate(optimizer, weights)
        return value
    }
}
