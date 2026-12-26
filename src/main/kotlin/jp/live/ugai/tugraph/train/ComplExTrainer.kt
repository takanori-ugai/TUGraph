package jp.live.ugai.tugraph.train

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.training.Trainer
import jp.live.ugai.tugraph.ComplEx
import jp.live.ugai.tugraph.TRIPLE
import java.util.concurrent.ThreadLocalRandom

/** Mini-batch updates used by the authors' FB15k ComplEx experiment. */
internal class ComplExTrainer(
    private val model: ComplEx,
    private val trainer: Trainer,
    private val train: List<LongArray>,
    private val batchSize: Int,
    private val negativeRatio: Int = 10,
    private val regularization: Float = 0.01f,
) {
    private val real = NDIndex(":, 0:${model.dim}")
    private val imaginary = NDIndex(":, ${model.dim}:")

    fun trainEpoch(manager: NDManager) {
        manager.newSubManager().use { epochManager ->
            val rows = LongArray(batchSize * (1 + negativeRatio) * TRIPLE.toInt())
            val labels = epochManager.create(FloatArray(rows.size / TRIPLE.toInt()) { if (it < batchSize) 1f else -1f })
            repeat(train.size / batchSize) {
                sampleBatch(rows)
                epochManager.newSubManager().use { batch ->
                    val triples = batch.create(rows, Shape(labels.size(), TRIPLE))
                    trainer.newGradientCollector().use { gradient ->
                        trainer.forward(NDList(triples)).use { scores ->
                            val loss = batchLoss(batch, triples, scores.singletonOrThrow(), labels)
                            gradient.backward(loss)
                        }
                    }
                    model.getEntities().getGradient().use(::clipGradient)
                    model.getEdges().getGradient().use(::clipGradient)
                    trainer.step()
                }
            }
        }
    }

    private fun sampleBatch(rows: LongArray) {
        val random = ThreadLocalRandom.current()
        val width = TRIPLE.toInt()
        for (i in 0 until batchSize) {
            train[random.nextInt(train.size)].copyInto(rows, i * width)
        }
        for (i in batchSize until rows.size / width) {
            val positiveOffset = ((i - batchSize) % batchSize) * width
            val negativeOffset = i * width
            rows.copyInto(rows, negativeOffset, positiveOffset, positiveOffset + width)
            val endpoint = if (random.nextBoolean()) 0 else 2
            rows[negativeOffset + endpoint] = random.nextLong(model.numEnt)
        }
    }

    internal fun batchLoss(
        batch: NDManager,
        triples: NDArray,
        scores: NDArray,
        labels: NDArray,
    ): NDArray {
        val signed = scores.mul(labels).also { it.attach(batch) }
        val negative = signed.neg().also { it.attach(batch) }
        val perTriple = Activation.softPlus(negative).also { it.attach(batch) }
        val logistic = perTriple.mean().also { it.attach(batch) }
        val head = squaredMean(batch, triples, ":, 0", model.getEntities())
        val relation = squaredMean(batch, triples, ":, 1", model.getEdges())
        val tail = squaredMean(batch, triples, ":, 2", model.getEntities())
        val headAndRelation = head.add(relation).also { it.attach(batch) }
        val allRoles = headAndRelation.add(tail).also { it.attach(batch) }
        // Both complex components have the same length, so their two means sum to twice the combined mean.
        val penalty = allRoles.mul(2f * regularization).also { it.attach(batch) }
        return logistic.add(penalty).also { it.attach(batch) }
    }

    private fun squaredMean(
        batch: NDManager,
        triples: NDArray,
        column: String,
        table: NDArray,
    ): NDArray {
        val ids = triples.get(NDIndex(column)).also { it.attach(batch) }
        val embedding = table.get(ids).also { it.attach(batch) }
        val square = embedding.square().also { it.attach(batch) }
        return square.mean().also { it.attach(batch) }
    }

    internal fun clipGradient(gradient: NDArray) {
        for (component in listOf(real, imaginary)) {
            gradient.get(component).use { part ->
                part.norm().use { norm ->
                    norm.maximum(1f).use { denominator ->
                        part.div(denominator).use { clipped -> gradient.set(component, clipped) }
                    }
                }
            }
        }
    }
}
