package jp.live.ugai.tugraph.kgap

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.TripleKey
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

internal class KGaPPrompt(
    private val manager: NDManager,
    bundle: Path,
    private val embeddings: NDList,
    private val entities: List<String>,
    private val relations: List<String>,
    private val prefixLength: Long,
) : AutoCloseable {
    private val directory = bundle.resolve("decoder")
    private val model = KGaPLlama(manager, directory)
    private val layers = model.layers
    private val hidden = model.hidden
    private val tokenizer = HuggingFaceTokenizer.newInstance(directory.resolve("tokenizer.json"))
    private val bos = model.tokenId(tokenizer, "bos") ?: -1
    private val eos = requireNotNull(model.tokenId(tokenizer, "eos")) { "Llama must define an EOS token." }
    private val pad = model.tokenId(tokenizer, "pad") ?: eos
    private val graphWidth = embeddings[0].shape[2]
    private val groups = embeddings[0].shape[1] + 1
    private val weights =
        listOf(
            manager.kgapWeight(graphWidth, 200),
            manager.kgapWeight(200),
            manager.kgapWeight(200, layers * hidden * prefixLength),
            manager.kgapWeight(layers * hidden * prefixLength),
        )
    private val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.0001f)).build()
    private val answers = entities.map { tokenizer.encode(" $it", false, false).ids + eos }

    init {
        require(answers.map { it.toList() }.distinct().size == entities.size) { "Entity labels must tokenize distinctly." }
    }

    private fun instruction(
        head: Long,
        relation: Long,
    ): LongArray {
        val text =
            "Predict the missing tail entity in this knowledge graph triple.\n" +
                "Head: ${entities[head.toInt()]}\nRelation: ${relations[relation.toInt()]}\nTail:"
        val ids =
            tokenizer
                .encode(text, false, false)
                .ids
                .takeLast(72)
                .toLongArray()
        return if (bos < 0) ids else longArrayOf(bos) + ids
    }

    private data class TokenBatch(
        val ids: LongArray,
        val mask: LongArray,
        val shape: Shape,
        val answerStarts: IntArray,
        val answers: List<LongArray>,
    )

    private fun tokenBatch(rows: List<TripleKey>): TokenBatch {
        val prompts = rows.map { instruction(it.head, it.rel) }
        val completions = rows.map { answers[it.tail.toInt()] }
        val width = rows.indices.maxOf { prompts[it].size + completions[it].size }
        val ids = LongArray(rows.size * width) { pad }
        val mask = LongArray(ids.size)
        for (i in rows.indices) {
            val input = prompts[i] + completions[i]
            input.copyInto(ids, i * width)
            mask.fill(1, i * width, i * width + input.size)
        }
        return TokenBatch(ids, mask, Shape(rows.size.toLong(), width.toLong()), IntArray(rows.size) { prompts[it].size - 1 }, completions)
    }

    private fun projectedPrefix(
        scope: NDManager,
        rows: List<TripleKey>,
    ): NDArray {
        scope.tempAttachAll(*weights.toTypedArray(), embeddings[0], embeddings[1])
        val head = embeddings[0].get(scope.create(rows.map { it.head }.toLongArray()))
        val relation = embeddings[1].get(scope.create(rows.map { it.rel }.toLongArray())).expandDims(1)
        return head
            .concat(relation, 1)
            .matMul(weights[0])
            .add(weights[1])
            .tanh()
            .matMul(weights[2])
            .add(weights[3])
            .reshape(rows.size.toLong(), groups, layers, prefixLength, hidden)
            .swapAxes(1, 2)
            .reshape(rows.size.toLong(), layers, groups * prefixLength, hidden)
    }

    private fun tokenLosses(
        scope: NDManager,
        rows: List<TripleKey>,
    ): NDArray {
        val batch = tokenBatch(rows)
        val width = batch.shape[1].toInt()
        val labels = LongArray(rows.size * (width - 1))
        val labelMask = FloatArray(labels.size)
        for ((index, answer) in batch.answers.withIndex()) {
            val offset = index * (width - 1) + batch.answerStarts[index]
            answer.copyInto(labels, offset)
            labelMask.fill(1f, offset, offset + answer.size)
        }
        val logits =
            model.logits(
                scope,
                scope.create(batch.ids, batch.shape),
                scope.create(batch.mask, batch.shape),
                projectedPrefix(scope, rows),
            )
        val outputShape = Shape(batch.shape[0], batch.shape[1] - 1)
        val selected =
            logits
                .get(":, 0:${width - 1}, :")
                .logSoftmax(2)
                .gather(scope.create(labels).reshape(outputShape[0], outputShape[1], 1), 2)
        return selected
            .reshape(outputShape)
            .mul(scope.create(labelMask, outputShape))
            .sum(intArrayOf(1))
            .neg()
    }

    private fun trainingLoss(
        scope: NDManager,
        rows: List<TripleKey>,
    ): NDArray {
        val batch = tokenBatch(rows)
        val count = batch.answers.sumOf { it.size }
        val positions = LongArray(count)
        val labels = LongArray(count)
        var offset = 0
        for ((index, answer) in batch.answers.withIndex()) {
            val start = index * batch.shape[1] + batch.answerStarts[index]
            for ((position, token) in answer.withIndex()) {
                positions[offset] = start + position
                labels[offset++] = token
            }
        }
        // Each answer token, including EOS, is predicted by the preceding text position.
        val logits =
            model.logits(
                scope,
                scope.create(batch.ids, batch.shape),
                scope.create(batch.mask, batch.shape),
                projectedPrefix(scope, rows),
                outputPositions = scope.create(positions),
            )
        return logits
            .logSoftmax(1)
            .gather(scope.create(labels).reshape(-1, 1), 1)
            .mean()
            .neg()
    }

    fun step(rows: List<TripleKey>): Float {
        val loss =
            manager.newSubManager().use { scope ->
                manager.engine.newGradientCollector().use { collector ->
                    val total = trainingLoss(scope, rows)
                    collector.backward(total)
                    total.getFloat()
                }
            }
        kgapUpdate(optimizer, weights)
        return loss
    }

    fun scores(rows: List<TripleKey>): FloatArray = manager.newSubManager().use { tokenLosses(it, rows).neg().toFloatArray() }

    fun save(path: Path) {
        val destination = path.toAbsolutePath()
        Files.createDirectories(destination.parent)
        val temporary = Files.createTempFile(destination.parent, ".kgap-", ".params")
        try {
            Files.newOutputStream(temporary).use { NDList(weights + embeddings).encode(it) }
            try {
                Files.move(temporary, destination, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(temporary, destination, StandardCopyOption.REPLACE_EXISTING)
            }
        } finally {
            Files.deleteIfExists(temporary)
        }
    }

    override fun close() {
        tokenizer.close()
    }
}
