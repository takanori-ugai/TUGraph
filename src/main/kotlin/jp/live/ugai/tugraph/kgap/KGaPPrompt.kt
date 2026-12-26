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

    private fun tokenLosses(
        scope: NDManager,
        rows: List<TripleKey>,
    ): Pair<NDArray, Long> {
        val prompts = rows.map { instruction(it.head, it.rel) }
        val completions = rows.map { answers[it.tail.toInt()] }
        val width = rows.indices.maxOf { prompts[it].size + completions[it].size }
        val ids = LongArray(rows.size * width) { pad }
        val mask = LongArray(ids.size)
        val labels = LongArray(rows.size * (width - 1))
        val labelMask = FloatArray(labels.size)
        for (i in rows.indices) {
            val input = prompts[i] + completions[i]
            input.copyInto(ids, i * width)
            mask.fill(1, i * width, i * width + input.size)
            val offset = i * (width - 1) + prompts[i].size - 1
            completions[i].copyInto(labels, offset)
            labelMask.fill(1f, offset, offset + completions[i].size)
        }
        val prefix = projectedPrefix(scope, rows)
        val shape = Shape(rows.size.toLong(), width.toLong())
        val logits = model.logits(scope, scope.create(ids, shape), scope.create(mask, shape), prefix)
        val logScores = logits.get(":, 0:${width - 1}, :").logSoftmax(2)
        val outputShape = Shape(rows.size.toLong(), (width - 1).toLong())
        val selected = logScores.gather(scope.create(labels).reshape(rows.size.toLong(), (width - 1).toLong(), 1), 2)
        val losses =
            selected
                .reshape(outputShape)
                .mul(scope.create(labelMask, outputShape))
                .sum(intArrayOf(1))
                .neg()
        return losses to completions.sumOf { it.size.toLong() }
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

    /** Scores candidates for one query while keeping the prompt's KV cache alive across batches. */
    fun <T> withQueryScorer(
        head: Long,
        relation: Long,
        action: ((List<Long>) -> FloatArray) -> T,
    ): T =
        manager.newSubManager().use { owner ->
            val cache =
                owner.newSubManager().use { scope ->
                    val prefix = projectedPrefix(scope, listOf(TripleKey(head, relation, 0)))
                    model.prefill(owner, instruction(head, relation), prefix)
                }
            action { tails ->
                owner.newSubManager().use { scope -> scoreCompletions(scope, tails, cache) }
            }
        }

    private fun scoreCompletions(
        scope: NDManager,
        tails: List<Long>,
        cache: KGaPLlama.QueryCache,
    ): FloatArray {
        if (tails.isEmpty()) return FloatArray(0)
        scope.tempAttachAll(cache.firstTokenLogProbabilities, *cache.keys.toTypedArray(), *cache.values.toTypedArray())
        val completions = tails.map { answers[it.toInt()] }
        val width = completions.maxOf { it.size } - 1
        require(width < cache.remainingTokens) { "Llama input exceeds its context length." }
        val firstIds = scope.create(LongArray(completions.size) { completions[it][0] })
        val first = cache.firstTokenLogProbabilities.get(firstIds)
        if (width == 0) return first.toFloatArray()

        val tokens = LongArray(completions.size * width) { pad }
        val labels = LongArray(tokens.size)
        val mask = FloatArray(tokens.size)
        for ((index, completion) in completions.withIndex()) {
            val offset = index * width
            completion.copyInto(tokens, offset, endIndex = completion.size - 1)
            completion.copyInto(labels, offset, startIndex = 1)
            mask.fill(1f, offset, offset + completion.size - 1)
        }
        // Future padding positions are causally masked and their outputs do not contribute to the score.
        val shape = Shape(completions.size.toLong(), width.toLong())
        val logits = model.suffixLogits(scope, scope.create(tokens, shape), cache)
        val indices = scope.create(labels).reshape(shape[0], shape[1], 1)
        val selected = logits.logSoftmax(2).gather(indices, 2).reshape(shape)
        return first.add(selected.mul(scope.create(mask, shape)).sum(intArrayOf(1))).toFloatArray()
    }

    fun step(rows: List<TripleKey>): Float {
        val loss =
            manager.newSubManager().use { scope ->
                manager.engine.newGradientCollector().use { collector ->
                    val (losses, count) = tokenLosses(scope, rows)
                    val total = losses.sum().div(count)
                    collector.backward(total)
                    total.getFloat()
                }
            }
        kgapUpdate(optimizer, weights)
        return loss
    }

    fun scores(rows: List<TripleKey>): FloatArray = manager.newSubManager().use { tokenLosses(it, rows).first.neg().toFloatArray() }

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
