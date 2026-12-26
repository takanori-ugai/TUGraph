package jp.live.ugai.tugraph.kgap

import ai.djl.Model
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.TripleKey
import java.nio.file.Files
import java.nio.file.Path
import java.util.Properties

internal class KGaPPrompt(
    private val manager: NDManager,
    bundle: Path,
    private val embeddings: NDList,
    private val entities: List<String>,
    private val relations: List<String>,
    private val prefixLength: Long,
) : AutoCloseable {
    private val config = Properties().also { props -> Files.newInputStream(bundle.resolve("decoder.properties")).use(props::load) }
    private val layers = config.getProperty("layers").toLong()
    private val hidden = config.getProperty("hidden").toLong()
    private val bos = config.getProperty("bos").toLong()
    private val eos = config.getProperty("eos").toLong()
    private val pad = config.getProperty("pad").toLong()
    private val tokenizer = HuggingFaceTokenizer.newInstance(bundle.resolve("decoder-tokenizer/tokenizer.json"))
    private val model =
        Model.newInstance("decoder", manager.device, "PyTorch").also { model ->
            model.load(bundle, "decoder", mapOf("trainParam" to "true"))
            model.block.parameters
                .values()
                .forEach { it.array.setRequiresGradient(false) }
        }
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
        scope.tempAttachAll(*weights.toTypedArray(), embeddings[0], embeddings[1])
        val head = embeddings[0].get(scope.create(rows.map { it.head }.toLongArray()))
        val relation = embeddings[1].get(scope.create(rows.map { it.rel }.toLongArray())).expandDims(1)
        val prefix =
            head
                .concat(relation, 1)
                .matMul(weights[0])
                .add(weights[1])
                .tanh()
                .matMul(weights[2])
                .add(weights[3])
                .reshape(rows.size.toLong(), groups, layers, prefixLength, hidden)
                .swapAxes(1, 2)
                .reshape(rows.size.toLong(), layers, groups * prefixLength, hidden)
        val shape = Shape(rows.size.toLong(), width.toLong())
        // DJL inference mode creates tensors incompatible with the traced decoder.
        val logits =
            model.block
                .forward(ParameterStore(scope, false), NDList(scope.create(ids, shape), scope.create(mask, shape), prefix), true)
                .singletonOrThrow()
                .also { it.attach(scope) }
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
        path.toAbsolutePath().parent?.let { Files.createDirectories(it) }
        Files.newOutputStream(path).use { NDList(weights + embeddings).encode(it) }
    }

    override fun close() {
        model.close()
        tokenizer.close()
    }
}
