package jp.live.ugai.tugraph.demo

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.kgap.KGaPBert
import jp.live.ugai.tugraph.kgap.KGaPGraph
import jp.live.ugai.tugraph.kgap.KGaPPrompt
import jp.live.ugai.tugraph.kgap.kgapWeightShards
import jp.live.ugai.tugraph.train.TripleKey
import java.io.DataOutputStream
import java.io.OutputStream
import java.nio.file.Files
import java.nio.file.Path
import java.security.DigestOutputStream
import java.security.MessageDigest
import kotlin.random.Random

data class KGaPRunOptions(
    val entityDescriptions: Path,
    val relationDescriptions: Path,
    val bundle: Path,
    val output: Path? = null,
    val clusters: Long = 2,
    val graphEpochs: Int = 15,
    val batchSize: Int = 8,
    val width: Long = 200,
    val prefixLength: Long = 10,
    val graphScorer: String = "conve",
    val graphBatchSize: Int? = null,
)

private fun descriptions(path: Path): List<String> {
    val descriptions =
        path
            .toFile()
            .readLines()
            .filter { it.isNotBlank() }
            .map { row ->
                val fields = row.split('\t', limit = 2)
                require(fields.size == 2 && fields[1].isNotBlank()) { "$path must contain ID<TAB>description." }
                fields[0].toInt() to fields[1].trim()
            }.sortedBy { it.first }
    require(descriptions.isNotEmpty() && descriptions.withIndex().all { (i, row) -> i == row.first })
    return descriptions.map { it.second }
}

private fun encodeKGaPText(
    manager: NDManager,
    bundle: Path,
    descriptions: List<String>,
    batchSize: Int,
): NDArray =
    manager.newSubManager().use { encoderManager ->
        val directory = bundle.resolve("encoder")
        val encoder = KGaPBert(encoderManager, directory)
        HuggingFaceTokenizer.newInstance(directory.resolve("tokenizer.json")).use { tokenizer ->
            val batches =
                descriptions.chunked(batchSize).map { texts ->
                    encoderManager.newSubManager().use { scope ->
                        val rows = texts.map { tokenizer.encode(it, true, false).ids.take(128) }
                        val width = rows.maxOf { it.size }.coerceAtLeast(1)
                        val ids = LongArray(rows.size * width)
                        val mask = LongArray(ids.size)
                        rows.forEachIndexed { i, tokens ->
                            tokens.forEachIndexed { j, id -> ids[i * width + j] = id }
                            mask.fill(1, i * width, i * width + tokens.size)
                        }
                        val shape = Shape(rows.size.toLong(), width.toLong())
                        encoder
                            .encode(scope, scope.create(ids, shape), scope.create(mask, shape))
                            .also { it.attach(encoderManager) }
                    }
                }
            NDArrays.concat(NDList(batches)).also { it.attach(manager) }
        }
    }

internal fun runKGaP(
    manager: NDManager,
    data: EmbeddingDataset,
    options: EmbeddingRunOptions,
    testOnly: Boolean,
    onResult: (LinkPredictionResult) -> Unit,
): List<LinkPredictionResult> {
    val splits =
        if (testOnly) {
            listOf(EvaluationSplit.TEST to requireNotNull(data.test) { "Test-only evaluation requires test data." })
        } else {
            data.evaluationSplits()
        }
    val settings = requireNotNull(options.kgap) { "KGaP requires entity descriptions, relation descriptions and a model bundle." }
    require(settings.graphScorer in setOf("conve", "transe")) { "KGaP graph scorer must be conve or transe." }
    require(
        listOf(settings.clusters, settings.graphEpochs.toLong(), settings.batchSize.toLong(), settings.width, settings.prefixLength).all {
            it > 0
        },
    )
    val graphBatchSize = settings.graphBatchSize ?: settings.batchSize
    require(graphBatchSize > 0) { "KGaP graph batch size must be positive." }
    val entities = descriptions(settings.entityDescriptions)
    val originalRelations = descriptions(settings.relationDescriptions)
    require(data.numEntities <= entities.size && data.numRelations <= originalRelations.size) {
        "KGaP triple IDs exceed the description tables."
    }
    val relations = originalRelations + originalRelations.map { "reverse $it" }
    val random = Random(options.seed ?: 42)

    fun inverse(row: TripleKey) = TripleKey(row.tail, row.rel + originalRelations.size, row.head)
    val modelInput = options.modelInput
    val train = if (modelInput == null) data.train.keys().let { it + it.map(::inverse) } else emptyList()
    val output = options.modelOutput
    val hasMetadata = modelInput?.let(::isEmbeddingCheckpoint) == true
    val fingerprint =
        if (hasMetadata || output != null) {
            kgapAssetsFingerprint(settings, entities, originalRelations)
        } else {
            null
        }
    val saved =
        modelInput?.let { path ->
            if (hasMetadata) {
                var weights: NDList? = null
                readEmbeddingCheckpoint(path, "kgap", data) { input ->
                    val expected = checkNotNull(fingerprint)
                    require(input.readNBytes(expected.size).contentEquals(expected)) {
                        "KGaP checkpoint descriptions, decoder files or prefix length differ from this run."
                    }
                    weights = NDList.decode(manager, input)
                }
                checkNotNull(weights)
            } else {
                println("KGaP checkpoint has no asset metadata. Using the supplied descriptions and decoder.")
                Files.newInputStream(path).buffered().use { NDList.decode(manager, it) }
            }
        }
    return saved.use { checkpoint ->
        val embeddings =
            if (checkpoint != null) {
                require(checkpoint.size == 6) { "Invalid KGaP checkpoint." }
                val entityGraph = checkpoint[4]
                val relationGraph = checkpoint[5]
                require(
                    entityGraph.shape.dimension() == 3 && entityGraph.shape[0] == entities.size.toLong() &&
                        relationGraph.shape == Shape(relations.size.toLong(), entityGraph.shape[2]),
                ) { "KGaP checkpoint graph shapes differ from this run." }
                NDList(entityGraph.duplicate(), relationGraph.duplicate())
            } else {
                val text = encodeKGaPText(manager, settings.bundle, entities + relations, settings.batchSize)
                val graph =
                    KGaPGraph(
                        manager,
                        text,
                        entities.size,
                        relations.size,
                        train,
                        settings.width,
                        settings.clusters,
                        2,
                        useConvE = settings.graphScorer == "conve",
                    )
                repeat(settings.graphEpochs) { epoch ->
                    val loss =
                        train
                            .shuffled(random)
                            .chunked(graphBatchSize)
                            .map(graph::step)
                            .average()
                    println("DKGL epoch ${epoch + 1}: loss=$loss")
                }
                graph.embeddings()
            }
        embeddings.use {
            KGaPPrompt(manager, settings.bundle, embeddings, entities, relations, settings.prefixLength).use { prompt ->
                if (checkpoint != null) {
                    prompt.loadParameters(checkpoint)
                    println("Loaded model from $modelInput")
                } else {
                    repeat(options.epochs) { epoch ->
                        val loss =
                            train
                                .shuffled(random)
                                .chunked(settings.batchSize)
                                .map(prompt::step)
                                .average()
                        println("Prompt epoch ${epoch + 1}: loss=$loss")
                    }
                }
                val known = if (options.filtered) TripleLinks(data.knownTriples.map { TripleKey(it[0], it[1], it[2]) }) else null
                val results =
                    splits.map { (split, queries) ->
                        rankScoredTriples(split, queries.keys(), known, entities.size, settings.batchSize) { head, rows ->
                            prompt.scores(if (head) rows.map(::inverse) else rows)
                        }.also(onResult)
                    }
                if (output != null) {
                    writeEmbeddingCheckpoint(output, "kgap", data) { stream ->
                        stream.write(checkNotNull(fingerprint))
                        prompt.saveParameters(stream)
                    }
                } else {
                    settings.output?.let(prompt::save)
                }
                results
            }
        }
    }
}

private fun kgapAssetsFingerprint(
    settings: KGaPRunOptions,
    entities: List<String>,
    relations: List<String>,
): ByteArray {
    val digest = MessageDigest.getInstance("SHA-256")
    val decoder = settings.bundle.resolve("decoder")
    DataOutputStream(DigestOutputStream(OutputStream.nullOutputStream(), digest)).use { output ->
        output.writeLong(settings.prefixLength)
        for (table in listOf(entities, relations)) {
            output.writeInt(table.size)
            for (value in table) {
                val bytes = value.toByteArray(Charsets.UTF_8)
                output.writeInt(bytes.size)
                output.write(bytes)
            }
        }
        val shards = kgapWeightShards(decoder).toSet()
        val files =
            Files.list(decoder).use { paths ->
                paths
                    .filter { path ->
                        val name = path.fileName.toString()
                        name in setOf("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json") ||
                            (name.endsWith(".safetensors") || path.normalize() in shards)
                    }.sorted()
                    .toList()
            }
        output.writeInt(files.size)
        for (path in files) {
            output.writeUTF(path.fileName.toString())
            output.writeLong(Files.size(path))
            Files.newInputStream(path).use { it.copyTo(output) }
        }
    }
    return digest.digest()
}
