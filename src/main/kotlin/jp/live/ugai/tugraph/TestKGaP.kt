package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.tugraph.kgap.KGaPGraph
import jp.live.ugai.tugraph.kgap.KGaPPrompt
import jp.live.ugai.tugraph.train.TripleKey
import java.nio.file.Path
import kotlin.random.Random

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

private fun readKGaPSplit(
    manager: NDManager,
    path: String,
    entities: Int,
    relations: Int,
): List<TripleKey> =
    TsvToNdarray(manager).read(path).use { input ->
        val ids = input.toLongArray()
        require(ids.isNotEmpty()) { "$path is empty." }
        List(ids.size / 3) { i ->
            val (head, relation, tail) = ids.copyOfRange(3 * i, 3 * i + 3)
            require(head in 0L until entities && tail in 0L until entities && relation in 0L until relations) {
                "Invalid triple in $path."
            }
            TripleKey(head, relation, tail)
        }
    }

private fun encodeKGaPText(
    manager: NDManager,
    bundle: Path,
    descriptions: List<String>,
    batchSize: Int,
): NDArray =
    HuggingFaceTokenizer.newInstance(bundle.resolve("encoder-tokenizer/tokenizer.json")).use { tokenizer ->
        Model.newInstance("encoder", manager.device, "PyTorch").use { model ->
            model.load(bundle, "encoder")
            manager.newSubManager().use { scope ->
                val batches =
                    descriptions.chunked(batchSize).map { texts ->
                        val rows = texts.map { tokenizer.encode(it, true, false).ids.take(128) }
                        val width = rows.maxOf { it.size }.coerceAtLeast(1)
                        val ids = LongArray(rows.size * width)
                        val mask = LongArray(ids.size)
                        rows.forEachIndexed { i, tokens ->
                            tokens.forEachIndexed { j, id ->
                                ids[i * width + j] = id
                                mask[i * width + j] = 1
                            }
                        }
                        val shape = Shape(rows.size.toLong(), width.toLong())
                        model.block
                            .forward(
                                ParameterStore(scope, false),
                                NDList(scope.create(ids, shape), scope.create(mask, shape)),
                                false,
                            ).singletonOrThrow()
                            .also { it.attach(scope) }
                    }
                batches.reduce { left, right -> left.concat(right) }.duplicate().also { it.attach(manager) }
            }
        }
    }

private fun kgapRanks(
    model: KGaPPrompt,
    test: List<TripleKey>,
    known: Map<Pair<Long, Long>, Set<Long>>,
    entities: Int,
    batchSize: Int,
): Map<String, Double> {
    val ranks =
        test.map { target ->
            val reference = model.scores(listOf(target)).single()
            check(reference.isFinite())
            val excluded = known[target.head to target.rel].orEmpty() + target.tail
            val candidates = (0L until entities).asSequence().filterNot { it in excluded }
            1 +
                candidates.chunked(batchSize).sumOf { ids ->
                    val scores = model.scores(ids.map { target.copy(tail = it) })
                    check(scores.all { it.isFinite() })
                    scores.count { it > reference }
                }
        }
    return mapOf("MRR" to ranks.map { 1.0 / it }.average()) +
        listOf(1, 3, 10).associate { k -> "Hits@$k" to ranks.count { it <= k }.toDouble() / ranks.size }
}

/** Kotlin entry point for the two-stage Knowledge Graph as Prompt pipeline. */
object TestKGaP {
    @JvmStatic
    fun main(args: Array<String>) {
        require(args.size in 7..14) {
            "Usage: TestKGaP train valid test entities relations bundle output " +
                "[clusters] [graphEpochs] [promptEpochs] [batchSize] [width] [prefixLength] [conve|transe]"
        }
        val entities = descriptions(Path.of(args[3]))
        val originalRelations = descriptions(Path.of(args[4]))
        val relations = originalRelations + originalRelations.map { "reverse $it" }
        val bundle = Path.of(args[5])
        val clusters = args.getOrNull(7)?.toLong() ?: 2
        val graphEpochs = args.getOrNull(8)?.toInt() ?: 15
        val promptEpochs = args.getOrNull(9)?.toInt() ?: 15
        val batchSize = args.getOrNull(10)?.toInt() ?: 8
        val width = args.getOrNull(11)?.toLong() ?: 200
        val prefixLength = args.getOrNull(12)?.toLong() ?: 10
        val scorer = args.getOrNull(13) ?: "conve"
        require(scorer in setOf("conve", "transe"))
        require(listOf(clusters, graphEpochs.toLong(), promptEpochs.toLong(), batchSize.toLong(), width, prefixLength).all { it > 0 })
        val random = Random(42)
        NDManager.newBaseManager().use { manager ->
            val (rawTrain, rawValid, rawTest) =
                args.take(3).map { readKGaPSplit(manager, it, entities.size, originalRelations.size) }
            val validSet = rawValid.toSet()
            val testSet = rawTest.toSet()
            require(rawTrain.none { it in validSet || it in testSet } && rawValid.none { it in testSet })

            fun inverses(rows: List<TripleKey>) = rows + rows.map { TripleKey(it.tail, it.rel + originalRelations.size, it.head) }
            val train = inverses(rawTrain)
            val valid = inverses(rawValid)
            val test = inverses(rawTest)
            val text = encodeKGaPText(manager, bundle, entities + relations, batchSize)
            val graph = KGaPGraph(manager, text, entities.size, relations.size, train, width, clusters, 2, useConvE = scorer == "conve")
            repeat(graphEpochs) { epoch ->
                val loss =
                    train
                        .shuffled(random)
                        .chunked(batchSize)
                        .map(graph::step)
                        .average()
                println("DKGL epoch ${epoch + 1}: loss=$loss")
            }
            graph.embeddings().use { embeddings ->
                KGaPPrompt(manager, bundle, embeddings, entities, relations, prefixLength).use { prompt ->
                    repeat(promptEpochs) { epoch ->
                        val loss =
                            train
                                .shuffled(random)
                                .chunked(batchSize)
                                .map(prompt::step)
                                .average()
                        println("Prompt epoch ${epoch + 1}: loss=$loss")
                    }
                    val known =
                        (train + valid + test).groupBy { it.head to it.rel }.mapValues { (_, rows) ->
                            rows.map { it.tail }.toSet()
                        }
                    println("Test ${kgapRanks(prompt, test, known, entities.size, batchSize)}")
                    prompt.save(Path.of(args[6]))
                }
            }
        }
    }
}
