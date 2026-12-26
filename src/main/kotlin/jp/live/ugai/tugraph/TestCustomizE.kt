package jp.live.ugai.tugraph

import ai.djl.ndarray.NDManager
import jp.live.ugai.tugraph.customize.CustomizE
import jp.live.ugai.tugraph.train.TripleKey
import kotlin.random.Random

private data class CustomizELinks(
    val rows: List<TripleKey>,
) {
    private val heads = rows.groupBy { it.rel to it.tail }.mapValues { (_, triples) -> triples.map { it.head }.toSet() }
    private val tails = rows.groupBy { it.head to it.rel }.mapValues { (_, triples) -> triples.map { it.tail }.toSet() }

    fun known(
        triple: TripleKey,
        head: Boolean,
    ): Set<Long> = if (head) heads[triple.rel to triple.tail].orEmpty() else tails[triple.head to triple.rel].orEmpty()

    fun negative(
        triple: TripleKey,
        count: Int,
        random: Random,
    ): TripleKey {
        val directions = listOf(true, false).filter { known(triple, it).size < count }
        require(directions.isNotEmpty()) { "No valid negative for $triple." }
        val head = directions.random(random)
        val blocked = known(triple, head)
        val candidate =
            generateSequence { random.nextLong(count.toLong()) }
                .take(32)
                .firstOrNull { it !in blocked }
                ?: (0L until count).filterNot { it in blocked }.random(random)
        return if (head) triple.copy(head = candidate) else triple.copy(tail = candidate)
    }
}

private fun TripleKey.ids() = longArrayOf(head, rel, tail)

private fun customizESplit(
    manager: NDManager,
    path: String,
): List<TripleKey> =
    TsvToNdarray(manager).read(path).use {
        val ids = it.toLongArray()
        require(ids.isNotEmpty() && ids.all { id -> id in 0 until Int.MAX_VALUE.toLong() })
        List(ids.size / 3) { row ->
            TripleKey(ids[3 * row], ids[3 * row + 1], ids[3 * row + 2])
        }
    }

private fun customizEBatch(
    rows: List<TripleKey>,
    links: CustomizELinks,
    count: Int,
    random: Random,
): CustomizE.TrainingBatch {
    val candidates = rows + rows.map { links.negative(it, count, random) }
    return CustomizE.TrainingBatch(
        LongArray(candidates.size * 3) {
            val triple = candidates[it / 3]
            when (it % 3) {
                0 -> triple.head
                1 -> triple.rel
                else -> triple.tail
            }
        },
        FloatArray(candidates.size) { if (it < rows.size) 1f else -1f },
    )
}

private fun customizERanking(
    manager: NDManager,
    model: CustomizE,
    test: List<TripleKey>,
    known: CustomizELinks,
    entities: Int,
): Map<String, Double> {
    val ranks =
        test.flatMap { row ->
            val reference = manager.newSubManager().use { model.scoreTriples(it, listOf(row.ids())).single() }
            listOf(true, false).map { head ->
                val blocked = known.known(row, head) + if (head) row.head else row.tail
                val candidates = (0L until entities).asSequence().filterNot { it in blocked }
                1 +
                    candidates.chunked(1024).sumOf { chunk ->
                        val rows = chunk.map { (if (head) row.copy(head = it) else row.copy(tail = it)).ids() }
                        manager.newSubManager().use { scope ->
                            val scores = model.scoreTriples(scope, rows)
                            check(reference.isFinite() && scores.all { it.isFinite() }) { "Non-finite ComplEx scores." }
                            scores.count { it > reference }
                        }
                    }
            }
        }
    return mapOf("MRR" to ranks.map { 1.0 / it }.average()) +
        listOf(1, 3, 10).associate { k -> "Hits@$k" to ranks.count { it <= k }.toDouble() / ranks.size }
}

/** Trains CustomizE on ID-mapped TSV splits using the existing DJL runtime. */
object TestCustomizE {
    @JvmStatic
    fun main(args: Array<String>) {
        require(args.size in 3..6) { "Usage: TestCustomizE train.tsv valid.tsv test.tsv [epochs] [dimensions] [batchSize]" }
        val epochs = args.getOrNull(3)?.toInt() ?: 20
        val dimensions = args.getOrNull(4)?.split(",")?.map(String::toInt) ?: listOf(64, 128, 256, 512, 768)
        val batchSize = args.getOrNull(5)?.toInt() ?: 512
        require(epochs > 0 && batchSize > 0)
        val random = Random(42)
        NDManager.newBaseManager().use { manager ->
            manager.engine.setRandomSeed(42)
            val (train, valid, test) = args.take(3).map { customizESplit(manager, it).distinct() }
            val validSet = valid.toSet()
            val testSet = test.toSet()
            require(train.size >= 2 && train.none { it in validSet || it in testSet } && valid.none { it in testSet })
            val all = train + valid + test
            val entities = all.maxOf { maxOf(it.head, it.tail) }.toInt() + 1
            val relations = all.maxOf { it.rel }.toInt() + 1
            val frequencies = IntArray(entities)
            for (row in train) {
                frequencies[row.head.toInt()]++
                frequencies[row.tail.toInt()]++
            }
            val model = CustomizE(manager, frequencies, relations, dimensions)
            val trainer = model.BilevelTrainer()
            val trainingLinks = CustomizELinks(train)
            repeat(epochs) { epoch ->
                val shuffled = train.shuffled(random)
                val outerSize = maxOf(1, train.size / 5)
                val outer = shuffled.take(outerSize).chunked(batchSize)
                val losses =
                    shuffled.drop(outerSize).chunked(batchSize).mapIndexed { i, inner ->
                        trainer.step(
                            customizEBatch(inner, trainingLinks, entities, random),
                            customizEBatch(outer[i % outer.size], trainingLinks, entities, random),
                        )
                    }
                println("Epoch ${epoch + 1} inner=${losses.map { it.first }.average()} outer=${losses.map { it.second }.average()}")
            }
            val known = CustomizELinks(all)
            println("Valid ${customizERanking(manager, model, valid, known, entities)}")
            println("Test ${customizERanking(manager, model, test, known, entities)}")
            println("Selected dimensions ${model.selectedDimensions().toList().groupingBy { it }.eachCount()}")
        }
    }
}
