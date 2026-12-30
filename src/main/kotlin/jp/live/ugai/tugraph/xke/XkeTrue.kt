package jp.live.ugai.tugraph.xke

import jp.live.ugai.tugraph.demo.TripleLinks
import jp.live.ugai.tugraph.train.TripleKey
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sign
import kotlin.random.Random

data class XkeTriple(
    val head: Long,
    val relation: Long,
    val tail: Long,
) {
    internal fun key(): TripleKey = TripleKey(head, relation, tail)
}

data class XkeTrueOptions(
    val maxPathLength: Int = 4,
    val maxPartialPaths: Int = 1024,
    val maxFeatures: Int = 128,
    val negativesPerPositive: Int = 2,
    val minimumSupport: Int = 2,
    val epochs: Int = 30,
    val learningRate: Double = 0.5,
    val l1: Double = 0.0001,
    val l2: Double = 0.001,
    val seed: Int = 42,
    val pathWorkers: Int = 8,
) {
    init {
        require(maxPathLength in 1..4 && maxPartialPaths > 0 && maxFeatures > 0)
        require(negativesPerPositive > 0 && minimumSupport > 0 && epochs > 0 && pathWorkers > 0)
        require(learningRate.isFinite() && learningRate > 0 && l1.isFinite() && l1 >= 0 && l2.isFinite() && l2 >= 0)
    }
}

data class XkeRule(
    val path: List<XkeStep>,
    val weight: Double,
)

data class XkeExplanation(
    val positive: Boolean,
    val probability: Double,
    val intercept: Double,
    val rules: List<XkeRule>,
)

data class XkeMetrics(
    val examples: Int,
    val fidelity: Double,
    val accuracy: Double,
    val fidelityF1: Double,
    val accuracyF1: Double,
    val pathCoverage: Double,
    val explanationCoverage: Double,
    val fidelityWithPaths: Double?,
    val accuracyWithPaths: Double?,
    val teacherAccuracy: Double,
    val meanRulesWithExplanation: Double?,
    val meanRuleLength: Double?,
    val positiveExamples: Int,
    val negativeExamples: Int,
)

data class XkeTrueTiming(
    val trainingPathSeconds: Double,
    val testPathSeconds: Double,
    val trainingSeconds: Double,
    val testSeconds: Double,
)

data class XkeTrueResult(
    val model: XkeTrueModel,
    val test: XkeMetrics,
    val timing: XkeTrueTiming,
)

internal data class RelationExplanation(
    val intercept: Double,
    val weights: Map<List<XkeStep>, Double>,
)

class XkeTrueModel internal constructor(
    private val paths: XkePaths,
    private val models: Map<Long, RelationExplanation>,
    private val prior: RelationExplanation,
) {
    fun explain(triple: XkeTriple): XkeExplanation = explain(triple.relation, paths.features(triple))

    internal fun explain(
        relation: Long,
        features: Set<List<XkeStep>>,
    ): XkeExplanation {
        val model = models[relation] ?: prior
        val rules = features.mapNotNull { path -> model.weights[path]?.let { XkeRule(path, it) } }.sortedByDescending { abs(it.weight) }
        val probability = logistic(model.intercept + rules.sumOf { it.weight })
        return XkeExplanation(probability >= 0.5, probability, model.intercept, rules)
    }
}

private data class Example(
    val triple: XkeTriple,
    val truth: Boolean,
    val score: Double,
)

/**
 * Fit XKE-TRUE with a frozen teacher. Scores are supplied in input order and higher scores
 * indicate stronger predictions unless [higherIsBetter] is false.
 */
fun runXkeTrue(
    train: List<XkeTriple>,
    validation: List<XkeTriple>,
    test: List<XkeTriple>,
    numEntities: Int,
    options: XkeTrueOptions = XkeTrueOptions(),
    higherIsBetter: Boolean = true,
    score: (List<XkeTriple>) -> FloatArray,
): XkeTrueResult = runXke(train, validation, test, numEntities, options, higherIsBetter, score)

internal fun runXke(
    train: List<XkeTriple>,
    validation: List<XkeTriple>,
    test: List<XkeTriple>,
    numEntities: Int,
    options: XkeTrueOptions,
    higherIsBetter: Boolean,
    score: (List<XkeTriple>) -> FloatArray,
    predictedGraph: ((List<XkeTriple>, (List<XkeTriple>) -> BooleanArray) -> List<XkeTriple>)? = null,
): XkeTrueResult {
    require(numEntities > 0 && train.isNotEmpty() && validation.isNotEmpty() && test.isNotEmpty())
    val splits = listOf(train.distinct(), validation.distinct(), test.distinct())
    val seen = HashSet<XkeTriple>()
    for (split in splits) {
        require(split.all { it.head in 0 until numEntities && it.tail in 0 until numEntities && it.relation >= 0 })
        require(split.none { it in seen }) { "XKE train, validation, and test splits must be disjoint." }
        seen.addAll(split)
    }
    val links = TripleLinks(seen.map(XkeTriple::key))
    val random = Random(options.seed)
    val sampled = HashSet<XkeTriple>()
    val (training, valid, testing) =
        splits.map { positive ->
            examples(positive, links, numEntities, options.negativesPerPositive, higherIsBetter, score, random, sampled)
        }
    val fallback = threshold(valid)
    val thresholds =
        valid.groupBy { it.triple.relation }.mapValues { (_, rows) ->
            if (rows.any { it.truth } && rows.any { !it.truth }) threshold(rows) else fallback
        }

    fun accepts(
        triple: XkeTriple,
        value: Double,
    ): Boolean = value >= (thresholds[triple.relation] ?: fallback)

    fun teacher(example: Example): Boolean = accepts(example.triple, example.score)

    val evidence =
        predictedGraph?.invoke(splits[0] + splits[1]) { rows ->
            val values = orientedScores(rows, higherIsBetter, score)
            BooleanArray(rows.size) { accepts(rows[it], values[it]) }
        } ?: splits[0]
    val paths = XkePaths(evidence, options.maxPathLength, options.maxPartialPaths, options.maxFeatures)
    return fitAndEvaluateXke(training, testing, paths, options, ::teacher)
}

private fun fitAndEvaluateXke(
    training: List<Example>,
    testing: List<Example>,
    paths: XkePaths,
    options: XkeTrueOptions,
    teacher: (Example) -> Boolean,
): XkeTrueResult =
    runBlocking {
        val prior = RelationExplanation(logOdds(training.count(teacher), training.size), emptyMap())
        val extraction = XkePathExtraction(paths, options.pathWorkers)
        val trainingStarted = System.nanoTime()
        val relations =
            training.groupBy { it.triple.relation }.mapValues { (_, examples) ->
                fit(extraction.extract(examples), BooleanArray(examples.size) { teacher(examples[it]) }, options)
            }
        val trainingSeconds = secondsSince(trainingStarted)
        val trainingPathSeconds = extraction.seconds
        val model = XkeTrueModel(paths, relations, prior)
        val testStarted = System.nanoTime()
        val metrics = evaluate(testing, model, teacher, extraction)
        val timing =
            XkeTrueTiming(trainingPathSeconds, extraction.seconds - trainingPathSeconds, trainingSeconds, secondsSince(testStarted))
        XkeTrueResult(model, metrics, timing)
    }

private fun secondsSince(start: Long): Double = (System.nanoTime() - start) / 1e9

private class XkePathExtraction(
    private val paths: XkePaths,
    private val workers: Int,
) {
    private val dispatcher = Dispatchers.Default.limitedParallelism(workers)
    var seconds = 0.0
        private set

    suspend fun extract(examples: List<Example>): List<Set<List<XkeStep>>> {
        val start = System.nanoTime()
        val features =
            if (workers == 1 || examples.size <= 32) {
                examples.map { paths.features(it.triple) }
            } else {
                val result = arrayOfNulls<Set<List<XkeStep>>>(examples.size)
                val next = AtomicInteger(0)
                coroutineScope {
                    repeat(minOf(workers, (examples.size - 1) / 32 + 1)) {
                        launch(dispatcher) {
                            while (true) {
                                ensureActive()
                                val from = next.getAndAdd(32)
                                if (from >= examples.size) break
                                for (index in from until minOf(from + 32, examples.size)) {
                                    result[index] = paths.features(examples[index].triple)
                                }
                            }
                        }
                    }
                }
                result.requireNoNulls().asList()
            }
        seconds += secondsSince(start)
        return features
    }
}

private fun examples(
    positives: List<XkeTriple>,
    links: TripleLinks,
    entities: Int,
    negativesPerPositive: Int,
    higherIsBetter: Boolean,
    score: (List<XkeTriple>) -> FloatArray,
    random: Random,
    sampled: MutableSet<XkeTriple>,
): List<Example> =
    positives.chunked(512).flatMap { batch ->
        val queries = ArrayList<XkeTriple>()
        val truth = ArrayList<Boolean>()
        for (row in batch) {
            queries.add(row)
            truth.add(true)
            val key = row.key()
            if (links.known(key, true).size < entities || links.known(key, false).size < entities) {
                generateSequence { links.negative(key, entities, random) }
                    .take(8 * negativesPerPositive.toLong().coerceAtMost(Int.MAX_VALUE / 8L).toInt())
                    .map { XkeTriple(it.head, it.rel, it.tail) }
                    .filter(sampled::add)
                    .take(negativesPerPositive)
                    .forEach {
                        queries.add(it)
                        truth.add(false)
                    }
            }
        }
        val scores = orientedScores(queries, higherIsBetter, score)
        queries.mapIndexed { index, row -> Example(row, truth[index], scores[index]) }
    }

private fun orientedScores(
    queries: List<XkeTriple>,
    higherIsBetter: Boolean,
    score: (List<XkeTriple>) -> FloatArray,
): DoubleArray {
    val values = score(queries)
    require(values.size == queries.size && values.all { it.isFinite() }) { "XKE requires one finite teacher score per query." }
    return DoubleArray(values.size) { if (higherIsBetter) values[it].toDouble() else -values[it].toDouble() }
}

private fun threshold(examples: List<Example>): Double {
    val sorted = examples.sortedByDescending { it.score }
    var correct = sorted.count { !it.truth }
    var best = correct
    var boundary = Double.POSITIVE_INFINITY
    for ((i, row) in sorted.withIndex()) {
        correct += if (row.truth) 1 else -1
        if (correct > best && (i == sorted.lastIndex || sorted[i + 1].score != row.score)) {
            best = correct
            boundary = row.score
        }
    }
    return boundary
}

private fun fit(
    features: List<Set<List<XkeStep>>>,
    labels: BooleanArray,
    options: XkeTrueOptions,
): RelationExplanation {
    val counts = HashMap<List<XkeStep>, Int>()
    for (row in features) for (path in row) counts.merge(path, 1, Int::plus)
    val ids =
        counts
            .filterValues { it >= options.minimumSupport }
            .keys
            .withIndex()
            .associate { it.value to it.index }
    val sparse = features.map { row -> row.mapNotNull { ids[it] }.toIntArray() }
    val positive = labels.count { it }
    val negative = labels.size - positive
    var intercept = logOdds(positive, labels.size)
    if (positive == 0 || negative == 0 || ids.isEmpty()) return RelationExplanation(intercept, emptyMap())

    val weights = DoubleArray(ids.size)
    val positiveScale = 0.5 / positive
    val negativeScale = 0.5 / negative
    repeat(options.epochs) {
        var biasGradient = 0.0
        val gradient = DoubleArray(weights.size)
        for (i in sparse.indices) {
            val logit = intercept + sparse[i].sumOf { weights[it] }
            val error = if (labels[i]) (logistic(logit) - 1.0) * positiveScale else logistic(logit) * negativeScale
            biasGradient += error
            for (feature in sparse[i]) gradient[feature] += error
        }
        intercept -= options.learningRate * biasGradient
        for (i in weights.indices) {
            val updated = weights[i] - options.learningRate * (gradient[i] + options.l2 * weights[i])
            weights[i] = updated.sign * max(0.0, abs(updated) - options.learningRate * options.l1)
        }
    }
    return RelationExplanation(intercept, ids.mapValues { weights[it.value] }.filterValues { it != 0.0 })
}

private fun logOdds(
    positive: Int,
    count: Int,
): Double = kotlin.math.ln((positive + 0.5) / (count - positive + 0.5))

private fun logistic(value: Double): Double = 1.0 / (1.0 + exp(-value))

private suspend fun evaluate(
    examples: List<Example>,
    model: XkeTrueModel,
    teacher: (Example) -> Boolean,
    extraction: XkePathExtraction,
): XkeMetrics {
    var matching = 0
    var correct = 0
    var covered = 0
    var matchingCovered = 0
    var correctCovered = 0
    var teacherCorrect = 0
    var explanations = 0
    var rules = 0L
    var steps = 0L
    var predictedPositives = 0
    var teacherPositives = 0
    var groundTruthPositives = 0
    var matchedPositives = 0
    var correctPositives = 0
    for (batch in examples.chunked(1024)) {
        val extracted = extraction.extract(batch)
        for ((index, example) in batch.withIndex()) {
            val features = extracted[index]
            val answer = teacher(example)
            val explanation = model.explain(example.triple.relation, features)
            if (explanation.positive == answer) matching++
            if (explanation.positive == example.truth) correct++
            if (answer == example.truth) teacherCorrect++
            if (features.isNotEmpty()) {
                covered++
                if (explanation.positive == answer) matchingCovered++
                if (explanation.positive == example.truth) correctCovered++
            }
            if (explanation.rules.isNotEmpty()) {
                explanations++
                rules += explanation.rules.size
                steps += explanation.rules.sumOf { it.path.size }
            }
            if (answer) teacherPositives++
            if (example.truth) groundTruthPositives++
            if (explanation.positive) {
                predictedPositives++
                if (answer) matchedPositives++
                if (example.truth) correctPositives++
            }
        }
    }
    val count = examples.size

    fun ratio(x: Int): Double = x.toDouble() / count

    fun f1(
        matches: Int,
        positives: Int,
    ): Double = if (predictedPositives + positives == 0) 0.0 else 2.0 * matches / (predictedPositives + positives)
    return XkeMetrics(
        count,
        ratio(matching),
        ratio(correct),
        f1(matchedPositives, teacherPositives),
        f1(correctPositives, groundTruthPositives),
        ratio(covered),
        ratio(explanations),
        if (covered == 0) null else matchingCovered.toDouble() / covered,
        if (covered == 0) null else correctCovered.toDouble() / covered,
        ratio(teacherCorrect),
        if (explanations == 0) null else rules.toDouble() / explanations,
        if (rules == 0L) null else steps.toDouble() / rules,
        groundTruthPositives,
        count - groundTruthPositives,
    )
}
