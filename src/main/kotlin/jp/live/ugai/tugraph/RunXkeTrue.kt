package jp.live.ugai.tugraph

import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.demo.TriplesInfo
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.demo.tripleTeacherModels
import jp.live.ugai.tugraph.xke.XkeTriple
import jp.live.ugai.tugraph.xke.XkeTrueOptions
import jp.live.ugai.tugraph.xke.runXkeTrue

/** Evaluate an XKE-TRUE explainer with a TUGraph embedding teacher. */
object RunXkeTrue {
    @JvmStatic
    fun main(args: Array<String>) {
        if (args.isEmpty() || args.contentEquals(arrayOf("--help"))) {
            println(
                "Usage: RunXkeTrue [--model complex] --train <path> --valid <path> --test <path> [--epochs <n>] [--device cpu|gpu:0] [--seed <int>] [--path-workers 8] [--explain h,r,t]",
            )
            println("Teacher models: ${tripleTeacherModels.joinToString()}")
            return
        }
        require(args.size % 2 == 0) { "Each option requires a value." }
        val pairs = args.toList().chunked(2)
        val allowed =
            setOf("--model", "--train", "--valid", "--test", "--format", "--epochs", "--device", "--seed", "--path-workers", "--explain")
        require(pairs.all { it[0] in allowed }) { "Unknown XKE option. See --help." }
        require(pairs.map { it[0] }.toSet().size == pairs.size) { "Duplicate XKE option." }
        require(setOf("--train", "--valid", "--test").all { flag -> pairs.any { it[0] == flag } }) {
            "XKE requires train, validation and test files."
        }
        val explain =
            pairs.firstOrNull { it[0] == "--explain" }?.get(1)?.split(",")?.map(String::toLong)?.let { ids ->
                require(ids.size == 3 && ids.all { it >= 0 }) { "--explain requires head,relation,tail IDs." }
                XkeTriple(ids[0], ids[1], ids[2])
            }
        val pathWorkers = pairs.firstOrNull { it[0] == "--path-workers" }?.get(1)?.toInt() ?: XkeTrueOptions().pathWorkers
        require(pathWorkers > 0) { "--path-workers must be positive." }
        val modelArgs = pairs.filterNot { it[0] in setOf("--explain", "--path-workers") }.flatten()
        val defaults = if (pairs.none { it[0] == "--model" }) listOf("--model", "complex") else emptyList()
        val parsed = parseEmbeddingOptions((defaults + modelArgs).toTypedArray())
        require(parsed.model.lowercase() in tripleTeacherModels) {
            "Unsupported XKE teacher ${parsed.model}. Supported models: ${tripleTeacherModels.joinToString()}."
        }
        val seed = parsed.seed ?: 42
        runEmbedding(parsed.copy(seed = seed), evaluateTeacher = { manager, data, predictor, higherIsBetter ->
            if (explain != null) {
                require(explain.head < data.numEntities && explain.tail < data.numEntities && explain.relation < data.numRelations) {
                    "Explanation query is outside the entity or relation vocabulary."
                }
            }
            val bounds = TripleIdBounds(data.numEntities, data.numRelations)
            val result =
                runXkeTrue(
                    data.train.xkeTriples(),
                    checkNotNull(data.valid).xkeTriples(),
                    checkNotNull(data.test).xkeTriples(),
                    Math.toIntExact(data.numEntities),
                    XkeTrueOptions(seed = seed, pathWorkers = pathWorkers),
                    higherIsBetter,
                ) { rows ->
                    manager.newSubManager().use { scope ->
                        val ids = LongArray(rows.size * TRIPLE.toInt())
                        for ((index, triple) in rows.withIndex()) {
                            ids[index * 3] = triple.head
                            ids[index * 3 + 1] = triple.relation
                            ids[index * 3 + 2] = triple.tail
                        }
                        val triples = scope.create(ids, Shape(rows.size.toLong(), TRIPLE))
                        predictor.predictValidated(triples, bounds).use { it.singletonOrThrow().toFloatArray() }
                    }
                }
            println("XKE-TRUE teacher ${parsed.model.lowercase()}")
            println("XKE-TRUE test ${result.test}")
            println("XKE-TRUE timing workers=$pathWorkers ${result.timing}")
            explain?.let { println("XKE-TRUE explanation $it ${result.model.explain(it)}") }
        })
    }

    private fun TriplesInfo.xkeTriples(): List<XkeTriple> = inputList.map { XkeTriple(it[0], it[1], it[2]) }
}
