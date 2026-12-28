package jp.live.ugai.tugraph

import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.demo.TriplesInfo
import jp.live.ugai.tugraph.demo.runEmbedding
import jp.live.ugai.tugraph.demo.tripleTeacherModels
import jp.live.ugai.tugraph.xke.XkePredOptions
import jp.live.ugai.tugraph.xke.XkeTriple
import jp.live.ugai.tugraph.xke.XkeTrueOptions
import jp.live.ugai.tugraph.xke.runXkePred
import jp.live.ugai.tugraph.xke.runXkeTrue
import jp.live.ugai.tugraph.xke.xkeNeighbors
import java.nio.file.Path

/** Evaluate an XKE-TRUE explainer with a TUGraph embedding teacher. */
object RunXkeTrue {
    @JvmStatic
    fun main(args: Array<String>) = run(args, predicted = false)

    internal fun run(
        args: Array<String>,
        predicted: Boolean,
    ) {
        val name = if (predicted) "XKE-PRED" else "XKE-TRUE"
        val teachers = if (predicted) tripleTeacherModels - "hypercomplex" else tripleTeacherModels
        if (args.isEmpty() || args.contentEquals(arrayOf("--help"))) {
            val entryPoint = if (predicted) "RunXkePred" else "RunXkeTrue"
            println(
                "Usage: $entryPoint [--model complex] --train <path> --valid <path> --test <path> [--epochs <n>] [--device cpu|gpu:0] [--seed <int>] [--path-workers 8] [--explain h,r,t]",
            )
            println("Teacher checkpoints: [--teacher-input <path>] [--teacher-output <path>]")
            if (predicted) println("--neighbors <n> sets the number of nearest entities, including the original entity.")
            println("Teacher models: ${teachers.joinToString()}")
            return
        }
        require(args.size % 2 == 0) { "Each option requires a value." }
        val pairs = args.toList().chunked(2)
        val allowed =
            setOf(
                "--model",
                "--train",
                "--valid",
                "--test",
                "--format",
                "--epochs",
                "--device",
                "--seed",
                "--path-workers",
                "--explain",
                "--teacher-input",
                "--teacher-output",
            )
        require(pairs.all { it[0] in allowed || (predicted && it[0] == "--neighbors") }) { "Unknown XKE option. See --help." }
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
        val neighbors = pairs.firstOrNull { it[0] == "--neighbors" }?.get(1)?.toInt() ?: 5
        require(neighbors > 0) { "--neighbors must be positive." }
        val teacherInput = pairs.firstOrNull { it[0] == "--teacher-input" }?.get(1)?.let(Path::of)
        val teacherOutput = pairs.firstOrNull { it[0] == "--teacher-output" }?.get(1)?.let(Path::of)
        val xkeOnly = setOf("--explain", "--path-workers", "--neighbors", "--teacher-input", "--teacher-output")
        val modelArgs = pairs.filterNot { it[0] in xkeOnly }.flatten()
        val defaults = if (pairs.none { it[0] == "--model" }) listOf("--model", "complex") else emptyList()
        val parsed = parseEmbeddingOptions((defaults + modelArgs).toTypedArray())
        require(parsed.model.lowercase() in teachers) {
            "Unsupported XKE teacher ${parsed.model}. Supported models: ${teachers.joinToString()}."
        }
        val seed = parsed.seed ?: 42
        runEmbedding(parsed.copy(seed = seed), teacherInput = teacherInput, teacherOutput = teacherOutput, evaluateTeacher = {
            manager,
            data,
            predictor,
            higherIsBetter,
            block,
            ->
            if (explain != null) {
                require(explain.head < data.numEntities && explain.tail < data.numEntities && explain.relation < data.numRelations) {
                    "Explanation query is outside the entity or relation vocabulary."
                }
            }
            val bounds = TripleIdBounds(data.numEntities, data.numRelations)
            val train = data.train.xkeTriples()
            val valid = checkNotNull(data.valid).xkeTriples()
            val test = checkNotNull(data.test).xkeTriples()
            val entityCount = Math.toIntExact(data.numEntities)
            val settings = XkeTrueOptions(seed = seed, pathWorkers = pathWorkers)
            val score: (List<XkeTriple>) -> FloatArray = { rows ->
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
            val result =
                if (predicted) {
                    val table = block.parameters.get("entities").array
                    val nearest = xkeNeighbors(manager, table, neighbors)
                    runXkePred(
                        train,
                        valid,
                        test,
                        entityCount,
                        { nearest[Math.toIntExact(it)] },
                        XkePredOptions(neighbors = neighbors, explanation = settings),
                        higherIsBetter,
                        score,
                    ).also {
                        println("$name graph candidates=${it.candidates} predictedEdges=${it.predictedEdges}")
                    }.explanation
                } else {
                    runXkeTrue(train, valid, test, entityCount, settings, higherIsBetter, score)
                }
            println("$name teacher ${parsed.model.lowercase()}")
            println("$name test ${result.test}")
            println("$name timing workers=$pathWorkers ${result.timing}")
            explain?.let { println("$name explanation $it ${result.model.explain(it)}") }
        })
    }

    private fun TriplesInfo.xkeTriples(): List<XkeTriple> = inputList.map { XkeTriple(it[0], it[1], it[2]) }
}
