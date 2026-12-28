package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.tugraph.demo.EmbeddingDataset
import jp.live.ugai.tugraph.demo.TriplesInfo
import jp.live.ugai.tugraph.demo.loadSplit
import jp.live.ugai.tugraph.demo.trainComplEx
import jp.live.ugai.tugraph.xke.XkeTriple
import jp.live.ugai.tugraph.xke.XkeTrueOptions
import jp.live.ugai.tugraph.xke.runXkeTrue

/** Evaluate an XKE-TRUE explainer with TUGraph's ComplEx teacher. */
object RunXkeTrue {
    @JvmStatic
    fun main(args: Array<String>) {
        if (args.isEmpty() || args.contentEquals(arrayOf("--help"))) {
            println(
                "Usage: RunXkeTrue --train <path> --valid <path> --test <path> [--epochs <n>] [--device cpu|gpu:0] [--seed <int>] [--explain h,r,t]",
            )
            return
        }
        require(args.size % 2 == 0) { "Each option requires a value." }
        val pairs = args.toList().chunked(2)
        val allowed = setOf("--train", "--valid", "--test", "--format", "--epochs", "--device", "--seed", "--explain")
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
        val options =
            parseEmbeddingOptions(
                (listOf("--model", "complex") + pairs.filterNot { it[0] == "--explain" }.flatten()).toTypedArray(),
            )
        require(options.epochs > 0) { "Epochs must be positive." }
        val seed = options.seed ?: 42
        val base = options.device?.let { NDManager.newBaseManager(it) } ?: NDManager.newBaseManager()
        base.use { manager ->
            manager.engine.setRandomSeed(seed)
            val train = loadSplit(manager, options.train, options.format)
            val valid = loadSplit(manager, checkNotNull(options.valid), options.format)
            val test = loadSplit(manager, checkNotNull(options.test), options.format)
            val data = EmbeddingDataset(train, valid, test)
            if (explain != null) {
                require(explain.head < data.numEntities && explain.tail < data.numEntities && explain.relation < data.numRelations) {
                    "Explanation query is outside the entity or relation vocabulary."
                }
            }

            val teacher = ComplEx(data.numEntities, data.numRelations, DIMENSION)
            Model.newInstance("complex-xke", manager.device).use { model ->
                model.block = teacher
                trainComplEx(model, teacher, train, manager, options.epochs)
                val result =
                    runXkeTrue(
                        train.xkeTriples(),
                        valid.xkeTriples(),
                        test.xkeTriples(),
                        Math.toIntExact(data.numEntities),
                        XkeTrueOptions(seed = seed),
                    ) { rows ->
                        manager.newSubManager().use { scope ->
                            val ids = LongArray(rows.size * TRIPLE.toInt())
                            for ((index, triple) in rows.withIndex()) {
                                ids[index * 3] = triple.head
                                ids[index * 3 + 1] = triple.relation
                                ids[index * 3 + 2] = triple.tail
                            }
                            val triples = scope.create(ids, Shape(rows.size.toLong(), TRIPLE))
                            teacher.model(triples, teacher.getEntities(), teacher.getEdges()).toFloatArray()
                        }
                    }
                println("XKE-TRUE test ${result.test}")
                explain?.let { println("XKE-TRUE explanation $it ${result.model.explain(it)}") }
            }
        }
    }

    private fun TriplesInfo.xkeTriples(): List<XkeTriple> = inputList.map { XkeTriple(it[0], it[1], it[2]) }
}
