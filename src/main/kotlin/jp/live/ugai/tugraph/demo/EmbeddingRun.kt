package jp.live.ugai.tugraph.demo

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Block
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.BATCH_SIZE
import jp.live.ugai.tugraph.BoxE
import jp.live.ugai.tugraph.ComplEx
import jp.live.ugai.tugraph.ConvE
import jp.live.ugai.tugraph.CsvToNdarray
import jp.live.ugai.tugraph.DIMENSION
import jp.live.ugai.tugraph.DistMult
import jp.live.ugai.tugraph.LineaRE
import jp.live.ugai.tugraph.NEPOCH
import jp.live.ugai.tugraph.PairRE
import jp.live.ugai.tugraph.RotatE
import jp.live.ugai.tugraph.RotatEMatryoshkaOptions
import jp.live.ugai.tugraph.TRIPLE
import jp.live.ugai.tugraph.TransD
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.TransH
import jp.live.ugai.tugraph.TransR
import jp.live.ugai.tugraph.TripleRE
import jp.live.ugai.tugraph.TsvToNdarray
import jp.live.ugai.tugraph.eval.NonFiniteRankingScore
import jp.live.ugai.tugraph.eval.ResultEvalComplEx
import jp.live.ugai.tugraph.eval.ResultEvalRotatE
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.ComplExTrainer
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import jp.live.ugai.tugraph.train.TripleKey
import java.nio.file.Path
import kotlin.random.Random

/** File format for triples in head, relation, tail order. */
enum class TripleFormat { CSV, TSV }

/** Options shared by the knowledge graph embedding demos. */
data class EmbeddingRunOptions(
    val model: String,
    val train: String = "data/sample.csv",
    val valid: String? = null,
    val test: String? = null,
    val format: TripleFormat? = null,
    val epochs: Int = NEPOCH,
    val device: Device? = null,
    val filtered: Boolean = true,
    val seed: Int? = null,
    val kgap: KGaPRunOptions? = null,
    val customize: CustomizERunOptions? = null,
    val parallelEvaluation: Boolean = true,
    val transdInitTransE: Path? = null,
    val tucker: TuckERRunOptions? = null,
    val rotateMatryoshka: RotatEMatryoshkaOptions? = null,
    val pairre: RelationProjectionRunOptions? = null,
    val triplere: TripleRERunOptions? = null,
    val autosf: AutoSFRunOptions? = null,
    val compgcn: CompGCNRunOptions? = null,
    val hitter: HittERRunOptions? = null,
    val rescal: RescalRunOptions? = null,
    val ptranse: PTransERunOptions? = null,
    val lineare: LineaRERunOptions? = null,
    val cpN3: CpN3RunOptions? = null,
    val modelOutput: Path? = null,
    val modelInput: Path? = null,
    val fastTransE: FastTransERunOptions? = null,
    val fastTransR: FastTransRRunOptions? = null,
    val fastTransD: FastTransDRunOptions? = null,
    val fastTransH: FastTransHRunOptions? = null,
    val rotate: RotatERunSettings? = null,
    val complexValidationInterval: Int? = null,
    val kgapTestOnly: Boolean = false,
    val adae: AdaERunOptions? = null,
)

/** Settings that control LineaRE model size and negative batches. */
data class LineaRERunOptions(
    val dimension: Long = 200,
    val numNegatives: Int = 128,
    val batchSize: Int = 128,
) {
    init {
        require(dimension > 0 && numNegatives > 0 && batchSize > 0) { "LineaRE dimensions and batch sizes must be positive." }
    }
}

/** Optional RotatE architecture and optimizer settings. */
data class RotatERunSettings(
    val dimensions: Long = DIMENSION,
    val gamma: Float = 12f,
    val temperature: Float = 1f,
    val negatives: Int = 256,
    val batchSize: Int = 512,
    val learningRate: Float = 0.0001f,
) {
    init {
        require(dimensions > 0 && negatives > 0 && batchSize > 0)
        require(listOf(gamma, temperature, learningRate).all { it.isFinite() && it > 0f })
    }
}

enum class EvaluationSplit { TRAIN, VALID, TEST }

data class LinkPredictionResult(
    val split: EvaluationSplit,
    val filtered: Boolean,
    val head: Map<String, Float>,
    val tail: Map<String, Float>,
    val totalEmbeddingDimension: Long? = null,
)

internal class EmbeddingDataset(
    val train: TriplesInfo,
    val valid: TriplesInfo?,
    val test: TriplesInfo?,
) {
    private val splits = listOfNotNull(train, valid, test)
    val numEntities = splits.maxOf { it.numEntities }
    val numRelations = splits.maxOf { it.numEdges }
    val knownTriples = splits.flatMap { it.inputList }

    init {
        val seen = HashSet<TripleKey>()
        for (split in splits) {
            val keys = split.inputList.mapTo(HashSet()) { TripleKey(it[0], it[1], it[2]) }
            require(keys.none { it in seen }) { "Train, validation and test splits must be disjoint." }
            seen.addAll(keys)
        }
    }

    fun evaluationSplits(): List<Pair<EvaluationSplit, TriplesInfo>> =
        listOfNotNull(
            valid?.let { EvaluationSplit.VALID to it },
            test?.let { EvaluationSplit.TEST to it },
        ).ifEmpty { listOf(EvaluationSplit.TRAIN to train) }
}

private fun loadSplit(
    manager: NDManager,
    path: String,
    format: TripleFormat?,
): TriplesInfo {
    val input =
        when (format ?: if (path.endsWith(".csv", ignoreCase = true)) TripleFormat.CSV else TripleFormat.TSV) {
            TripleFormat.CSV -> CsvToNdarray(manager).read(path)
            TripleFormat.TSV -> TsvToNdarray(manager).read(path)
        }
    require(input.size() > 0) { "Empty triple file: $path" }
    return buildTriplesInfo(input)
}

/** Train a registered model and report rankings on the requested splits. */
fun runEmbedding(options: EmbeddingRunOptions): List<LinkPredictionResult> = runEmbedding(options) { _, _ -> }

internal fun runEmbedding(
    options: EmbeddingRunOptions,
    reportTraining: Boolean = false,
    onKGaPResult: (LinkPredictionResult) -> Unit = {},
    onCustomizEDimensions: (Map<Int, Int>) -> Unit = {},
    teacherInput: Path? = null,
    teacherOutput: Path? = null,
    evaluateTeacher: ((NDManager, EmbeddingDataset, TriplePredictor, Boolean, Block) -> Unit)? = null,
    onAdaEDimensions: (Map<Int, Int>) -> Unit = {},
    afterTraining: (Block, TriplesInfo) -> Unit = { _, _ -> },
): List<LinkPredictionResult> {
    require(options.modelInput == null || teacherInput == null) { "Specify only one model input path." }
    require((options.modelInput == null && teacherInput == null) || options.transdInitTransE == null) {
        "--model-input cannot be combined with --transd-init-transe."
    }
    require(options.epochs > 0) { "Epochs must be positive." }
    val modelName = options.model.lowercase()
    require(modelName in embeddingModels) {
        "Unknown model ${options.model}. Available models: ${embeddingModels.joinToString()}."
    }
    require(options.kgap == null || modelName == "kgap") { "KGaP options require model kgap." }
    require(options.adae == null || modelName == "adae") { "AdaE options require model adae." }
    require(options.customize == null || modelName == "customize") { "CustomizE options require model customize." }
    require(listOfNotNull(options.modelOutput, options.kgap?.output, teacherOutput).size <= 1) {
        "Specify only one model output path."
    }
    require(options.transdInitTransE == null || modelName == "transd") { "TransE checkpoint initialization requires model transd." }
    require(options.tucker == null || modelName == "tucker") { "TuckER options require model tucker." }
    require(options.rotateMatryoshka == null || modelName == "rotate-matryoshka") { "Matryoshka options require rotate-matryoshka." }
    require(options.pairre == null || modelName == "pairre") { "PairRE options require model pairre." }
    require(options.triplere == null || modelName == "triplere") { "TripleRE options require model triplere." }
    require(options.autosf == null || modelName == "autosf") { "AutoSF options require model autosf." }
    require(options.compgcn == null || modelName == "compgcn") { "CompGCN options require model compgcn." }
    require(options.hitter == null || modelName == "hitter") { "HittER options require model hitter." }
    require(options.rescal == null || modelName == "rescal") { "RESCAL options require a RESCAL model." }
    require(options.ptranse == null || modelName == "ptranse") { "PTransE options require model ptranse." }
    require(options.fastTransE == null || modelName == "transe") { "Fast TransE options require model transe." }
    require(evaluateTeacher == null || modelName in tripleTeacherModels) { "Model $modelName does not expose scalar triple prediction." }
    val rotateSettings = options.rotate
    require(rotateSettings == null || modelName == "rotate") { "RotatE settings require model rotate." }
    val complexInterval = options.complexValidationInterval
    require(complexInterval == null || (modelName == "complex" && options.valid != null && complexInterval in 1..options.epochs)) {
        "ComplEx validation requires a validation split and an interval between 1 and the epoch limit."
    }
    require(!options.kgapTestOnly || modelName == "kgap") { "Test-only mode requires model kgap." }
    require(options.lineare == null || modelName == "lineare") { "LineaRE options require a LineaRE model." }
    require(options.cpN3 == null || modelName == "cp-n3") { "CP-N3 options require model cp-n3." }
    require(options.fastTransH == null || modelName == "transh") { "Fast TransH options require model transh." }
    require(options.fastTransD == null || modelName == "transd") { "Fast TransD options require model transd." }
    require(options.fastTransR == null || modelName == "transr") { "Fast TransR options require model transr." }
    require(options.fastTransR?.initTransE == null || (options.modelInput == null && teacherInput == null)) {
        "TransR warm start cannot be combined with a model input."
    }
    val manager = options.device?.let { NDManager.newBaseManager(it) } ?: NDManager.newBaseManager()
    return manager.use {
        (options.seed ?: 42.takeIf { modelName == "customize" || modelName == "adae" })?.let { manager.engine.setRandomSeed(it) }
        val data =
            EmbeddingDataset(
                loadSplit(manager, options.train, options.format),
                options.valid?.let { path -> loadSplit(manager, path, options.format) },
                options.test?.let { path -> loadSplit(manager, path, options.format) },
            )
        when (modelName) {
            "kgap" -> {
                return@use runKGaP(manager, data, options, options.kgapTestOnly, onKGaPResult)
            }

            "customize" -> {
                return@use runCustomizE(manager, data, options, onCustomizEDimensions)
            }

            "adae" -> {
                return@use runAdaE(manager, data, options, reportTraining, onAdaEDimensions)
            }

            "tucker" -> {
                return@use runTuckER(manager, data, options, reportTraining)
            }

            "pairre" -> {
                val settings = options.pairre ?: RelationProjectionRunOptions()
                val block = PairRE(data.numEntities, data.numRelations, settings.dimension, settings.margin)
                return@use runRelationProjection(manager, data, options, block, settings, reportTraining, afterTraining)
            }

            "triplere" -> {
                val model = options.triplere ?: TripleRERunOptions()
                val settings = model.training
                val block =
                    TripleRE(
                        data.numEntities,
                        data.numRelations,
                        settings.dimension,
                        model.variant,
                        settings.margin,
                        model.projectionOffset,
                    )
                return@use runRelationProjection(manager, data, options, block, settings, reportTraining, afterTraining)
            }

            "rescal" -> {
                return@use runRescal(manager, data, options, reportTraining, afterTraining)
            }

            "hitter" -> {
                return@use runHittER(manager, data, options)
            }

            "compgcn" -> {
                return@use runCompGCN(manager, data, options, reportTraining)
            }

            "autosf" -> {
                return@use runAutoSF(manager, data, options, reportTraining, afterTraining)
            }

            "ptranse" -> {
                return@use runPTransE(manager, data, options, reportTraining, afterTraining)
            }

            "cp-n3" -> {
                return@use runCpN3(manager, data, options, reportTraining, afterTraining)
            }
        }
        val fastTransE = if (modelName == "transe") options.fastTransE ?: defaultFastTransEOptions() else null
        val fastTransR = if (modelName == "transr") options.fastTransR ?: FastTransRRunOptions() else null
        val fastTransD =
            if (modelName == "transd") {
                options.fastTransD ?: FastTransDRunOptions(dimension = if (options.transdInitTransE != null) DIMENSION.toInt() else 100)
            } else {
                null
            }
        val fastTransH = if (modelName == "transh") options.fastTransH ?: FastTransHRunOptions() else null
        val block =
            if (fastTransH != null) {
                TransH(data.numEntities, data.numRelations, fastTransH.dimension.toLong())
            } else if (fastTransD != null) {
                TransD(data.numEntities, data.numRelations, fastTransD.dimension.toLong(), fastTransD.relationDimension.toLong())
            } else if (fastTransR != null) {
                TransR(data.numEntities, data.numRelations, fastTransR.dimension.toLong(), fastTransR.relationDimension.toLong())
            } else if (fastTransE != null) {
                TransE(data.numEntities, data.numRelations, fastTransE.dimension.toLong())
            } else if (modelName == "lineare") {
                val settings = options.lineare ?: LineaRERunOptions()
                LineaRE(data.numEntities, data.numRelations, settings.dimension, settings.numNegatives, settings.batchSize)
            } else if (modelName == "rotate-matryoshka") {
                RotatE(data.numEntities, data.numRelations, DIMENSION, matryoshka = options.rotateMatryoshka ?: RotatEMatryoshkaOptions())
            } else if (rotateSettings == null) {
                createEmbeddingBlock(modelName, data.numEntities, data.numRelations)
            } else {
                RotatE(
                    data.numEntities,
                    data.numRelations,
                    rotateSettings.dimensions,
                    rotateSettings.gamma,
                    rotateSettings.temperature,
                    rotateSettings.negatives,
                    rotateSettings.batchSize,
                )
            }
        Model.newInstance(modelName, manager.device).use { model ->
            model.block = block
            val trainingStarted = System.nanoTime()
            val modelInput = teacherInput ?: options.modelInput
            if (modelInput != null) {
                loadTeacherCheckpoint(manager, modelInput, modelName, data, block)
                val description = if (teacherInput == null) "model" else "XKE teacher"
                println("Loaded $description from $modelInput")
            } else if (block is TransH && fastTransH != null) {
                trainFastTransH(manager, data, options, block, fastTransH)
            } else if (block is TransD && fastTransD != null) {
                trainFastTransD(manager, data, options, block, fastTransD)
            } else if (block is TransR && fastTransR != null) {
                trainFastTransR(manager, data, options, block, fastTransR)
            } else if (block is TransE && fastTransE != null) {
                trainFastTransE(manager, data, options, block, fastTransE)
            } else if (block is ConvE) {
                val training =
                    TriplesInfo(
                        data.train.input,
                        data.train.inputList,
                        data.numEntities,
                        data.numRelations,
                        data.train.numTriples,
                    )
                trainConvE(model, block, training, manager, options.epochs, options.seed?.let(::Random) ?: Random.Default)
            } else if (block is ComplEx) {
                trainComplEx(model, block, data, manager, options.epochs, complexInterval)
            } else {
                val batchSize = (block as? RotatE)?.batchSize ?: (block as? BoxE)?.batchSize ?: (block as? LineaRE)?.batchSize ?: BATCH_SIZE
                val shape = Shape(batchSize.toLong(), TRIPLE)
                val optimizer =
                    rotateSettings?.let { Optimizer.adam().optLearningRateTracker(Tracker.fixed(it.learningRate)).build() }
                        ?: embeddingOptimizer(block)
                block.initialize(manager, DataType.FLOAT32, shape)
                val config =
                    DefaultTrainingConfig(Loss.l1Loss())
                        .optOptimizer(optimizer)
                        .optDevices(arrayOf(manager.device))
                newTrainer(model, config, shape).use { trainer ->
                    EmbeddingTrainer(
                        manager.newSubManager(),
                        data.train.input,
                        data.numEntities,
                        trainer,
                        options.epochs,
                        enableMatryoshka = modelName.endsWith("-matryoshka"),
                        lineareSeed = options.seed.takeIf { block is LineaRE },
                        rotateSeed = options.seed.takeIf { block is RotatE && block.matryoshka != null },
                    ).use { trainerLoop ->
                        when {
                            block is RotatE && data.valid != null -> trainRotatE(trainerLoop, model, block, data, manager)
                            else -> trainerLoop.training(batchSize)
                        }
                    }
                }
            }
            if (modelInput == null && block is RotatE && block.matryoshka?.evaluatePrefix == true) {
                println("Matryoshka training seconds=${(System.nanoTime() - trainingStarted) / 1e9}")
            }
            if (block is TransE) {
                require(
                    block.getEntities().shape == Shape(data.numEntities, block.dim) &&
                        block.getEdges().shape == Shape(data.numRelations, block.dim),
                ) { "TransE checkpoint embedding width differs from --embedding-dim." }
            }
            saveModelOutput(options, data, block)
            if (teacherOutput != null) {
                saveTeacherCheckpoint(teacherOutput, modelName, data, block)
                println("Saved XKE teacher to $teacherOutput")
            }
            afterTraining(block, data.train)
            TriplePredictor(model).use predict@{ predictor ->
                if (evaluateTeacher != null) {
                    val higherIsBetter =
                        embeddingEvaluator(emptyList(), manager.newSubManager(), predictor, data.numEntities, block, false, emptyList())
                            .use {
                                it.higherIsBetter
                            }
                    evaluateTeacher(manager, data, predictor, higherIsBetter, block)
                    return@predict emptyList<LinkPredictionResult>()
                }
                val splits =
                    if (reportTraining) listOf(EvaluationSplit.TRAIN to data.train) else data.evaluationSplits()
                if (block is DistMult && modelName == "distmult-matryoshka") {
                    block.matryoshkaDimensions.flatMap { dimension ->
                        evaluateEmbeddingSplits(model, manager, predictor, data, splits, options, dimension)
                    }
                } else if (block is RotatE && block.matryoshka?.evaluatePrefix == true) {
                    listOf(block.prefixTotalDimension, block.dim * 2).flatMap { dimension ->
                        val evaluationStarted = System.nanoTime()
                        val results =
                            splits.map { (split, rows) ->
                                ResultEvalRotatE(
                                    rows.inputList,
                                    manager.newSubManager(),
                                    predictor,
                                    data.numEntities,
                                    block,
                                    filtered = options.filtered,
                                    knownTriples = data.knownTriples,
                                    totalDimension = dimension,
                                ).use { LinkPredictionResult(split, options.filtered, it.getHeadResult(), it.getTailResult(), dimension) }
                            }
                        println("Matryoshka evaluation totalDim=$dimension seconds=${(System.nanoTime() - evaluationStarted) / 1e9}")
                        results
                    }
                } else {
                    val evaluationStarted = System.nanoTime()
                    evaluateEmbeddingSplits(model, manager, predictor, data, splits, options).also {
                        if (fastTransE != null) {
                            println("Fast TransE evaluation seconds=${(System.nanoTime() - evaluationStarted) / 1e9}")
                        }
                    }
                }
            }
        }
    }
}

private fun trainRotatE(
    training: EmbeddingTrainer,
    model: Model,
    block: RotatE,
    data: EmbeddingDataset,
    manager: NDManager,
) {
    val validation = checkNotNull(data.valid).inputList
    val known = data.train.inputList + validation
    TriplePredictor(model).use { predictor ->
        block.getEntities().duplicate().use { bestEntities ->
            block.getEdges().duplicate().use { bestRelations ->
                var bestMrr = Float.NEGATIVE_INFINITY
                training.training { epoch ->
                    val mrr =
                        try {
                            embeddingEvaluator(validation, manager.newSubManager(), predictor, data.numEntities, block, true, known)
                                .use { (it.getHeadResult().getValue("MRR") + it.getTailResult().getValue("MRR")) / 2f }
                        } catch (e: NonFiniteRankingScore) {
                            println("Skipping RotatE validation epoch $epoch with non-finite scores.")
                            return@training
                        }
                    if (mrr > bestMrr) {
                        bestMrr = mrr
                        block.getEntities().copyTo(bestEntities)
                        block.getEdges().copyTo(bestRelations)
                    }
                    println("Validation epoch $epoch filtered MRR $mrr")
                }
                check(bestMrr.isFinite()) { "No RotatE checkpoint had finite validation scores." }
                bestEntities.copyTo(block.getEntities())
                bestRelations.copyTo(block.getEdges())
            }
        }
    }
}

private fun trainComplEx(
    model: Model,
    block: ComplEx,
    data: EmbeddingDataset,
    manager: NDManager,
    epochs: Int,
    validationInterval: Int?,
) {
    val batchSize = maxOf(1, data.train.numTriples / 100)
    val shape = Shape(batchSize.toLong(), TRIPLE)
    block.initialize(manager, DataType.FLOAT32, shape)
    val config =
        DefaultTrainingConfig(Loss.l1Loss())
            .optOptimizer(embeddingOptimizer(block))
            .optDevices(arrayOf(manager.device))
    newTrainer(model, config, shape).use { trainer ->
        val loop = ComplExTrainer(block, trainer, data.train.inputList, batchSize)
        if (validationInterval == null) {
            repeat(epochs) { loop.trainEpoch(manager) }
        } else {
            trainComplExWithValidation(manager, model, block, data, loop, epochs, validationInterval)
        }
    }
}

private fun trainComplExWithValidation(
    manager: NDManager,
    model: Model,
    block: ComplEx,
    data: EmbeddingDataset,
    loop: ComplExTrainer,
    epochs: Int,
    interval: Int,
) {
    val validation = checkNotNull(data.valid)
    val entities = block.getEntities()
    val relations = block.getEdges()
    val allRows = NDIndex(":")
    manager.newSubManager().use { snapshots ->
        val bestEntities = entities.duplicate().also { it.attach(snapshots) }
        val bestRelations = relations.duplicate().also { it.attach(snapshots) }
        var bestMrr = Double.NEGATIVE_INFINITY
        var bestEpoch = 0
        TriplePredictor(model).use { predictor ->
            for (epoch in 1..epochs) {
                loop.trainEpoch(manager)
                if (epoch % interval != 0) continue
                val mrr =
                    ResultEvalComplEx(
                        validation.inputList,
                        snapshots.newSubManager(),
                        predictor,
                        block.numEnt,
                        block,
                        filtered = true,
                        knownTriples = data.knownTriples,
                        checkFiniteScores = true,
                    ).use { it.complExMetrics().getValue("MRR") }
                println("Epoch $epoch filtered validation MRR $mrr")
                if (mrr <= bestMrr) break
                bestMrr = mrr
                bestEpoch = epoch
                bestEntities.set(allRows, entities)
                bestRelations.set(allRows, relations)
            }
        }
        entities.set(allRows, bestEntities)
        relations.set(allRows, bestRelations)
        println("Restored ComplEx epoch $bestEpoch with filtered validation MRR $bestMrr")
    }
}
