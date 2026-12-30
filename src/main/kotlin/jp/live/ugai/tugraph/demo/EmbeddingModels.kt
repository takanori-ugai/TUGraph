package jp.live.ugai.tugraph.demo

import ai.djl.ndarray.NDManager
import ai.djl.nn.Block
import ai.djl.training.optimizer.Adam
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.ADAGRAD_LEARNING_RATE
import jp.live.ugai.tugraph.BoxE
import jp.live.ugai.tugraph.ComplEx
import jp.live.ugai.tugraph.ConvE
import jp.live.ugai.tugraph.ConvKB
import jp.live.ugai.tugraph.DIMENSION
import jp.live.ugai.tugraph.DistMult
import jp.live.ugai.tugraph.HYPERCOMPLEX_ADAM_BETA1
import jp.live.ugai.tugraph.HYPERCOMPLEX_ADAM_BETA2
import jp.live.ugai.tugraph.HYPERCOMPLEX_ADAM_CLIP_GRAD
import jp.live.ugai.tugraph.HYPERCOMPLEX_ADAM_EPSILON
import jp.live.ugai.tugraph.HYPERCOMPLEX_ADAM_LEARNING_RATE
import jp.live.ugai.tugraph.HolE
import jp.live.ugai.tugraph.HyperComplEx
import jp.live.ugai.tugraph.LEARNING_RATE
import jp.live.ugai.tugraph.LineaRE
import jp.live.ugai.tugraph.QuatE
import jp.live.ugai.tugraph.RotatE
import jp.live.ugai.tugraph.TransD
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.TransH
import jp.live.ugai.tugraph.TransR
import jp.live.ugai.tugraph.TripleScoringBlock
import jp.live.ugai.tugraph.adaptiveHyperComplExDims
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.ResultEvalComplEx
import jp.live.ugai.tugraph.eval.ResultEvalDistMult
import jp.live.ugai.tugraph.eval.ResultEvalHyperComplEx
import jp.live.ugai.tugraph.eval.ResultEvalQuatE
import jp.live.ugai.tugraph.eval.ResultEvalRotatE
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import jp.live.ugai.tugraph.eval.ResultEvalTransR
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.DenseAdagrad

private val blockFactories: Map<String, (Long, Long) -> Block> =
    mapOf(
        "transe" to { e, r -> TransE(e, r, DIMENSION) },
        "transd" to { e, r -> TransD(e, r) },
        "transr" to { e, r -> TransR(e, r, DIMENSION) },
        "transh" to { e, r -> TransH(e, r) },
        "complex" to { e, r -> ComplEx(e, r, DIMENSION) },
        "hole" to { e, r -> HolE(e, r) },
        "boxe" to { e, r -> BoxE(e, r) },
        "lineare" to { e, r -> LineaRE(e, r) },
        "distmult" to { e, r -> DistMult(e, r, 100) },
        "distmult-128" to { e, r -> DistMult(e, r, 128) },
        "distmult-matryoshka" to { e, r -> DistMult(e, r, 128) },
        "conve" to { e, r -> ConvE(e, r) },
        "rotate" to { e, r -> RotatE(e, r, DIMENSION) },
        "convkb" to { e, r -> ConvKB(e, r) },
        "quate" to { e, r -> QuatE(e, r, DIMENSION) },
        "hypercomplex" to { e, r ->
            val dims = adaptiveHyperComplExDims(e, DIMENSION)
            HyperComplEx(e, r, dims.dH, dims.dC, dims.dE)
        },
    )

/** Models trained as blocks that predict one scalar per input triple. */
internal val tripleTeacherModels: Set<String>
    get() = blockFactories.keys + setOf("rotate-matryoshka", "quate-matryoshka")

/** Model names accepted by the common runner. */
val embeddingModels: Set<String> get() =
    tripleTeacherModels +
        setOf(
            "fast-transe",
            "kgap",
            "customize",
            "tucker",
            "triplere",
            "rescal",
            "hitter",
            "compgcn",
            "autosf",
            "ptranse",
            "cp-n3",
            "pairre",
        )

internal fun createEmbeddingBlock(
    model: String,
    entities: Long,
    relations: Long,
): Block = blockFactories.getValue(if (model in blockFactories) model else model.removeSuffix("-matryoshka"))(entities, relations)

internal fun embeddingOptimizer(block: Block): Optimizer =
    when (block) {
        is TripleScoringBlock -> {
            block.optimizer()
        }

        is ComplEx -> {
            DenseAdagrad
                .builder()
                .optLearningRateTracker(Tracker.fixed(0.5f))
                .optEpsilonInsideSqrt()
                .build()
        }

        is DistMult -> {
            DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(0.1f)).build()
        }

        is RotatE -> {
            Optimizer.adam().optLearningRateTracker(Tracker.fixed(0.0001f)).build()
        }

        is QuatE -> {
            DenseAdagrad.builder().optLearningRateTracker(Tracker.fixed(ADAGRAD_LEARNING_RATE)).build()
        }

        is HyperComplEx -> {
            Adam
                .builder()
                .optLearningRateTracker(Tracker.fixed(HYPERCOMPLEX_ADAM_LEARNING_RATE))
                .optBeta1(HYPERCOMPLEX_ADAM_BETA1)
                .optBeta2(HYPERCOMPLEX_ADAM_BETA2)
                .optEpsilon(HYPERCOMPLEX_ADAM_EPSILON)
                .optClipGrad(HYPERCOMPLEX_ADAM_CLIP_GRAD)
                .build()
        }

        else -> {
            Optimizer.sgd().setLearningRateTracker(Tracker.fixed(LEARNING_RATE)).build()
        }
    }

internal fun embeddingEvaluator(
    queries: List<LongArray>,
    manager: NDManager,
    predictor: TriplePredictor,
    entities: Long,
    block: Block,
    filtered: Boolean,
    known: List<LongArray>,
    distMultDimension: Long? = null,
): ResultEval =
    when (block) {
        is TransE -> {
            ResultEvalTransE(queries, manager, predictor, entities, block, filtered = filtered, knownTriples = known)
        }

        is TransR -> {
            ResultEvalTransR(queries, manager, predictor, entities, block, filtered = filtered, knownTriples = known)
        }

        is ComplEx -> {
            ResultEvalComplEx(queries, manager, predictor, entities, block, filtered = filtered, knownTriples = known)
        }

        is DistMult -> {
            ResultEvalDistMult(
                queries,
                manager,
                predictor,
                entities,
                block,
                filtered = filtered,
                knownTriples = known,
                dimension = distMultDimension ?: block.dim,
            )
        }

        is RotatE -> {
            ResultEvalRotatE(queries, manager, predictor, entities, block, filtered = filtered, knownTriples = known)
        }

        is QuatE -> {
            ResultEvalQuatE(queries, manager, predictor, entities, block, filtered = filtered, knownTriples = known)
        }

        is HyperComplEx -> {
            ResultEvalHyperComplEx(queries, manager, predictor, entities, block, filtered = filtered, knownTriples = known)
        }

        is TripleScoringBlock -> {
            ResultEval(queries, manager, predictor, entities, block.higherIsBetter, filtered, known)
        }

        else -> {
            error("No evaluator for ${block::class.simpleName}.")
        }
    }
