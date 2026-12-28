package jp.live.ugai.tugraph.demo

import ai.djl.Model
import ai.djl.ndarray.NDManager
import jp.live.ugai.tugraph.DistMult
import jp.live.ugai.tugraph.RESULT_EVAL_BATCH_SIZE
import jp.live.ugai.tugraph.TransE
import jp.live.ugai.tugraph.eval.TriplePredictor
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CompletionException
import java.util.concurrent.Executors

internal fun evaluateEmbeddingSplits(
    model: Model,
    manager: NDManager,
    predictor: TriplePredictor,
    data: EmbeddingDataset,
    splits: List<Pair<EvaluationSplit, TriplesInfo>>,
    options: EmbeddingRunOptions,
    distMultDimension: Long? = null,
): List<LinkPredictionResult> {
    val block = model.block
    val parallel = options.parallelEvaluation && (block is TransE || block is DistMult)

    fun evaluator(
        queries: TriplesInfo,
        scoringPredictor: TriplePredictor,
    ) = embeddingEvaluator(
        queries.inputList,
        manager.newSubManager(),
        scoringPredictor,
        data.numEntities,
        block,
        options.filtered,
        data.knownTriples,
        distMultDimension,
    )

    fun sequential(
        split: EvaluationSplit,
        queries: TriplesInfo,
    ): LinkPredictionResult =
        evaluator(queries, predictor).use {
            LinkPredictionResult(split, options.filtered, it.getHeadResult(), it.getTailResult(), distMultDimension)
        }

    val minParallelQueries = 2 * RESULT_EVAL_BATCH_SIZE
    if (!parallel || splits.none { it.second.numTriples >= minParallelQueries }) {
        return splits.map { (split, queries) -> sequential(split, queries) }
    }

    val worker = Executors.newSingleThreadExecutor { task -> Thread(task, "tugraph-head-evaluation") }
    try {
        TriplePredictor(model).use { headPredictor ->
            return splits.map { (split, queries) ->
                if (queries.numTriples < minParallelQueries) {
                    sequential(split, queries)
                } else {
                    val head =
                        CompletableFuture.supplyAsync({
                            evaluator(queries, headPredictor).use { it.getHeadResult() }
                        }, worker)
                    val tail =
                        try {
                            evaluator(queries, predictor).use { it.getTailResult() }
                        } catch (failure: Throwable) {
                            // Wait even if the caller was interrupted so the model and predictor remain alive.
                            head.handle { _, _ -> Unit }.join()
                            throw failure
                        }
                    val headMetrics =
                        try {
                            head.join()
                        } catch (failure: CompletionException) {
                            throw failure.cause ?: failure
                        }
                    LinkPredictionResult(split, options.filtered, headMetrics, tail, distMultDimension)
                }
            }
        }
    } finally {
        worker.shutdown()
    }
}
