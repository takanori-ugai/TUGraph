package jp.live.ugai.tugraph.train

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.nn.Activation
import ai.djl.training.ParameterStore
import ai.djl.training.Trainer
import jp.live.ugai.tugraph.HYPERCOMPLEX_BETA
import jp.live.ugai.tugraph.HYPERCOMPLEX_GAMMA
import jp.live.ugai.tugraph.HYPERCOMPLEX_LAMBDA1
import jp.live.ugai.tugraph.HYPERCOMPLEX_LAMBDA2
import jp.live.ugai.tugraph.HyperComplEx
import jp.live.ugai.tugraph.MATRYOSHKA_QUATE_DIMS
import jp.live.ugai.tugraph.MATRYOSHKA_QUATE_WEIGHTS
import jp.live.ugai.tugraph.MATRYOSHKA_ROTATE_DIMS
import jp.live.ugai.tugraph.MATRYOSHKA_ROTATE_WEIGHTS
import jp.live.ugai.tugraph.QuatE
import jp.live.ugai.tugraph.RotatE
import jp.live.ugai.tugraph.SELF_ADVERSARIAL_TEMP
import jp.live.ugai.tugraph.matryoshkaQuatEScoreValidated
import jp.live.ugai.tugraph.resolveQuatEComponentDimsWithWeights
import jp.live.ugai.tugraph.validateTripleIds

/**
 * Loss helpers for embedding models trained by [EmbeddingTrainer].
 *
 * @param trainer Trainer that owns the model and parameter store used for scoring.
 */
internal class EmbeddingLosses(
    private val trainer: Trainer,
) {
    private val margin = 1.0f

    fun computeDistMultLoss(
        pos: NDArray,
        neg: NDArray,
        scores: NDList,
    ): NDArray {
        if (scores.size == 2) return distMultMarginLoss(pos, neg)
        return NDList(distMultMarginLoss(pos, neg)).use { dimensionLosses ->
            for (i in 2 until scores.size step 2) {
                scores[i + 1].reshape(neg.shape).use { prefixNeg ->
                    dimensionLosses.add(distMultMarginLoss(scores[i], prefixNeg))
                }
            }
            NDArrays.stack(dimensionLosses).use { it.mean(intArrayOf(0)) }
        }
    }

    private fun distMultMarginLoss(
        pos: NDArray,
        neg: NDArray,
    ): NDArray =
        pos.expandDims(1).use { positive ->
            neg.sub(positive).use { difference ->
                difference.add(margin).use { shifted ->
                    shifted.maximum(0f).use { it.sum(intArrayOf(1)) }
                }
            }
        }

    /**
     * Compute per-sample loss from positive and negative scores using either a similarity-based
     * objective or a hinge (margin) objective.
     *
     * When `useSimilarityLoss` is true, loss per sample is softplus(-pos) plus an aggregate of
     * softplus(neg) across negatives; the aggregate is the mean unless `useSelfAdversarial` is true,
     * in which case negatives are weighted by a softmax over `neg` scaled by `SELF_ADVERSARIAL_TEMP`.
     * When `useSimilarityLoss` is false, the hinge loss with margin `margin` is applied and averaged
     * across negatives; `higherIsBetter` controls the hinge direction.
     *
     * @param pos Positive scores shaped (batchSize,).
     * @param neg Negative scores shaped so they can be viewed as (batchSize, numNegatives).
     * @param useSimilarityLoss If true, use the softplus-based similarity loss; otherwise use hinge loss.
     * @param useSelfAdversarial If true and `useSimilarityLoss` is true, apply self-adversarial weighting to negatives.
     * @param higherIsBetter If true, higher scores indicate better predictions and affect hinge sign.
     * @return 1D NDArray of per-sample losses with length equal to `batchSize`.
     */
    fun computeLossFromScores(
        pos: NDArray,
        neg: NDArray,
        useSimilarityLoss: Boolean,
        useSelfAdversarial: Boolean,
        higherIsBetter: Boolean,
    ): NDArray =
        if (useSimilarityLoss) {
            // softplus(-pos) + softplus(neg)
            val posLoss = pos.neg().use { Activation.softPlus(it) }
            val negLoss = Activation.softPlus(neg)
            val negAgg =
                if (useSelfAdversarial) {
                    neg.mul(SELF_ADVERSARIAL_TEMP).use { scaled ->
                        scaled.softmax(1).use { weights ->
                            negLoss.use { nLoss ->
                                weights.mul(nLoss).use { weighted ->
                                    weighted.sum(intArrayOf(1))
                                }
                            }
                        }
                    }
                } else {
                    negLoss.use { nLoss ->
                        nLoss.mean(intArrayOf(1))
                    }
                }
            posLoss.use { pLoss ->
                negAgg.use { nAgg ->
                    pLoss.add(nAgg)
                }
            }
        } else {
            val hinge =
                if (higherIsBetter) {
                    pos.expandDims(1).use { posExp ->
                        neg.sub(posExp).use { diff ->
                            diff.add(margin).use { shifted ->
                                shifted.maximum(0f)
                            }
                        }
                    }
                } else {
                    pos.expandDims(1).use { posExp ->
                        posExp.sub(neg).use { diff ->
                            diff.add(margin).use { shifted ->
                                shifted.maximum(0f)
                            }
                        }
                    }
                }
            hinge.use { it.mean(intArrayOf(1)) }
        }

    /**
     * Container for HyperComplEx loss and the corresponding positive/negative scores.
     *
     * @property loss Aggregated loss NDArray.
     * @property posScores Scores for positive samples.
     * @property negScores Scores for negative samples.
     */
    data class HyperLossResult(
        val loss: NDArray,
        val posScores: NDArray,
        val negScores: NDArray,
    )

    fun computeHyperComplExLoss(
        block: HyperComplEx,
        sample: NDArray,
        negativeSample: NDArray,
        numNegatives: Int,
        training: Boolean,
    ): NDArray {
        val result =
            computeHyperComplExLossWithScores(
                block,
                sample,
                negativeSample,
                numNegatives,
                training,
            )
        result.posScores.close()
        result.negScores.close()
        return result.loss
    }

    /**
     * Compute the HyperComplEx loss components for a batch and return the aggregated loss along with positive and negative scores.
     *
     * @param block The HyperComplEx scoring block used to compute scores and regularization.
     * @param sample NDArray of positive samples (shape: [batchSize, 3]).
     * @param negativeSample NDArray of negative samples (shape: [batchSize * numNegatives, 3]).
     * @param numNegatives Number of negative samples per positive sample.
     * @param training Whether to compute training-mode quantities (affects parameter/regularization behavior).
     * @return HyperLossResult containing:
     *   - `loss`: aggregated loss NDArray combining ranking, consistency, and regularization terms,
     *   - `posScores`: positive sample scores per input sample,
     *   - `negScores`: negative sample scores reshaped to [batchSize, numNegatives].
     */
    fun computeHyperComplExLossWithScores(
        block: HyperComplEx,
        sample: NDArray,
        negativeSample: NDArray,
        numNegatives: Int,
        training: Boolean,
    ): HyperLossResult {
        val device = sample.device
        val parameterStore = ParameterStore(trainer.manager, true)
        val posParts = block.scoreParts(sample, parameterStore, training)
        val negParts = block.scoreParts(negativeSample, parameterStore, training)
        val rawNegTotal = negParts.total
        try {
            val posScores = posParts.total
            val negScores = rawNegTotal.reshape(posScores.shape[0], numNegatives.toLong())

            val rankLoss = computeHyperComplExRankingLoss(posScores, negScores)

            val posConsistency = computeConsistencyLoss(posParts)
            val negConsistency =
                computeConsistencyLoss(negParts).use { flat ->
                    weightedNegativeConsistency(flat, negScores, HYPERCOMPLEX_BETA)
                }
            val consistency = posConsistency.use { p -> negConsistency.use { n -> p.add(n) } }

            val regLoss = block.l2RegLoss(parameterStore, device, training)
            val loss =
                rankLoss.use { r ->
                    consistency.use { c ->
                        regLoss.use { reg ->
                            c.mul(HYPERCOMPLEX_LAMBDA1).use { cScaled ->
                                reg.mul(HYPERCOMPLEX_LAMBDA2).use { regScaled ->
                                    r.add(cScaled).add(regScaled)
                                }
                            }
                        }
                    }
                }
            return HyperLossResult(
                loss = loss,
                posScores = posScores,
                negScores = negScores,
            )
        } finally {
            rawNegTotal.close()
            posParts.hyperbolic.close()
            posParts.complex.close()
            posParts.euclidean.close()
            negParts.hyperbolic.close()
            negParts.complex.close()
            negParts.euclidean.close()
        }
    }

    internal fun computeHyperComplExRankingLoss(
        posScores: NDArray,
        negScores: NDArray,
    ): NDArray {
        val gamma = HYPERCOMPLEX_GAMMA
        val beta = HYPERCOMPLEX_BETA
        val positiveLoss = posScores.neg().use { neg -> neg.add(gamma).use { Activation.softPlus(it) } }
        val negativeLoss =
            negScores.mul(beta).use { scaled ->
                scaled.softmax(1).use { weights ->
                    negScores.sub(gamma).use { shifted ->
                        Activation.softPlus(shifted).use { losses ->
                            weights.mul(losses).use { weighted -> weighted.sum(intArrayOf(1)) }
                        }
                    }
                }
            }
        return positiveLoss.use { p -> negativeLoss.use { n -> p.add(n) } }
    }

    private fun computeConsistencyLoss(parts: HyperComplEx.ScoreParts): NDArray {
        val diffHC = parts.hyperbolic.sub(parts.complex)
        val diffHE = parts.hyperbolic.sub(parts.euclidean)
        val diffCE = parts.complex.sub(parts.euclidean)
        return try {
            diffHC.pow(2).use { hc2 ->
                diffHE.pow(2).use { he2 ->
                    diffCE.pow(2).use { ce2 ->
                        hc2.add(he2).use { partial ->
                            partial.add(ce2)
                        }
                    }
                }
            }
        } finally {
            diffHC.close()
            diffHE.close()
            diffCE.close()
        }
    }

    /**
     * Computes a Matryoshka-weighted loss by aggregating per-dimension scores from a RotatE or QuatE block.
     *
     * For each configured Matryoshka dimension that is valid for the block's entity embedding size, this function
     * computes positive and negative scores at that dimension, derives a per-dimension loss via
     * computeLossFromScores(...), multiplies it by the corresponding weight, and returns the sum across dimensions.
     * For QuatE blocks, dimensions can be specified either as per-component sizes or as total embedding sizes
     * (multiples of 4); when any dimension exceeds the per-component size, dimensions are treated as total sizes
     * and converted to component sizes.
     *
     * @param block The model block used for scoring; must be a RotatE or QuatE instance.
     * @param sample NDArray of positive triples (shape [batchSize, 3]).
     * @param negativeSample NDArray of negative triples (shape [batchSize * numNegatives, 3]).
     * @param numNegatives Number of negative samples per positive triple.
     * @param useSimilarityLoss If true, compute similarity-based loss for each dimension; otherwise use hinge loss.
     * @param useSelfAdversarial If true and using similarity loss, apply self-adversarial weighting to negatives.
     * @return An NDArray containing the aggregated, weighted Matryoshka loss across all valid dimensions.
     *
     * @throws IllegalStateException if the provided block is not supported for Matryoshka scoring.
     * @throws IllegalArgumentException if dims and weights lengths differ or no valid Matryoshka dimension exists
     *                                  for the block's embedding size.
     */
    fun computeMatryoshkaLoss(
        block: Any,
        sample: NDArray,
        negativeSample: NDArray,
        numNegatives: Int,
        useSimilarityLoss: Boolean,
        useSelfAdversarial: Boolean,
        higherIsBetter: Boolean,
    ): NDArray {
        val device = sample.device
        // Create a local ParameterStore since Trainer no longer exposes it publicly.
        val parameterStore = ParameterStore(trainer.manager, true)
        val config =
            when (block) {
                is RotatE -> {
                    MatryoshkaConfig(
                        MATRYOSHKA_ROTATE_DIMS,
                        MATRYOSHKA_ROTATE_WEIGHTS,
                        block.getEntities(parameterStore, device, true),
                        block.getEdges(parameterStore, device, true),
                    )
                }

                is QuatE -> {
                    MatryoshkaConfig(
                        MATRYOSHKA_QUATE_DIMS,
                        MATRYOSHKA_QUATE_WEIGHTS,
                        block.getEntities(parameterStore, device, true),
                        block.getEdges(parameterStore, device, true),
                    )
                }

                else -> {
                    error("Matryoshka loss used with unsupported block.")
                }
            }
        val dims = config.dims
        val weights = config.weights
        val entities = config.entities
        val edges = config.edges
        require(dims.size == weights.size) { "Matryoshka dims and weights must have the same length." }

        val embDim = entities.shape[1]
        val usable = ArrayList<Pair<Long, Float>>(dims.size)
        val isQuatE = block is QuatE
        val fullCompDim =
            if (isQuatE) {
                require(embDim % 4L == 0L) { "QuatE embedding width must be divisible by 4, was $embDim." }
                embDim / 4L
            } else {
                0L
            }
        val useTotalDims = isQuatE && dims.any { it > fullCompDim }
        if (isQuatE) {
            usable.addAll(resolveQuatEComponentDimsWithWeights(dims, weights, fullCompDim, embDim))
        } else {
            for (i in dims.indices) {
                val d = dims[i]
                if (d <= 0L) continue
                if (d <= embDim && d % 2L == 0L) {
                    usable.add(d to weights[i])
                }
            }
        }
        val dimLabel =
            if (isQuatE) {
                if (useTotalDims) {
                    "QuatE total dim (emb=$embDim)"
                } else {
                    "QuatE component dim (full=$fullCompDim, emb=$embDim)"
                }
            } else {
                "embedding size $embDim"
            }
        require(usable.isNotEmpty()) { "No valid Matryoshka dims for $dimLabel." }

        validateTripleIds(sample, entities.shape[0], edges.shape[0])
        validateTripleIds(negativeSample, entities.shape[0], edges.shape[0])
        var total: NDArray? = null
        try {
            for ((dim, weight) in usable) {
                val posScores =
                    when (block) {
                        is RotatE -> block.scoreValidated(sample, entities, edges, dim)
                        is QuatE -> matryoshkaQuatEScoreValidated(sample, entities, edges, dim, fullCompDim)
                        else -> error("Matryoshka loss used with unsupported block.")
                    }
                val negScores =
                    when (block) {
                        is RotatE -> block.scoreValidated(negativeSample, entities, edges, dim)
                        is QuatE -> matryoshkaQuatEScoreValidated(negativeSample, entities, edges, dim, fullCompDim)
                        else -> error("Matryoshka loss used with unsupported block.")
                    }
                val negReshaped = negScores.reshape(posScores.shape[0], numNegatives.toLong())
                val loss =
                    if (block is RotatE) {
                        rotateLoss(block, posScores, negReshaped)
                    } else {
                        computeLossFromScores(
                            posScores,
                            negReshaped,
                            useSimilarityLoss,
                            useSelfAdversarial,
                            higherIsBetter,
                        )
                    }
                val weighted = loss.mul(weight)
                loss.close()
                negReshaped.close()
                posScores.close()
                negScores.close()
                total =
                    if (total == null) {
                        weighted
                    } else {
                        val sum = total.add(weighted)
                        total.close()
                        weighted.close()
                        sum
                    }
            }
            val result = requireNotNull(total) { "Matryoshka loss total is null." }
            total = null
            return result
        } finally {
            total?.close()
            entities.close()
            edges.close()
        }
    }

    private class MatryoshkaConfig(
        val dims: LongArray,
        val weights: FloatArray,
        val entities: NDArray,
        val edges: NDArray,
    )
}

internal fun weightedNegativeConsistency(
    flat: NDArray,
    scores: NDArray,
    beta: Float,
): NDArray =
    flat.reshape(scores.shape).use { perPositive ->
        scores.mul(beta).use { scaled ->
            scaled.softmax(1).use { weights ->
                perPositive.mul(weights).use { it.sum(intArrayOf(1)) }
            }
        }
    }

internal fun rotateLoss(
    block: RotatE,
    positive: NDArray,
    negatives: NDArray,
): NDArray = distanceNegativeSamplingLoss(block.gamma, block.adversarialTemperature, positive, negatives)

internal fun rotateReusedMatryoshkaLoss(
    block: RotatE,
    scores: NDList,
    negatives: Int,
): NDArray {
    val (prefixWeight, fullWeight) = MATRYOSHKA_ROTATE_WEIGHTS
    val rows = scores[0].size()
    return scores[1].reshape(rows, negatives.toLong()).use { fullNegatives ->
        scores[3].reshape(rows, negatives.toLong()).use { prefixNegatives ->
            rotateLoss(block, scores[0], fullNegatives).use { full ->
                rotateLoss(block, scores[2], prefixNegatives).use { prefix ->
                    prefix.mul(prefixWeight).use { weightedPrefix ->
                        full.mul(fullWeight).use { weightedFull -> weightedPrefix.add(weightedFull) }
                    }
                }
            }
        }
    }
}

internal fun distanceNegativeSamplingLoss(
    margin: Float,
    temperature: Float,
    positive: NDArray,
    negatives: NDArray,
    beta: Float = 1f,
): NDArray {
    val parent = positive.manager
    return parent.newSubManager().use { scope ->
        scope.tempAttachAll(positive, negatives)

        fun softplus(value: NDArray): NDArray =
            if (beta == 1f) Activation.softPlus(value) else Activation.softPlus(value.mul(beta)).div(beta)

        val positiveLoss = softplus(positive.sub(margin))
        val weights = negatives.mul(-temperature).softmax(1).stopGradient()
        val negativeLoss = softplus(negatives.neg().add(margin))
        positiveLoss.add(weights.mul(negativeLoss).sum(intArrayOf(1))).also { it.attach(parent) }
    }
}
