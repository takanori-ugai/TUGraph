package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.ResultEvalTransE
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class NonFiniteRankingRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val block = TransE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            manager.create(floatArrayOf(0f, 1f, 2f), Shape(3, 1)).copyTo(block.getEntities())
            block.getEdges().set(NDIndex(":, :"), 1f)
            Model.newInstance("transe").use { model ->
                model.block = block
                model.newPredictor(NoopTranslator()).use { predictor ->
                    val triples = listOf(longArrayOf(0, 0, 2))
                    for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
                        block.getEdges().set(NDIndex(":, :"), bad)
                        ResultEval(triples, manager.newSubManager(), predictor, 3).use {
                            assertThrows<IllegalArgumentException> { it.getTailResult() }
                        }
                        ResultEvalTransE(triples, manager.newSubManager(), predictor, 3, block).use {
                            assertThrows<IllegalArgumentException> { it.getHeadResult() }
                        }
                    }
                    block.getEdges().set(NDIndex(":, :"), 1f)
                    block.getEntities().set(NDIndex("2, :"), Float.NaN)
                    val finiteTarget = listOf(longArrayOf(0, 0, 1))
                    ResultEval(finiteTarget, manager.newSubManager(), predictor, 3).use {
                        assertThrows<IllegalArgumentException> { it.getTailResult() }
                    }
                    ResultEvalTransE(finiteTarget, manager.newSubManager(), predictor, 3, block).use {
                        assertThrows<IllegalArgumentException> { it.getTailResult() }
                    }
                }
            }
        }
    }

    @Test
    fun filteredRescoreRejectsNonFinitePrediction() {
        NDManager.newBaseManager().use { manager ->
            val block = TransE(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            block.getEntities().set(NDIndex(":"), 1f)
            block.getEdges().set(NDIndex(":"), 1f)
            Model.newInstance("transe").use { model ->
                model.block = block
                val translator =
                    object : NoopTranslator() {
                        override fun processOutput(
                            ctx: ai.djl.translate.TranslatorContext,
                            list: ai.djl.ndarray.NDList,
                        ): ai.djl.ndarray.NDList {
                            // The first candidate follows its reference within the correction batch.
                            list.singletonOrThrow().set(NDIndex("1"), Float.NaN)
                            return list
                        }
                    }
                model.newPredictor(translator).use { predictor ->
                    val triples = listOf(longArrayOf(0, 0, 1), longArrayOf(0, 0, 2))
                    ResultEvalTransE(triples, manager.newSubManager(), predictor, 3, block, filtered = true).use {
                        assertThrows<IllegalArgumentException> { it.getTailResult() }
                    }
                    val heads = listOf(longArrayOf(0, 0, 2), longArrayOf(1, 0, 2))
                    ResultEvalTransE(heads, manager.newSubManager(), predictor, 3, block, filtered = true).use {
                        assertThrows<IllegalArgumentException> { it.getHeadResult() }
                    }
                }
            }
        }
    }

    @Test
    fun specializedDistMultRejectsInvalidCandidateWithFiniteTarget() {
        NDManager.newBaseManager().use { manager ->
            val block = DistMult(3, 1, 1)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            block.getEdges().set(NDIndex(":"), 1f)
            Model.newInstance("distmult").use { model ->
                model.block = block
                for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
                    manager.create(floatArrayOf(1f, 2f, bad), Shape(3, 1)).use { it.copyTo(block.getEntities()) }
                    model.newPredictor(NoopTranslator()).use { predictor ->
                        jp.live.ugai.tugraph.eval
                            .ResultEvalDistMult(
                                listOf(longArrayOf(0, 0, 1)),
                                manager.newSubManager(),
                                predictor,
                                3,
                                block,
                            ).use {
                                assertThrows<IllegalArgumentException> { it.getTailResult() }
                                assertThrows<IllegalArgumentException> { it.getHeadResult() }
                            }
                    }
                }
            }
        }
    }

    @Test
    fun otherSpecializedEvaluatorsRejectNonFiniteCandidates() {
        NDManager.newBaseManager().use { manager ->
            val blocks =
                listOf(
                    ComplEx(3, 1, 1),
                    RotatE(3, 1, 1),
                    TransR(3, 1, 1),
                    HyperComplEx(3, 1, 1, 1, 1, entityShards = 1, relationShards = 1, mixedPrecision = false),
                )
            for (block in blocks) {
                block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
                val entities =
                    when (block) {
                        is ComplEx -> block.getEntities()
                        is RotatE -> block.getEntities()
                        is TransR -> block.getEntities()
                        is HyperComplEx -> block.parameters.get("entE-0").array
                        else -> error("Unsupported model")
                    }
                Model.newInstance("ranking").use { model ->
                    model.block = block
                    model.newPredictor(NoopTranslator()).use { predictor ->
                        val triples = listOf(longArrayOf(0, 0, 1))
                        val eval =
                            when (block) {
                                is ComplEx -> {
                                    jp.live.ugai.tugraph.eval
                                        .ResultEvalComplEx(triples, manager.newSubManager(), predictor, 3, block)
                                }

                                is RotatE -> {
                                    jp.live.ugai.tugraph.eval
                                        .ResultEvalRotatE(triples, manager.newSubManager(), predictor, 3, block)
                                }

                                is TransR -> {
                                    jp.live.ugai.tugraph.eval
                                        .ResultEvalTransR(triples, manager.newSubManager(), predictor, 3, block)
                                }

                                is HyperComplEx -> {
                                    jp.live.ugai.tugraph.eval
                                        .ResultEvalHyperComplEx(triples, manager.newSubManager(), predictor, 3, block)
                                }

                                else -> {
                                    error("Unsupported model")
                                }
                            }
                        eval.use {
                            for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
                                entities.set(NDIndex("2, :"), bad)
                                assertThrows<IllegalArgumentException>("${block.javaClass.simpleName} tail $bad") { it.getTailResult() }
                                assertThrows<IllegalArgumentException>("${block.javaClass.simpleName} head $bad") { it.getHeadResult() }
                            }
                        }
                    }
                }
            }
        }
    }
}
