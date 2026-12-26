package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.loss.Loss
import ai.djl.translate.NoopTranslator
import ai.djl.translate.TranslateException
import ai.djl.translate.TranslatorContext
import jp.live.ugai.tugraph.eval.ResultEval
import jp.live.ugai.tugraph.eval.TriplePredictor
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class TripleIdRegressionTest {
    @Test
    fun regression() {
        NDManager.newBaseManager().use { manager ->
            val model = TransE(2, 1, 1)
            model.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            for (triple in listOf(
                longArrayOf(-1, 0, 0),
                longArrayOf(0, -1, 0),
                longArrayOf(0, 0, -1),
                longArrayOf(2, 0, 0),
                longArrayOf(0, 1, 0),
                longArrayOf(0, 0, 2),
            )) {
                manager.create(triple).use {
                    assertThrows<IllegalArgumentException> { model.model(it, model.getEntities(), model.getEdges()) }
                }
            }
            manager.create(longArrayOf(0, 0, 1)).use {
                model.model(it, model.getEntities(), model.getEdges()).use { score -> assertTrue(score.getFloat(0).isFinite()) }
            }
        }
    }

    @Test
    fun rejectsTrainerEntityCountExceedingCapacity() {
        NDManager.newBaseManager().use { manager ->
            ai.djl.Model.newInstance("transe").use { model ->
                model.block = TransE(2, 1, 1)
                model
                    .newTrainer(
                        ai.djl.training.DefaultTrainingConfig(
                            ai.djl.training.loss.Loss
                                .l1Loss(),
                        ),
                    ).use { trainer ->
                        trainer.initialize(Shape(1, 3))
                        val triples = manager.create(longArrayOf(0, 0, 1), Shape(1, 3))
                        assertThrows<IllegalArgumentException> {
                            jp.live.ugai.tugraph.train
                                .EmbeddingTrainer(manager, triples, 3, trainer, 1)
                        }
                    }
            }
        }
    }

    @Test
    fun trainerUsesValidatedHostSnapshot() {
        NDManager.newBaseManager().use { manager ->
            Model.newInstance("distmult").use { model ->
                model.block = DistMult(3, 1, 2)
                model.newTrainer(DefaultTrainingConfig(Loss.l1Loss())).use { trainer ->
                    trainer.initialize(Shape(1, 3))
                    val raw = manager.create(intArrayOf(0, 0, 1, 1, 0, 2), Shape(2, 3))
                    EmbeddingTrainer(manager.newSubManager(), raw, 3, trainer, 1).use { embeddingTrainer ->
                        raw.set(NDIndex("0, 0"), -1)
                        embeddingTrainer.inputList[0][0] = -1
                        embeddingTrainer.training()
                        assertTrue(embeddingTrainer.lossList.single().isFinite())
                    }
                    assertThrows<IllegalArgumentException> {
                        EmbeddingTrainer(manager.newSubManager(), raw, 3, trainer, 1)
                    }
                    raw.set(NDIndex("0, 0"), 0)
                    raw.set(NDIndex("0, 1"), 1)
                    assertThrows<IllegalArgumentException> {
                        EmbeddingTrainer(manager.newSubManager(), raw, 3, trainer, 1)
                    }
                    raw.set(NDIndex("0, 1"), 0)
                    for (invalidTail in listOf(-1, 3)) {
                        raw.set(NDIndex("0, 2"), invalidTail)
                        assertThrows<IllegalArgumentException> {
                            EmbeddingTrainer(manager.newSubManager(), raw, 3, trainer, 1)
                        }
                    }
                }
            }
        }
    }

    @Test
    fun scopedValidationOnlySkipsReductionsForTheProvenArray() {
        NDManager.newBaseManager().use { manager ->
            val block = DistMult(3, 1, 2)
            val underlying = manager.create(longArrayOf(0, 0, 2), Shape(1, 3))
            var reshapes = 0
            val tracked =
                java.lang.reflect.Proxy.newProxyInstance(
                    NDArray::class.java.classLoader,
                    arrayOf(NDArray::class.java),
                ) { _, method, args ->
                    if (method.name == "reshape") reshapes++
                    method.invoke(underlying, *(args ?: emptyArray()))
                } as NDArray
            val unrelated = manager.create(longArrayOf(-1, 0, 0), Shape(1, 3))
            val bounds = TripleIdBounds(3, 1)
            assertThrows<IllegalStateException> {
                withValidatedTripleIds(block, bounds, tracked) {
                    validateTripleIds(tracked, 3, 1)
                    assertEquals(0, reshapes)
                    assertThrows<IllegalArgumentException> { validateTripleIds(unrelated, 3, 1) }
                    assertThrows<IllegalArgumentException> { validateTripleIds(tracked, 2, 1) }
                    error("Force scope cleanup")
                }
            }
            val before = reshapes
            validateTripleIds(tracked, 3, 1)
            assertTrue(reshapes > before)
        }
    }

    @Test
    fun rankingUsesHostBoundsAndPreservesOrdinaryPredictionValidation() {
        NDManager.newBaseManager().use { manager ->
            val block = DistMult(3, 1, 2)
            block.initialize(manager, DataType.FLOAT32, Shape(1, 3))
            Model.newInstance("distmult").use { model ->
                model.block = block
                val triples = listOf(longArrayOf(0, 0, 1), longArrayOf(0, 0, 2), longArrayOf(1, 0, 2))
                TriplePredictor(model).use { predictor ->
                    model.newPredictor(NoopTranslator()).use { ordinary ->
                        for (filtered in listOf(false, true)) {
                            ResultEval(triples, manager.newSubManager(), ordinary, 3, true, filtered).use { expected ->
                                ResultEval(triples, manager.newSubManager(), predictor, 3, true, filtered).use { actual ->
                                    assertEquals(expected.getTailResult(), actual.getTailResult())
                                    assertEquals(expected.getHeadResult(), actual.getHeadResult())
                                }
                            }
                        }
                    }
                    for (bad in listOf(longArrayOf(0, 1, 1), longArrayOf(0, -1, 1), longArrayOf(4294967296L, 0, 1))) {
                        ResultEval(listOf(bad), manager.newSubManager(), predictor, 3, true).use {
                            assertThrows<IllegalArgumentException> { it.getTailResult() }
                            assertThrows<IllegalArgumentException> { it.getHeadResult() }
                        }
                    }
                    val customEval =
                        object : ResultEval(triples, manager.newSubManager(), predictor, 3, true) {
                            override fun computeRanks(
                                evalBatchSize: Int,
                                entityChunkSize: Int,
                                mode: EvalMode,
                                buildBatch: (start: Int, end: Int) -> EvalBatch,
                            ): IntArray =
                                super.computeRanks(evalBatchSize, entityChunkSize, mode) { start, end ->
                                    buildBatch(start, end).also { it.basePair.set(NDIndex("0, 1"), -1) }
                                }
                        }
                    customEval.use { assertThrows<TranslateException> { it.getTailResult() } }
                    val badInput = manager.create(longArrayOf(-1, 0, 1), Shape(1, 3))
                    assertThrows<TranslateException> { predictor.predict(NDList(badInput)) }
                }

                val transformingTranslator =
                    object : NoopTranslator() {
                        override fun processInput(
                            ctx: TranslatorContext,
                            input: NDList,
                        ): NDList {
                            input[0].set(NDIndex("0, 1"), -1)
                            return input
                        }
                    }
                model.newPredictor(transformingTranslator).use { predictor ->
                    ResultEval(triples, manager.newSubManager(), predictor, 3, true).use {
                        assertThrows<TranslateException> { it.getTailResult() }
                    }
                }
            }
        }
    }
}
