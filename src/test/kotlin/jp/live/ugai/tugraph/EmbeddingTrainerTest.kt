package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.metric.Metrics
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.Trainer
import ai.djl.training.listener.TrainingListenerAdapter
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.tugraph.train.DenseAdagrad
import jp.live.ugai.tugraph.train.EmbeddingTrainer
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.BeforeEach
import org.junit.jupiter.api.Test

/**
 * Comprehensive test class for EmbeddingTrainer.
 *
 * Tests the EmbeddingTrainer's initialization, training loop, negative sampling,
 * loss computation, and edge cases.
 */
class EmbeddingTrainerTest {
    private lateinit var manager: NDManager

    @BeforeEach
    fun setUp() {
        manager = NDManager.newBaseManager()
    }

    @AfterEach
    fun tearDown() {
        manager.close()
    }

    @Test
    fun transHAppliesTheConstraintOncePerOptimizerStep() {
        fun trainOneBatch(size: Int): Float {
            val shape = Shape(size.toLong(), TRIPLE)
            val triples = manager.create(LongArray(size * 3) { if (it % 3 == 2) 1L else 0L }, shape)
            val block = TransH(2, 1, dimension = 2, constraintWeight = 1f)
            block.initialize(manager, DataType.FLOAT32, shape)
            // Identical entities and zero translation make all ranking-score gradients zero.
            block.parameters
                .get("entities")
                .array
                .set(floatArrayOf(2f, 0f, 2f, 0f))
            block.parameters
                .get("relations")
                .array
                .set(floatArrayOf(0f, 0f))
            block.parameters
                .get("normals")
                .array
                .set(floatArrayOf(0f, 1f))
            Model.newInstance("transh", manager.device).use { model ->
                model.block = block
                val optimizer = Optimizer.sgd().setLearningRateTracker(Tracker.fixed(0.1f)).build()
                val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
                model.newTrainer(config).use { trainer ->
                    trainer.initialize(shape)
                    EmbeddingTrainer(manager.newSubManager(), triples, 2, trainer, 1).use { it.training(size) }
                }
                return block.parameters
                    .get("entities")
                    .array
                    .getFloat(0, 0)
            }
        }

        assertEquals(1.6f, trainOneBatch(1), 1e-5f)
        assertEquals(1.6f, trainOneBatch(4), 1e-5f)
    }

    @Test
    fun transENormalizesBeforeFirstBatchAndSumsGradients() {
        val shape = Shape(2, TRIPLE)
        val triples = manager.create(longArrayOf(0, 0, 1, 0, 1, 1), shape)
        val transE = TransE(2, 2, 2)
        transE.initialize(manager, DataType.FLOAT32, shape)
        manager.create(floatArrayOf(2f, 0f, 0f, 3f), Shape(2, 2)).use {
            transE.getEntities().set(NDIndex(":"), it)
        }
        manager.create(floatArrayOf(0.6f, 0.8f, 0.6f, 0.8f), Shape(2, 2)).use {
            transE.getEdges().set(NDIndex(":"), it)
        }
        Model.newInstance("transe", manager.device).use { model ->
            model.block = transE
            val optimizer = Optimizer.sgd().setLearningRateTracker(Tracker.fixed(0.1f)).build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            model.newTrainer(config).use { trainer ->
                trainer.initialize(shape)
                trainer.metrics = Metrics()
                EmbeddingTrainer(manager.newSubManager(), triples, 2, trainer, 1).use {
                    it.training()
                    // Both endpoint replacements produce a self-loop with the same negative score.
                    assertEquals(2.8f, it.lossList.single(), 1e-5f)
                }
                val relations = transE.getEdges().toFloatArray()
                assertEquals(1.0f, relations[1], 1e-5f)
                assertEquals(1.0f, relations[3], 1e-5f)
                val entities = transE.getEntities().toFloatArray()
                assertEquals(0.8f, entities[0], 1e-5f)
                assertEquals(0.2f, entities[1], 1e-5f)
            }
        }
    }

    @Test
    fun transEStopsOnRawValidationRankAndRestoresBestEmbeddings() {
        val shape = Shape(1, TRIPLE)
        val input = manager.create(longArrayOf(0, 0, 2), shape)
        val transE = TransE(3, 1, 1)
        transE.initialize(manager, DataType.FLOAT32, shape)
        val listener =
            object : TrainingListenerAdapter() {
                private var epoch = 0

                override fun onEpoch(trainer: Trainer) {
                    epoch++
                    val best = epoch == EVAL_EVERY
                    val values =
                        when (epoch) {
                            EVAL_EVERY -> floatArrayOf(0f, 1f, 3f)
                            3 * EVAL_EVERY -> floatArrayOf(0f, 1f, Float.NaN)
                            else -> floatArrayOf(0f, 3f, 1f)
                        }
                    manager.create(values, Shape(3, 1)).use {
                        transE.getEntities().set(NDIndex(":"), it)
                    }
                    manager.create(floatArrayOf(if (best) 1f else 0.5f), Shape(1, 1)).use {
                        transE.getEdges().set(NDIndex(":"), it)
                    }
                }
            }
        Model.newInstance("transe", manager.device).use { model ->
            model.block = transE
            val config =
                DefaultTrainingConfig(Loss.l1Loss())
                    .optDevices(arrayOf(manager.device))
                    .addTrainingListeners(listener)
            model.newTrainer(config).use { trainer ->
                trainer.initialize(shape)
                trainer.metrics = Metrics()
                EmbeddingTrainer(manager.newSubManager(), input, 3, trainer, 4 * EVAL_EVERY).use {
                    it.training(listOf(longArrayOf(0, 0, 1)), patience = 2)
                    assertEquals(3 * EVAL_EVERY, it.lossList.size)
                }
                assertEquals(2, trainer.metrics.getMetric("validation_mean_rank").size)
                assertEquals(listOf(0f, 1f, 3f), transE.getEntities().toFloatArray().toList())
                assertEquals(1f, transE.getEdges().toFloatArray().single())
            }
        }
    }

    @Test
    fun testEmbeddingTrainerInitialization() {
        val triples =
            manager.create(
                longArrayOf(
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    2,
                    0,
                    1,
                ),
            )
        val numEntities = 3L
        val numEdges = 2L
        val dim = 8L
        val rotate =
            RotatE(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("rotate").also { it.block = rotate }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertNotNull(embeddingTrainer)
        assertNotNull(embeddingTrainer.inputList)
        assertEquals(3, embeddingTrainer.inputList.size)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerInputListConstruction() {
        val triples =
            manager.create(
                longArrayOf(
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    2,
                    0,
                    1,
                    3,
                    2,
                    4,
                ),
            )
        val numEntities = 5L
        val numEdges = 3L
        val dim = 8L
        val distMult =
            DistMult(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("distmult").also { it.block = distMult }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertEquals(4, embeddingTrainer.inputList.size)
        // Verify first triple
        assertEquals(0L, embeddingTrainer.inputList[0][0])
        assertEquals(0L, embeddingTrainer.inputList[0][1])
        assertEquals(1L, embeddingTrainer.inputList[0][2])
        // Verify last triple
        assertEquals(3L, embeddingTrainer.inputList[3][0])
        assertEquals(2L, embeddingTrainer.inputList[3][1])
        assertEquals(4L, embeddingTrainer.inputList[3][2])
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun distMultValidationUsesTheSameRegularizationBatchCountAsTraining() {
        val rows = LongArray(33) { index -> if (index % 3 == 1) 0L else (index / 3).toLong() }
        val triples = manager.create(rows, Shape(11, TRIPLE))
        val block = DistMult(11, 1, 1)
        block.initialize(manager, DataType.FLOAT32, triples.shape)
        block.getEntities().set(FloatArray(11))
        block.getEdges().set(floatArrayOf(1f))
        Model.newInstance("distmult", manager.device).use { model ->
            model.block = block
            val optimizer =
                ai.djl.training.optimizer.Optimizer
                    .sgd()
                    .setLearningRateTracker(Tracker.fixed(0f))
                    .build()
            val config = DefaultTrainingConfig(Loss.l1Loss()).optOptimizer(optimizer).optDevices(arrayOf(manager.device))
            model.newTrainer(config).use { trainer ->
                trainer.initialize(triples.shape)
                val metrics = Metrics()
                trainer.metrics = metrics
                EmbeddingTrainer(manager.newSubManager(), triples, 11, trainer, 1).use {
                    it.training()
                    val expected = 2f + 10 * DISTMULT_L2 / 11
                    assertEquals(expected, it.lossList.single() / 11, 1e-6f)
                    assertEquals(expected, metrics.latestMetric("validate_loss").value.toFloat(), 1e-6f)
                }
            }
        }
    }

    @Test
    fun testEmbeddingTrainerWithDistMult() {
        val triples =
            manager.create(
                longArrayOf(
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                ),
            )
        val numEntities = 3L
        val numEdges = 2L
        val dim = 8L
        val distMult =
            DistMult(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("distmult").also { it.block = distMult }
        val lrt = Tracker.fixed(0.01f)
        val sgd =
            ai.djl.training.optimizer.Optimizer
                .sgd()
                .setLearningRateTracker(lrt)
                .build()
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(sgd)
                .optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertNotNull(embeddingTrainer)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerWithComplEx() {
        val triples =
            manager.create(
                longArrayOf(
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                ),
            )
        val numEntities = 3L
        val numEdges = 2L
        val dim = 8L
        val complEx =
            ComplEx(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("complex").also { it.block = complEx }
        val lrt = Tracker.fixed(0.01f)
        val adagrad = DenseAdagrad.builder().optLearningRateTracker(lrt).build()
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(adagrad)
                .optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertNotNull(embeddingTrainer)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerLossListAccumulation() {
        val triples =
            manager.create(
                longArrayOf(
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    2,
                    0,
                    1,
                ),
            )
        val numEntities = 3L
        val numEdges = 2L
        val dim = 8L
        val epochs = 3
        val transE =
            TransE(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("transe").also { it.block = transE }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, epochs)
        embeddingTrainer.training()
        assertEquals(epochs, embeddingTrainer.lossList.size, "Loss list should have one entry per epoch")
        // Verify all loss values are non-negative
        for (loss in embeddingTrainer.lossList) {
            assertTrue(loss >= 0.0f, "Loss should be non-negative")
        }
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerWithSingleTriple() {
        val triples = manager.create(longArrayOf(0, 0, 1), Shape(1, TRIPLE))
        val numEntities = 2L
        val numEdges = 1L
        val dim = 8L
        val transE =
            TransE(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("transe").also { it.block = transE }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(Shape(1, TRIPLE))
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertEquals(1, embeddingTrainer.inputList.size)
        embeddingTrainer.training()
        assertEquals(2, embeddingTrainer.lossList.size)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerWithMultipleTriples() {
        val numTriples = 20
        val triplesArray = LongArray(numTriples * 3)
        for (i in 0 until numTriples) {
            triplesArray[i * 3] = (i % 10).toLong()
            triplesArray[i * 3 + 1] = (i % 3).toLong()
            triplesArray[i * 3 + 2] = ((i + 1) % 10).toLong()
        }
        val triples = manager.create(triplesArray)
        val numEntities = 10L
        val numEdges = 3L
        val dim = 16L
        val transE =
            TransE(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("transe").also { it.block = transE }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertEquals(numTriples, embeddingTrainer.inputList.size)
        embeddingTrainer.training()
        assertEquals(2, embeddingTrainer.lossList.size)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerClose() {
        val triples = manager.create(longArrayOf(0, 0, 1, 1, 1, 2))
        val numEntities = 3L
        val numEdges = 2L
        val dim = 8L
        val transE =
            TransE(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("transe").also { it.block = transE }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 1)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerWithRotatE() {
        val triples = manager.create(longArrayOf(0, 0, 1, 1, 1, 2))
        val numEntities = 3L
        val numEdges = 2L
        val dim = 8L
        val rotate =
            RotatE(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("rotate").also { it.block = rotate }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertNotNull(embeddingTrainer)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerWithQuatE() {
        val triples = manager.create(longArrayOf(0, 0, 1, 1, 1, 2))
        val numEntities = 3L
        val numEdges = 2L
        val dim = 8L
        val quate =
            QuatE(numEntities, numEdges, dim).also {
                it.initialize(manager, DataType.FLOAT32, Shape(1, TRIPLE))
            }
        val model = Model.newInstance("quate").also { it.block = quate }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.01f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, 2)
        assertNotNull(embeddingTrainer)
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    @Test
    fun testEmbeddingTrainerLossDecreases() {
        // Either corruption yields a self-loop with the same TransE energy.
        val triples = manager.create(longArrayOf(0, 0, 1), Shape(1, TRIPLE))
        val numEntities = 2L
        val epochs = 10
        val transE =
            TransE(numEntities, 1, 2).also {
                it.initialize(manager, DataType.FLOAT32, triples.shape)
                it.parameters
                    .get("entities")
                    .array
                    .set(floatArrayOf(1f, 0f, -1f, 0f))
                it.parameters
                    .get("edges")
                    .array
                    .set(floatArrayOf(0f, 0f))
            }
        val model = Model.newInstance("transe").also { it.block = transE }
        val config =
            DefaultTrainingConfig(Loss.l1Loss())
                .optOptimizer(
                    ai.djl.training.optimizer.Optimizer
                        .sgd()
                        .setLearningRateTracker(Tracker.fixed(0.1f))
                        .build(),
                ).optDevices(manager.engine.getDevices(1))
        val trainer =
            model.newTrainer(config).also {
                it.initialize(triples.shape)
                it.metrics = Metrics()
            }
        disableGradientChecks(trainer)
        val embeddingTrainer = EmbeddingTrainer(manager.newSubManager(), triples, numEntities, trainer, epochs)
        embeddingTrainer.training()
        val firstLoss = embeddingTrainer.lossList[0]
        val lastLoss = embeddingTrainer.lossList[epochs - 1]
        assertTrue(lastLoss < firstLoss, "Training should reduce loss: first=$firstLoss, last=$lastLoss")
        embeddingTrainer.close()
        trainer.close()
        model.close()
        triples.close()
    }

    private fun disableGradientChecks(trainer: ai.djl.training.Trainer) {
        runCatching {
            val method = trainer.javaClass.getMethod("setCheckGradients", Boolean::class.javaPrimitiveType)
            method.invoke(trainer, false)
        }.onFailure {
            // Method may not exist in all DJL versions; safe to ignore.
        }
    }
}
