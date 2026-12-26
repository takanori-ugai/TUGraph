package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.modality.nlp.DefaultVocabulary
import ai.djl.modality.nlp.embedding.TrainableWordEmbedding
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.Dropout
import ai.djl.nn.norm.LayerNorm
import ai.djl.nn.transformer.PointwiseFeedForwardBlock
import ai.djl.nn.transformer.ScaledDotProductAttentionBlock
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.EasyTrain
import ai.djl.training.ParameterStore
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.evaluator.Accuracy
import ai.djl.training.listener.TrainingListener
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Adam
import ai.djl.training.tracker.Tracker
import ai.djl.util.PairList

/** Embedding size used by the toy transformer example. */
const val EMBEDDING_SIZE = 64

/** Output directory for saving the transformer model. */
const val MODEL_DIR = "build/models/transformer"

/** Trains a tiny transformer encoder on tokenized toy sentences. */
fun main() {
    trainToyTransformer(10)
}

internal fun trainToyTransformer(epochs: Int) {
    val sentences =
        listOf(
            "This is a positive sentence.",
            "I love this product.",
            "The movie was great.",
            "I dislike this book.",
            "The restaurant had terrible service.",
            "I'm happy with the results.",
        )
    val tokens = sentences.map { it.lowercase().split(Regex("\\W+")).filter(String::isNotBlank) }
    val vocab =
        DefaultVocabulary
            .builder()
            .add(tokens.flatten() + "<PAD>")
            .optUnknownToken()
            .build()
    val seqLen = tokens.maxOf { it.size }
    val padding = vocab.getIndex("<PAD>").toInt()
    val ids =
        tokens
            .flatMap { sentence ->
                List(seqLen) { i -> sentence.getOrNull(i)?.let { vocab.getIndex(it).toInt() } ?: padding }
            }.toIntArray()

    NDManager.newBaseManager().use { manager ->
        val data = manager.create(ids, Shape(sentences.size.toLong(), seqLen.toLong()))
        val labels = manager.create(longArrayOf(1, 1, 1, 0, 0, 1))
        val dataset =
            ArrayDataset
                .Builder()
                .setData(data)
                .optLabels(labels)
                .setSampling(3, true)
                .build()
        Model.newInstance("transformer").use { model ->
            model.block = ToySentenceClassifier(vocab, padding)
            val config =
                DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
                    .addEvaluator(Accuracy())
                    .optOptimizer(Adam.builder().optLearningRateTracker(Tracker.fixed(0.001f)).build())
                    .addTrainingListeners(*TrainingListener.Defaults.logging())
            model.newTrainer(config).use { trainer ->
                trainer.initialize(Shape(3, seqLen.toLong()))
                println("Toy demonstration: validation metrics use the training samples.")
                EasyTrain.fit(trainer, epochs, dataset, dataset)
            }
        }
    }
}

internal class ToySentenceClassifier(
    vocab: DefaultVocabulary,
    private val padding: Int,
    dropout: Float = 0.1f,
) : AbstractBlock() {
    private val embedding = addChildBlock("embedding", TrainableWordEmbedding(vocab, EMBEDDING_SIZE))
    private val attention =
        addChildBlock(
            "attention",
            ScaledDotProductAttentionBlock
                .builder()
                .setEmbeddingSize(EMBEDDING_SIZE)
                .setHeadCount(2)
                .optAttentionProbsDropoutProb(dropout)
                .build(),
        )
    private val attentionNorm = addChildBlock("attentionNorm", LayerNorm.builder().axis(2).build())
    private val feedForward = addChildBlock("feedForward", PointwiseFeedForwardBlock(listOf(128), EMBEDDING_SIZE, Activation::relu))
    private val outputNorm = addChildBlock("outputNorm", LayerNorm.builder().axis(2).build())
    private val drop = addChildBlock("dropout", Dropout.builder().optRate(dropout).build())
    private val classifier = addChildBlock("classifier", Linear.builder().setUnits(2).build())

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        embedding.initialize(manager, dataType, *inputShapes)
        val embeddedShape = inputShapes[0].addAll(Shape(EMBEDDING_SIZE.toLong()))
        attention.initialize(manager, dataType, embeddedShape)
        attentionNorm.initialize(manager, dataType, embeddedShape)
        feedForward.initialize(manager, dataType, embeddedShape)
        outputNorm.initialize(manager, dataType, embeddedShape)
        drop.initialize(manager, dataType, embeddedShape)
        classifier.initialize(manager, dataType, Shape(inputShapes[0][0], EMBEDDING_SIZE.toLong()))
    }

    override fun getOutputShapes(inputShapes: Array<out Shape>): Array<Shape> = arrayOf(Shape(inputShapes[0][0], 2))

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val ids = inputs.singletonOrThrow()
        val valid = ids.neq(padding)
        val embedded = embedding.forward(parameterStore, inputs, training).singletonOrThrow()
        val attentionMask = valid.expandDims(1).broadcast(Shape(ids.shape[0], ids.shape[1], ids.shape[1]))
        val attended = attention.forward(parameterStore, NDList(embedded, attentionMask), training)
        val attentionResidual = embedded.add(drop.forward(parameterStore, attended, training).singletonOrThrow())
        val normalized = attentionNorm.forward(parameterStore, NDList(attentionResidual), training)
        val fed = feedForward.forward(parameterStore, normalized, training)
        val outputResidual = normalized.singletonOrThrow().add(drop.forward(parameterStore, fed, training).singletonOrThrow())
        val encoded = outputNorm.forward(parameterStore, NDList(outputResidual), training).singletonOrThrow()
        val mask = valid.toType(encoded.dataType, false).expandDims(2)
        val pooled = encoded.mul(mask).sum(intArrayOf(1)).div(mask.sum(intArrayOf(1)).maximum(1))
        return classifier.forward(parameterStore, NDList(pooled), training)
    }
}
