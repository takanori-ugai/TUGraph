package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.modality.nlp.DefaultVocabulary
import ai.djl.modality.nlp.embedding.TrainableWordEmbedding
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.LambdaBlock
import ai.djl.nn.SequentialBlock
import ai.djl.nn.core.Linear
import ai.djl.nn.transformer.TransformerEncoderBlock
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.EasyTrain
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.evaluator.Accuracy
import ai.djl.training.listener.TrainingListener
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Adam
import ai.djl.training.tracker.Tracker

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
            model.block =
                SequentialBlock()
                    .add(TrainableWordEmbedding(vocab, EMBEDDING_SIZE))
                    .add(TransformerEncoderBlock(EMBEDDING_SIZE, 2, 128, 0.1f, Activation::relu))
                    .add(LambdaBlock.singleton { it.mean(intArrayOf(1)) })
                    .add(Linear.builder().setUnits(2).build())
            val config =
                DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
                    .addEvaluator(Accuracy())
                    .optOptimizer(Adam.builder().optLearningRateTracker(Tracker.fixed(0.001f)).build())
                    .addTrainingListeners(*TrainingListener.Defaults.logging())
            model.newTrainer(config).use { trainer ->
                trainer.initialize(Shape(3, seqLen.toLong()))
                EasyTrain.fit(trainer, epochs, dataset, dataset)
            }
        }
    }
}
