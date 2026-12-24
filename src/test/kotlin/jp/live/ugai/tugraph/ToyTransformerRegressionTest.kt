package jp.live.ugai.tugraph

import org.junit.jupiter.api.Test

class ToyTransformerRegressionTest {
    @Test
    fun regression() {
        trainToyTransformer(1)
    }

    @Test
    fun paddingDoesNotChangePrediction() {
        ai.djl.ndarray.NDManager.newBaseManager().use { manager ->
            val vocab =
                ai.djl.modality.nlp.DefaultVocabulary
                    .builder()
                    .add(listOf("a", "b", "<PAD>"))
                    .optUnknownToken()
                    .build()
            val padding = vocab.getIndex("<PAD>").toInt()
            val a = vocab.getIndex("a").toInt()
            val b = vocab.getIndex("b").toInt()
            val block = ToySentenceClassifier(vocab, padding, 0f)
            block.initialize(
                manager,
                ai.djl.ndarray.types.DataType.FLOAT32,
                ai.djl.ndarray.types
                    .Shape(1, 2),
            )
            val store = ai.djl.training.ParameterStore(manager, false)
            val short =
                manager.create(
                    intArrayOf(a, b),
                    ai.djl.ndarray.types
                        .Shape(1, 2),
                )
            val long =
                manager.create(
                    intArrayOf(a, b, padding, padding),
                    ai.djl.ndarray.types
                        .Shape(1, 4),
                )
            for (training in listOf(false, true)) {
                val expected = block.forward(store, ai.djl.ndarray.NDList(short), training).singletonOrThrow().toFloatArray()
                val actual = block.forward(store, ai.djl.ndarray.NDList(long), training).singletonOrThrow().toFloatArray()
                org.junit.jupiter.api.Assertions
                    .assertArrayEquals(expected, actual, 1e-5f)
            }
        }
    }
}
