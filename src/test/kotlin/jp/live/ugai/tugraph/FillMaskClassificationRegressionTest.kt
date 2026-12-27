package jp.live.ugai.tugraph

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.modality.Classifications
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.translate.Batchifier
import ai.djl.translate.TranslateException
import ai.djl.translate.TranslatorContext
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import java.nio.file.Files

class FillMaskClassificationRegressionTest {
    @Test
    fun regression() =
        withTokenizer { tokenizer ->
            NDManager.newBaseManager().use { manager ->
                val output = NDList(manager.create(floatArrayOf(1f, 3f, 2f), Shape(1, 3)))
                val result = FillMaskTranslator2.toClassifications(tokenizer, output, 0, 3)
                val expected = listOf(1L, 2L, 0L).map { tokenizer.decode(longArrayOf(it), false).trim() }
                assertEquals(expected, result.topK<Classifications.Classification>(3).map { it.className })
                assertThrows<IllegalArgumentException> { FillMaskTranslator2.toClassifications(tokenizer, output, 0, 4) }
                assertThrows<IllegalArgumentException> { FillMaskTranslator2.toClassifications(tokenizer, output, 0, 0) }
            }
        }

    @Test
    fun translatesSingleAndBatchedMasksAtTheirOwnPositions() =
        withTokenizer { tokenizer ->
            NDManager.newBaseManager().use { manager ->
                MaskContext(manager).use { ctx ->
                    val single = FillMaskTranslator2.builder(tokenizer, mapOf("topK" to 1)).build()
                    assertEquals(Batchifier.STACK, single.batchifier)
                    single.processInput(ctx, "a [MASK]").use {
                        assertArrayEquals(longArrayOf(1, 3), it[0].toLongArray())
                    }
                    val logits = floatArrayOf(0f, 5f, 0f, 0f, 0f, 0f, 5f, 0f)
                    NDList(manager.create(logits, Shape(2, 4))).use {
                        assertEquals("b", single.processOutput(ctx, it).best<Classifications.Classification>().className)
                    }
                    val custom =
                        FillMaskTranslator2
                            .builder(tokenizer)
                            .optMaskToken("[MASK]")
                            .optTopK(1)
                            .optBatchifier(null)
                            .build()
                    assertNull(custom.batchifier)
                    assertThrows<TranslateException> { custom.processInput(ctx, "a b") }
                    assertThrows<TranslateException> { custom.processInput(ctx, "[MASK] [MASK]") }

                    val batch = FillMaskBatchTranslator2(tokenizer, "[MASK]", 1, Batchifier.STACK)
                    batch.processInput(ctx, arrayOf("a [MASK]", "[MASK] a")).use {
                        assertArrayEquals(longArrayOf(1, 3, 3, 1), it[0].toLongArray())
                    }
                    NDList(manager.create(logits + logits, Shape(2, 2, 4))).use {
                        val classes = batch.processOutput(ctx, it).map { row -> row.best<Classifications.Classification>().className }
                        assertEquals(listOf("b", "a"), classes)
                    }
                }
            }
        }

    private class MaskContext(
        private val manager: NDManager,
    ) : TranslatorContext {
        private val attachments = mutableMapOf<String, Any>()

        override fun getNDManager(): NDManager = manager

        override fun getPredictorManager(): NDManager = manager

        override fun getModel() = error("No model is required to translate fixture logits")

        override fun getBlock() = error("No block is required to translate fixture logits")

        override fun getMetrics() = error("No metrics are required to translate fixture logits")

        override fun getAttachment(key: String): Any? = attachments[key]

        override fun setAttachment(
            key: String,
            value: Any,
        ) {
            attachments[key] = value
        }

        override fun close() = Unit
    }

    private fun withTokenizer(test: (HuggingFaceTokenizer) -> Unit) {
        val path = Files.createTempFile("tiny-tokenizer", ".json")
        try {
            Files.writeString(
                path,
                """
                {"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":3,"content":"[MASK]","single_word":false,
                    "lstrip":false,"rstrip":false,"normalized":false,"special":true}],
                 "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
                 "post_processor":null,"decoder":{"type":"WordPiece","prefix":"##","cleanup":true},
                 "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
                    "max_input_chars_per_word":100,"vocab":{"[UNK]":0,"a":1,"b":2,"[MASK]":3}}}
                """.trimIndent(),
            )
            HuggingFaceTokenizer.newInstance(path).use(test)
        } finally {
            Files.deleteIfExists(path)
        }
    }
}
