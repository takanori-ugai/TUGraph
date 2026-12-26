package jp.live.ugai.tugraph

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.modality.Classifications
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import java.nio.file.Files

class FillMaskClassificationRegressionTest {
    @Test
    fun regression() {
        val path = Files.createTempFile("tiny-tokenizer", ".json")
        try {
            Files.writeString(
                path,
                """
                {"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
                 "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
                 "post_processor":null,"decoder":{"type":"WordPiece","prefix":"##","cleanup":true},
                 "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
                    "max_input_chars_per_word":100,"vocab":{"[UNK]":0,"a":1,"##b":2}}}
                """.trimIndent(),
            )
            HuggingFaceTokenizer.newInstance(path).use { tokenizer ->
                NDManager.newBaseManager().use { manager ->
                    val output = NDList(manager.create(floatArrayOf(1f, 3f, 2f), Shape(1, 3)))
                    val result = FillMaskTranslator2.toClassifications(tokenizer, output, 0, 3)
                    val expected = listOf(1L, 2L, 0L).map { tokenizer.decode(longArrayOf(it), false).trim() }
                    assertEquals(expected, result.topK<Classifications.Classification>(3).map { it.className })
                    assertThrows<IllegalArgumentException> {
                        FillMaskTranslator2.toClassifications(tokenizer, output, 0, 4)
                    }
                }
            }
        } finally {
            Files.deleteIfExists(path)
        }
    }
}
