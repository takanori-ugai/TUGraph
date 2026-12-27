package jp.live.ugai.tugraph

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.modality.Classifications
import ai.djl.ndarray.NDList
import ai.djl.translate.ArgumentsUtil
import ai.djl.translate.Batchifier
import ai.djl.translate.TranslateException
import ai.djl.translate.Translator
import ai.djl.translate.TranslatorContext
import java.io.IOException

open class FillMaskTranslator2(
    private val tokenizer: HuggingFaceTokenizer,
    private val maskToken: String,
    private val topK: Int,
    private val batchifier: Batchifier?,
) : Translator<String, Classifications> {
    private val maskTokenId = tokenizer.encode(maskToken, false, false).ids[0]

    override fun getBatchifier(): Batchifier? = batchifier

    @Throws(TranslateException::class)
    override fun processInput(
        ctx: TranslatorContext,
        input: String,
    ): NDList {
        val encoding = tokenizer.encode(input)
        ctx.setAttachment("maskIndex", getMaskIndex(encoding.ids, maskToken, maskTokenId))
        return encoding.toNDList(ctx.ndManager, false, false)
    }

    override fun processOutput(
        ctx: TranslatorContext,
        list: NDList,
    ): Classifications {
        val maskIndex = ctx.getAttachment("maskIndex") as Int
        println("TopK::: $topK")
        return toClassifications(tokenizer, list, maskIndex, topK)
    }

    companion object {
        @JvmStatic
        @Throws(TranslateException::class)
        fun getMaskIndex(
            indices: LongArray,
            maskToken: String,
            maskTokenId: Long,
        ): Int {
            var maskIndex = -1
            for ((index, id) in indices.withIndex()) {
                if (id == maskTokenId) {
                    if (maskIndex != -1) throw TranslateException("Only one mask supported.")
                    maskIndex = index
                }
            }
            if (maskIndex == -1) throw TranslateException("Mask token $maskToken not found.")
            return maskIndex
        }

        @JvmStatic
        fun toClassifications(
            tokenizer: HuggingFaceTokenizer,
            output: NDList,
            maskIndex: Int,
            topK: Int,
        ): Classifications =
            output[0].get(maskIndex.toLong()).use { logits ->
                logits.softmax(0).use { probabilities ->
                    require(topK > 0 && topK <= probabilities.size()) { "topK must be between 1 and vocabulary size" }
                    probabilities.argSort(0, false).use { sorted ->
                        val classes = ArrayList<String>(topK)
                        val scores = ArrayList<Double>(topK)
                        repeat(topK) { index ->
                            val classId = sorted.getLong(index.toLong())
                            classes.add(tokenizer.decode(longArrayOf(classId), false).trim { it <= ' ' })
                            scores.add(probabilities.getFloat(classId).toDouble())
                        }
                        Classifications(classes, scores)
                    }
                }
            }

        /** Creates a builder for a fill-mask translator. */
        @JvmStatic
        fun builder(tokenizer: HuggingFaceTokenizer): Builder = Builder(tokenizer)

        /** Creates a builder configured with the model arguments. */
        @JvmStatic
        fun builder(
            tokenizer: HuggingFaceTokenizer,
            arguments: Map<String, *>,
        ): Builder = builder(tokenizer).also { it.configure(arguments) }
    }

    class Builder internal constructor(
        private val tokenizer: HuggingFaceTokenizer,
    ) {
        private var maskedToken = "[MASK]"
        private var topK = 5
        private var batchifier: Batchifier? = Batchifier.STACK

        fun optMaskToken(maskedToken: String): Builder = apply { this.maskedToken = maskedToken }

        fun optTopK(topK: Int): Builder = apply { this.topK = topK }

        fun optBatchifier(batchifier: Batchifier?): Builder = apply { this.batchifier = batchifier }

        fun configure(arguments: Map<String, *>) {
            optMaskToken(ArgumentsUtil.stringValue(arguments, "maskToken", "[MASK]"))
            optTopK(ArgumentsUtil.intValue(arguments, "topK", 5))
            optBatchifier(Batchifier.fromString(ArgumentsUtil.stringValue(arguments, "batchifier", "stack")))
        }

        @Throws(IOException::class)
        fun build(): FillMaskTranslator2 = FillMaskTranslator2(tokenizer, maskedToken, topK, batchifier)
    }
}
