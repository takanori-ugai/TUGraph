package jp.live.ugai.tugraph

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.modality.Classifications
import ai.djl.ndarray.NDList
import ai.djl.translate.Batchifier
import ai.djl.translate.NoBatchifyTranslator
import ai.djl.translate.TranslateException
import ai.djl.translate.TranslatorContext

/** Translates a batch of inputs for a Hugging Face fill-mask model. */
open class FillMaskBatchTranslator2 internal constructor(
    private val tokenizer: HuggingFaceTokenizer,
    private val maskToken: String,
    private val topK: Int,
    private val batchifier: Batchifier,
) : NoBatchifyTranslator<Array<String>, Array<Classifications>> {
    private val maskTokenId = tokenizer.encode(maskToken, false, false).ids[0]

    @Throws(TranslateException::class)
    override fun processInput(
        ctx: TranslatorContext,
        inputs: Array<String>,
    ): NDList {
        val encodings = tokenizer.batchEncode(inputs)
        val maskIndices = IntArray(encodings.size)
        ctx.setAttachment("maskIndices", maskIndices)
        val batch =
            Array(encodings.size) { index ->
                val encoding = encodings[index]
                maskIndices[index] = FillMaskTranslator2.getMaskIndex(encoding.ids, maskToken, maskTokenId)
                encoding.toNDList(ctx.ndManager, false, false)
            }
        return batchifier.batchify(batch)
    }

    override fun processOutput(
        ctx: TranslatorContext,
        list: NDList,
    ): Array<Classifications> {
        val batch = batchifier.unbatchify(list)
        val maskIndices = ctx.getAttachment("maskIndices") as IntArray
        return Array(maskIndices.size) { index ->
            FillMaskTranslator2.toClassifications(tokenizer, batch[index], maskIndices[index], topK)
        }
    }
}
