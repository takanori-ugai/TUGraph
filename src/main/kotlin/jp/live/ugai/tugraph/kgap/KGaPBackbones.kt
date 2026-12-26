package jp.live.ugai.tugraph.kgap

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import com.google.gson.JsonObject
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.pow
import kotlin.math.sqrt

private fun JsonObject.long(name: String): Long = get(name).asLong

private fun JsonObject.decimal(name: String): Double = get(name).asDouble

private fun KGaPWeights.linear(
    input: NDArray,
    name: String,
    bias: Boolean = false,
): NDArray {
    val output = input.matMul(this["$name.weight"].transpose())
    return if (bias) output.add(this["$name.bias"]) else output
}

private fun NDArray.embed(ids: NDArray): NDArray = get(ids.reshape(-1)).reshape(*ids.shape.shape, shape[1])

private fun NDArray.heads(
    count: Long,
    width: Long,
): NDArray = reshape(shape[0], shape[1], count, width).swapAxes(1, 2)

private fun attention(
    q: NDArray,
    k: NDArray,
    v: NDArray,
    mask: NDArray,
): NDArray {
    val scores = q.matMul(k.swapAxes(2, 3)).div(sqrt(q.shape[3].toDouble())).add(mask)
    return scores
        .softmax(3)
        .matMul(v)
        .swapAxes(1, 2)
        .reshape(q.shape[0], q.shape[2], q.shape[1] * q.shape[3])
}

internal class KGaPBert(
    manager: NDManager,
    directory: Path,
) {
    private val config = kgapJson(directory.resolve("config.json"))
    private val layers = config.long("num_hidden_layers").toInt()
    private val heads = config.long("num_attention_heads")
    private val headWidth = config.long("hidden_size") / heads
    private val epsilon = config.decimal("layer_norm_eps")

    init {
        require(
            config.get("model_type").asString == "bert" &&
                config.get("hidden_act").asString == "gelu" &&
                (config.get("position_embedding_type")?.asString ?: "absolute") == "absolute",
        ) {
            "Expected a BERT checkpoint with GELU and absolute positions."
        }
    }

    private val weights = KGaPWeights(manager, directory)

    private fun normalize(
        input: NDArray,
        name: String,
    ): NDArray {
        val centered = input.sub(input.mean(intArrayOf(2), true))
        return centered
            .div(
                centered
                    .square()
                    .mean(intArrayOf(2), true)
                    .add(epsilon)
                    .sqrt(),
            ).mul(weights["$name.weight"])
            .add(weights["$name.bias"])
    }

    fun encode(
        scope: NDManager,
        ids: NDArray,
        mask: NDArray,
    ): NDArray {
        weights.useIn(scope)
        val width = ids.shape[1]
        require(width <= config.long("max_position_embeddings")) { "BERT input exceeds its position embeddings." }
        val positions = scope.arange(0, width.toInt(), 1, DataType.INT64)
        val words = weights["embeddings.word_embeddings.weight"].embed(ids)
        val types = weights["embeddings.token_type_embeddings.weight"].get("0")
        var states =
            normalize(
                words.add(weights["embeddings.position_embeddings.weight"].embed(positions)).add(types),
                "embeddings.LayerNorm",
            )
        val padding =
            mask
                .toType(DataType.FLOAT32, false)
                .sub(1)
                .mul(1e9)
                .reshape(ids.shape[0], 1, 1, width)
        repeat(layers) { index ->
            val layer = "encoder.layer.$index"
            val q = weights.linear(states, "$layer.attention.self.query", true).heads(heads, headWidth)
            val k = weights.linear(states, "$layer.attention.self.key", true).heads(heads, headWidth)
            val v = weights.linear(states, "$layer.attention.self.value", true).heads(heads, headWidth)
            val attended = weights.linear(attention(q, k, v, padding), "$layer.attention.output.dense", true)
            states = normalize(states.add(attended), "$layer.attention.output.LayerNorm")
            val intermediate = weights.linear(states, "$layer.intermediate.dense", true)
            val gelu = intermediate.mul(0.5).mul(intermediate.div(sqrt(2.0)).erf().add(1))
            states = normalize(states.add(weights.linear(gelu, "$layer.output.dense", true)), "$layer.output.LayerNorm")
        }
        val poolingMask = mask.toType(DataType.FLOAT32, false).expandDims(2)
        return states.mul(poolingMask).sum(intArrayOf(1)).div(poolingMask.sum(intArrayOf(1)).maximum(1))
    }
}

internal class KGaPLlama(
    manager: NDManager,
    directory: Path,
) {
    private val config = kgapJson(directory.resolve("config.json"))
    val layers = config.long("num_hidden_layers")
    val hidden = config.long("hidden_size")
    private val heads = config.long("num_attention_heads")
    private val kvHeads = config.get("num_key_value_heads")?.asLong ?: heads
    private val headWidth = config.get("head_dim")?.asLong ?: hidden / heads
    private val epsilon = config.decimal("rms_norm_eps")
    private val theta = config.get("rope_theta")?.asDouble ?: 10000.0
    private val scaling = config.get("rope_scaling")?.takeUnless { it.isJsonNull }?.asJsonObject

    init {
        require(config.get("model_type").asString == "llama" && config.get("hidden_act").asString == "silu") {
            "Expected a Llama checkpoint with SiLU."
        }
        require(scaling == null || scaling.get("rope_type")?.asString == "llama3") { "Unsupported Llama RoPE scaling." }
        require(heads % kvHeads == 0L && headWidth % 2 == 0L) { "Invalid Llama attention dimensions." }
    }

    private val weights = KGaPWeights(manager, directory)

    private val tokenizerConfig =
        directory
            .resolve("tokenizer_config.json")
            .takeIf(Files::exists)
            ?.let(::kgapJson)

    fun tokenId(
        tokenizer: HuggingFaceTokenizer,
        name: String,
    ): Long? {
        val token = tokenizerConfig?.get("${name}_token")?.takeUnless { it.isJsonNull }
        if (token != null) {
            val content = if (token.isJsonObject) token.asJsonObject.get("content").asString else token.asString
            return tokenizer.encode(content, false, false).ids.single()
        }
        return config
            .get("${name}_token_id")
            ?.takeUnless { it.isJsonNull }
            ?.let { if (it.isJsonArray) it.asJsonArray[0].asLong else it.asLong }
    }

    private fun normalize(
        input: NDArray,
        name: String,
    ): NDArray =
        input
            .div(
                input
                    .square()
                    .mean(intArrayOf(2), true)
                    .add(epsilon)
                    .sqrt(),
            ).mul(weights["$name.weight"])

    private fun frequency(index: Int): Float {
        val base = 1 / theta.pow(2.0 * index / headWidth)
        val options = scaling ?: return base.toFloat()
        val oldLength = options.decimal("original_max_position_embeddings")
        val low = options.decimal("low_freq_factor")
        val high = options.decimal("high_freq_factor")
        val factor = options.decimal("factor")
        val wavelength = 2 * Math.PI / base
        val blend = ((oldLength / wavelength - low) / (high - low)).coerceIn(0.0, 1.0)
        return (base * (blend + (1 - blend) / factor)).toFloat()
    }

    private fun rotate(
        input: NDArray,
        cos: NDArray,
        sin: NDArray,
    ): NDArray {
        val half = headWidth / 2
        val rotated = input.get(":, :, :, $half:").neg().concat(input.get(":, :, :, :$half"), 3)
        return input.mul(cos).add(rotated.mul(sin))
    }

    private fun feedForward(
        text: NDArray,
        layer: String,
        bias: Boolean,
    ): NDArray {
        val normalized = normalize(text, "$layer.post_attention_layernorm")
        val gate = weights.linear(normalized, "$layer.mlp.gate_proj", bias)
        val up = weights.linear(normalized, "$layer.mlp.up_proj", bias)
        return text.add(weights.linear(gate.mul(Activation.sigmoid(gate)).mul(up), "$layer.mlp.down_proj", bias))
    }

    private fun outputLogits(text: NDArray): NDArray {
        val output = weights.optional("lm_head.weight") ?: weights["model.embed_tokens.weight"]
        return normalize(text, "model.norm").matMul(output.transpose())
    }

    fun logits(
        scope: NDManager,
        ids: NDArray,
        mask: NDArray,
        prefix: NDArray,
        capture: ((NDArray, NDArray) -> Unit)? = null,
    ): NDArray {
        weights.useIn(scope)
        val length = prefix.shape[2]
        val total = Math.toIntExact(length + ids.shape[1])
        require(total <= config.long("max_position_embeddings")) { "Llama input exceeds its context length." }
        val positions = scope.arange(total).reshape(total.toLong(), 1)
        val frequencies = scope.create(FloatArray((headWidth / 2).toInt(), ::frequency))
        val angles = positions.mul(frequencies)
        val rope = angles.concat(angles, 1)
        val cos = rope.cos()
        val sin = rope.sin()
        val causal = positions.lt(positions.transpose()).toType(DataType.FLOAT32, false).mul(-1e9)
        val fullMask = scope.ones(Shape(ids.shape[0], length), DataType.INT64).concat(mask, 1)
        val padding =
            fullMask
                .toType(DataType.FLOAT32, false)
                .sub(1)
                .mul(1e9)
                .reshape(ids.shape[0], 1, 1, total.toLong())
        val attentionMask = causal.add(padding)
        val attentionBias = config.get("attention_bias")?.asBoolean ?: false
        val mlpBias = config.get("mlp_bias")?.asBoolean ?: false
        var text = weights["model.embed_tokens.weight"].embed(ids)
        repeat(layers.toInt()) { index ->
            val layer = "model.layers.$index"
            val states = prefix.get(":, $index, :, :").concat(text, 1)
            val input = normalize(states, "$layer.input_layernorm")
            val q = rotate(weights.linear(input, "$layer.self_attn.q_proj", attentionBias).heads(heads, headWidth), cos, sin)
            val k = rotate(weights.linear(input, "$layer.self_attn.k_proj", attentionBias).heads(kvHeads, headWidth), cos, sin)
            val v = weights.linear(input, "$layer.self_attn.v_proj", attentionBias).heads(kvHeads, headWidth)
            val groupedKeys = k.repeat(1, heads / kvHeads)
            val groupedValues = v.repeat(1, heads / kvHeads)
            val attended =
                states
                    .add(weights.linear(attention(q, groupedKeys, groupedValues, attentionMask), "$layer.self_attn.o_proj", attentionBias))
            val textStates = attended.get(":, $length:, :")
            text = feedForward(textStates, layer, mlpBias)
            capture?.invoke(k, v)
        }
        return outputLogits(if (capture == null) text else text.get(":, ${ids.shape[1] - 1}:, :"))
    }

    data class QueryCache(
        val length: Long,
        val keys: List<NDArray>,
        val values: List<NDArray>,
        val firstTokenLogProbabilities: NDArray,
        val remainingTokens: Long,
    )

    fun prefill(
        owner: NDManager,
        ids: LongArray,
        prefix: NDArray,
    ): QueryCache =
        owner.newSubManager().use { scope ->
            val keys = mutableListOf<NDArray>()
            val values = mutableListOf<NDArray>()
            val shape = Shape(1, ids.size.toLong())
            val first =
                logits(scope, scope.create(ids, shape), scope.ones(shape, DataType.INT64), prefix) { key, value ->
                    keys.add(key.repeat(1, heads / kvHeads).also { it.attach(owner) })
                    values.add(value.repeat(1, heads / kvHeads).also { it.attach(owner) })
                }.reshape(-1).logSoftmax(0).also { it.attach(owner) }
            val length = prefix.shape[2] + ids.size
            QueryCache(length, keys, values, first, config.long("max_position_embeddings") - length)
        }

    fun suffixLogits(
        scope: NDManager,
        ids: NDArray,
        cache: QueryCache,
    ): NDArray {
        weights.useIn(scope)
        val batch = ids.shape[0]
        val width = ids.shape[1]
        val total = cache.length + width
        require(width < cache.remainingTokens) { "Llama input exceeds its context length." }
        val positions = scope.arange(total.toInt()).reshape(total, 1)
        val suffixPositions = positions.get("${cache.length}:, :")
        val frequencies = scope.create(FloatArray((headWidth / 2).toInt(), ::frequency))
        val angles = suffixPositions.mul(frequencies)
        val rope = angles.concat(angles, 1)
        val cos = rope.cos()
        val sin = rope.sin()
        val mask = suffixPositions.lt(positions.transpose()).toType(DataType.FLOAT32, false).mul(-1e9)
        val attentionBias = config.get("attention_bias")?.asBoolean ?: false
        val mlpBias = config.get("mlp_bias")?.asBoolean ?: false
        var text = weights["model.embed_tokens.weight"].embed(ids)
        repeat(layers.toInt()) { index ->
            val layer = "model.layers.$index"
            val input = normalize(text, "$layer.input_layernorm")
            val q = rotate(weights.linear(input, "$layer.self_attn.q_proj", attentionBias).heads(heads, headWidth), cos, sin)
            val k = rotate(weights.linear(input, "$layer.self_attn.k_proj", attentionBias).heads(kvHeads, headWidth), cos, sin)
            val v = weights.linear(input, "$layer.self_attn.v_proj", attentionBias).heads(kvHeads, headWidth)
            // Normalize jointly over both segments while keeping the shared prefix KV unbatched.
            val prefixQueries = q.swapAxes(0, 1).reshape(heads, batch * width, headWidth)
            val prefixScores =
                prefixQueries
                    .matMul(cache.keys[index].reshape(heads, cache.length, headWidth).swapAxes(1, 2))
                    .reshape(heads, batch, width, cache.length)
                    .swapAxes(0, 1)
            val suffixScores = q.matMul(k.repeat(1, heads / kvHeads).swapAxes(2, 3))
            val probabilities =
                prefixScores
                    .concat(suffixScores, 3)
                    .div(sqrt(headWidth.toDouble()))
                    .add(mask)
                    .softmax(3)
            val prefixProbabilities =
                probabilities.get(":, :, :, 0:${cache.length}").swapAxes(0, 1).reshape(heads, batch * width, cache.length)
            val prefixAttention =
                prefixProbabilities
                    .matMul(cache.values[index].reshape(heads, cache.length, headWidth))
                    .reshape(heads, batch, width, headWidth)
                    .swapAxes(0, 1)
            val suffixAttention = probabilities.get(":, :, :, ${cache.length}:").matMul(v.repeat(1, heads / kvHeads))
            val combined = prefixAttention.add(suffixAttention).swapAxes(1, 2).reshape(batch, width, heads * headWidth)
            val attended = text.add(weights.linear(combined, "$layer.self_attn.o_proj", attentionBias))
            text = feedForward(attended, layer, mlpBias)
        }
        return outputLogits(text)
    }
}
