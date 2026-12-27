package jp.live.ugai.tugraph

import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.SequentialBlock
import ai.djl.nn.core.Linear
import ai.djl.nn.transformer.TransformerEncoderBlock
import ai.djl.training.ParameterStore

object TransformerEncoderExample {
    @JvmStatic
    @Throws(Exception::class)
    fun main(args: Array<String>) {
        val batchSize = 2L
        val sequenceLength = 3L
        val numEmbeddings = 10
        val numHeads = 2
        val hiddenSize = 8
        val shape = Shape(batchSize, sequenceLength, numEmbeddings.toLong())
        NDManager.newBaseManager().use { manager ->
            val input = manager.ones(shape)
            val encoder = TransformerEncoderBlock(numEmbeddings, numHeads, hiddenSize, 0.5f, Activation::relu)
            val linear = Linear.builder().setUnits(2).build()
            val block = SequentialBlock().add(encoder).add(linear)
            block.initialize(manager, DataType.FLOAT32, shape)
            val parameterStore = ParameterStore(manager, false)
            block.forward(parameterStore, NDList(input), false).use { println(it.singletonOrThrow()) }
        }
    }
}
