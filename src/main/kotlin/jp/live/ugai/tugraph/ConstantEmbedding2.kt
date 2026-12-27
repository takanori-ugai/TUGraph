package jp.live.ugai.tugraph

import ai.djl.Model
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Parameter
import ai.djl.nn.core.AbstractIndexedEmbedding
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.Initializer
import ai.djl.training.loss.Loss
import ai.djl.util.PairList
import java.io.DataInputStream
import java.io.DataOutputStream
import java.util.Optional

/** An indexed embedding that returns the same value for every input. */
open class ConstantEmbedding2(
    @JvmField protected var embedding: NDArray,
) : AbstractBlock(),
    AbstractIndexedEmbedding<Any> {
    init {
        freezeParameters(true)
    }

    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val input = inputs[0]
        return NDList(repeatEmbedding(input.manager, input.size(), input.shape.addAll(embedding.shape)))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> = arrayOf(inputShapes[0].addAll(embedding.shape))

    override fun saveParameters(os: DataOutputStream) = Unit

    override fun loadParameters(
        manager: NDManager,
        input: DataInputStream,
    ) = Unit

    override fun unembed(index: Long): Optional<Any> = Optional.empty()

    override fun encode(input: Any?): ByteArray = ByteArray(0)

    override fun decode(byteArray: ByteArray): Any? = null

    override fun embed(item: Any?): Long = 0

    override fun embed(
        manager: NDManager,
        items: Array<out Any?>,
    ): NDArray = repeatEmbedding(manager, items.size.toLong(), Shape(items.size.toLong()).addAll(embedding.shape))

    private fun repeatEmbedding(
        manager: NDManager,
        count: Long,
        shape: Shape,
    ): NDArray =
        manager.create(embedding.shape).use { base ->
            embedding.copyTo(base)
            base.reshape(1, embedding.size()).use { row ->
                row.repeat(0, count).use { repeated -> repeated.reshape(shape) }
            }
        }

    override fun hasItem(item: Any?): Boolean = true

    companion object {
        @JvmStatic
        fun main(args: Array<String>) {
            NDManager.newBaseManager().use { manager ->
                println("Heelo")
                val config = DefaultTrainingConfig(Loss.l2Loss()).optInitializer(Initializer.ONES, Parameter.Type.WEIGHT)
                val block = ConstantEmbedding2(manager.create(floatArrayOf(1f, 2f)))
                val shape = Shape(2).addAll(block.embedding.shape)
                block.embed(manager, arrayOf("x", "y")).use { repeated ->
                    repeated.reshape(2, block.embedding.size()).use { println(it) }
                    println(shape)
                    println(repeated)
                }
                Model.newInstance("model").use { model ->
                    model.block = block
                    model.newTrainer(config).use { trainer ->
                        trainer.initialize(Shape(1, 2))
                        val inputManager = trainer.manager
                        println(block.embedding.size())
                        println(block.embed("x"))
                        println(block.embed(arrayOf("x", "y")))
                        trainer.forward(NDList(inputManager.create("x"))).use { println(it.singletonOrThrow()) }
                        trainer.forward(NDList(inputManager.create(intArrayOf(1, 2)))).use { println(it.singletonOrThrow()) }
                    }
                }
            }
        }
    }
}
