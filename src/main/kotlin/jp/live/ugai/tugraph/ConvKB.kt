package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.nn.Activation
import ai.djl.nn.convolutional.Conv2d
import ai.djl.nn.core.Linear
import ai.djl.training.ParameterStore

/** ConvKB applies learned filters to the head, relation and tail at each embedding dimension. */
class ConvKB(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    private val filters: Long = 16,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = true) {
    init {
        require(filters > 0)
    }

    private val kernel = weight("kernel", filters, 1, 1, 3)
    private val outputWeights = weight("outputWeights", 1, filters * dimension)

    override fun score(
        parameterStore: ParameterStore,
        training: Boolean,
        head: NDArray,
        relation: NDArray,
        tail: NDArray,
        headIds: NDArray,
        relationIds: NDArray,
        tailIds: NDArray,
    ): NDArray {
        val batch = head.shape[0]
        val triples =
            head
                .expandDims(2)
                .concat(relation.expandDims(2), 2)
                .concat(tail.expandDims(2), 2)
                .expandDims(1)
        val kernelWeights = parameterStore.getValue(kernel, head.device, training)
        val weights = parameterStore.getValue(outputWeights, head.device, training)
        val features = Activation.relu(Conv2d.conv2d(triples, kernelWeights).singletonOrThrow())
        return Linear.linear(features.reshape(batch, filters * dimension), weights).singletonOrThrow().reshape(batch)
    }
}
