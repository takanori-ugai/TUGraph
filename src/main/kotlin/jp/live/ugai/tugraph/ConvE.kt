package jp.live.ugai.tugraph

import ai.djl.ndarray.NDArray
import ai.djl.nn.Activation
import ai.djl.nn.convolutional.Conv2d
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.Dropout
import ai.djl.training.ParameterStore

/** ConvE encodes the head and relation with a two-dimensional convolution. */
class ConvE(
    numEntities: Long,
    numRelations: Long,
    dimension: Long = DIMENSION,
    private val gridHeight: Long = 10,
    private val filters: Long = 16,
    private val dropout: Float = 0.2f,
) : TripleScoringBlock(numEntities, numRelations, dimension, higherIsBetter = true) {
    init {
        require(gridHeight >= 2 && dimension % gridHeight == 0L && dimension / gridHeight >= 3)
        require(filters > 0 && dropout in 0f..<1f)
    }

    private val gridWidth = dimension / gridHeight
    private val kernel = weight("kernel", filters, 1, 3, 3)
    private val projection = weight("projection", dimension, filters * (2 * gridHeight - 2) * (gridWidth - 2))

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
        val headGrid = head.reshape(batch, 1, gridHeight, gridWidth)
        val relationGrid = relation.reshape(batch, 1, gridHeight, gridWidth)
        val grid = headGrid.concat(relationGrid, 2)
        val kernelWeights = parameterStore.getValue(kernel, head.device, training)
        val projectionWeights = parameterStore.getValue(projection, head.device, training)
        val features = Activation.relu(Conv2d.conv2d(grid, kernelWeights).singletonOrThrow())
        val flattened = features.reshape(batch, projectionWeights.shape[1])
        val dropped = Dropout.dropout(flattened, dropout, training).singletonOrThrow()
        val encoded = Activation.relu(Linear.linear(dropped, projectionWeights).singletonOrThrow())
        return encoded.mul(tail).sum(featureAxis)
    }
}
