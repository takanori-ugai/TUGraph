package jp.live.ugai.tugraph.eval

import ai.djl.Device
import ai.djl.Model
import ai.djl.inference.Predictor
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.translate.NoopTranslator
import jp.live.ugai.tugraph.TripleIdBounds
import jp.live.ugai.tugraph.tripleIdCapacity
import jp.live.ugai.tugraph.withValidatedTripleIds

/**
 * Predictor for numeric knowledge-graph triples, with the same no-op translation as a standard DJL predictor.
 * [ResultEval] can reuse its host-side range checks for candidate batches built by the evaluator.
 * Regular [predict] calls still use the model's public ID validation.
 */
class TriplePredictor(
    model: Model,
    device: Device = model.ndManager.device,
) : Predictor<NDList, NDList>(model, NoopTranslator(), device, false) {
    internal fun predictValidated(
        input: NDArray,
        bounds: TripleIdBounds,
    ): NDList {
        validateBounds(bounds)
        return withValidatedTripleIds(block, bounds, input) { predict(NDList(input)) }
    }

    internal fun validateBounds(bounds: TripleIdBounds) {
        val capacity = tripleIdCapacity(block) ?: return
        require(bounds.entities <= capacity.entities) { "Entity ID out of range." }
        require(bounds.relations <= capacity.relations) { "Relation ID out of range." }
    }
}
