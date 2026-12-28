package jp.live.ugai.tugraph.demo

import jp.live.ugai.tugraph.TripleREVariant

/** Standalone TripleRE settings, with the authors' v1 defaults. */
data class TripleRERunOptions(
    val variant: TripleREVariant = TripleREVariant.V1,
    val projectionOffset: Float = 1f,
    val training: RelationProjectionRunOptions = RelationProjectionRunOptions(learningRate = 0.0005f),
) {
    init {
        require(projectionOffset.isFinite())
    }
}
