package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runLegacyEmbeddingDemo

fun main() =
    runLegacyEmbeddingDemo("quate-matryoshka") { block, triples ->
        val quate = block as QuatE
        val entities = quate.getEntities()
        val edges = quate.getEdges()
        val width = entities.shape[1]
        val fullDim = width / 4
        triples.input.get("0:${minOf(4, triples.numTriples)}, :").use { batch ->
            for (dim in resolveQuatEComponentDims(MATRYOSHKA_QUATE_DIMS, fullDim, width)) {
                matryoshkaQuatEScore(batch, entities, edges, dim, fullDim).use { score ->
                    println("Matryoshka QuatE score (componentDim=$dim): $score")
                }
            }
        }
    }

/** Marker class for the TestMatryoshka example. */
class TestMatryoshka
