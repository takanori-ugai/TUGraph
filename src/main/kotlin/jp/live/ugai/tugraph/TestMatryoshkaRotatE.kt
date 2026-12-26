package jp.live.ugai.tugraph

import jp.live.ugai.tugraph.demo.runLegacyEmbeddingDemo

fun main() =
    runLegacyEmbeddingDemo("rotate-matryoshka") { block, triples ->
        val rotate = block as RotatE
        val entities = rotate.getEntities()
        val edges = rotate.getEdges()
        val dimensions = MATRYOSHKA_ROTATE_DIMS.filter { it in 2..entities.shape[1] && it % 2L == 0L }
        require(dimensions.isNotEmpty()) { "No valid Matryoshka dimensions for RotatE." }
        triples.input.get("0:${minOf(4, triples.numTriples)}, :").use { batch ->
            for (dim in dimensions) {
                rotate.score(batch, entities, edges, dim).use { score ->
                    println("Matryoshka RotatE score (totalDim=$dim): $score")
                }
            }
        }
    }

/** Marker class for the TestMatryoshkaRotatE example. */
class TestMatryoshkaRotatE
