# Implemented knowledge graph models

Use the **Model ID** with `--model` in the common CLI or as `EmbeddingRunOptions.model` in Kotlin. For example, run TransE from the repository root.

```sh
./gradlew run --args="--model transe --epochs 1 --device cpu"
```

See the [CLI and Kotlin API](CLI.md) for options and the [FB15k benchmark](BENCHMARKS.md) for measured results.

## Translation, rotation, and geometric models

| Model | Model ID | How it scores triples |
| --- | --- | --- |
| [TransE](MODEL_PREDICTION.md#transe) | `transe` | Translates the head by the relation vector. |
| TransD | `transd` | Translates entities after dynamic projection. |
| TransH | `transh` | Translates entities on a relation-specific hyperplane. |
| [TransR](MODEL_PREDICTION.md#transr) | `transr` | Translates entities in a relation-specific vector space. |
| [PTransE](MODEL_PREDICTION.md#ptranse-link-prediction) | `ptranse` | Combines translation scores with relation paths. |
| [RotatE](MODEL_PREDICTION.md#rotate-link-prediction) | `rotate` | Rotates the head in complex space. |
| [PairRE](MODEL_PREDICTION.md#pairre) | `pairre` | Scales the head and tail with separate relation vectors. |
| [TripleRE](MODEL_PREDICTION.md#triplere) | `triplere` | Scales the head and tail and adds a relation translation. |
| [LineaRE](MODEL_PREDICTION.md#lineare-link-prediction) | `lineare` | Scores the distance between two relation-specific linear transformations. |
| [BoxE](MODEL_PREDICTION.md#boxe) | `boxe` | Measures how far entity points are from relation boxes. |

## Factorization and vector similarity models

| Model | Model ID | How it scores triples |
| --- | --- | --- |
| [DistMult](MODEL_PREDICTION.md#distmult) | `distmult` | Scores a dimension-wise product of head, relation, and tail vectors. |
| [ComplEx](MODEL_PREDICTION.md#complex) | `complex` | Uses complex-valued products to model asymmetric relations. |
| HolE | `hole` | Uses circular correlation of entity vectors. |
| QuatE | `quate` | Uses quaternion multiplication. |
| HyperComplEx | `hypercomplex` | Combines hyperbolic, complex, and Euclidean scores. |
| [RESCAL](MODEL_PREDICTION.md#rescal) | `rescal` | Uses a full bilinear matrix per relation. |
| [TuckER](MODEL_PREDICTION.md#tucker) | `tucker` | Combines embeddings through a shared Tucker core tensor. |
| [CP-N3](MODEL_PREDICTION.md#cp-n3-link-prediction) | `cp-n3` | Uses CP tensor factorization with N3 regularization. |
| [AutoSF](MODEL_PREDICTION.md#autosf) | `autosf` | Combines embedding blocks with a searched scoring function. |
| [CustomizE](MODEL_PREDICTION.md#customize) | `customize` | Uses ComplEx with adaptive embedding dimensions. |
| [AdaE](MODEL_PREDICTION.md#adae) | `adae` | Learns a prefix length for each entity in a shared ComplEx embedding table. |

## Convolution, graph, and language models

| Model | Model ID | How it scores triples |
| --- | --- | --- |
| ConvE | `conve` | Applies 2D convolution to the head and relation embeddings. |
| ConvKB | `convkb` | Applies convolution across all three embeddings. |
| [CompGCN](MODEL_PREDICTION.md#compgcn) | `compgcn` | Uses relation-aware graph convolution and a link prediction decoder. |
| [HittER](MODEL_PREDICTION.md#hitter) | `hitter` | Encodes entity–relation context and graph neighborhoods with hierarchical Transformers. |
| [KGaP](MODEL_PREDICTION.md#kgap) | `kgap` | Scores candidates with a language model conditioned on graph embeddings. |

## Embedding size and Matryoshka variants

| Variant | Model ID | Embedding configuration |
| --- | --- | --- |
| DistMult-128 | `distmult-128` | Fixed width of 128 dimensions. |
| [DistMult Matryoshka](MODEL_PREDICTION.md#distmult-with-matryoshka-training) | `distmult-matryoshka` | Nested 16, 32, 64, and 128 dimensions. |
| [RotatE Matryoshka](MODEL_PREDICTION.md#rotate-with-matryoshka-training) | `rotate-matryoshka` | Nested complex coordinates. |
| QuatE Matryoshka | `quate-matryoshka` | Nested quaternion coordinates. |

[XKE-TRUE](XKE.md#xke-true-explanations) and [XKE-PRED](XKE.md#xke-pred-explanations) provide separate commands for explaining model predictions.
