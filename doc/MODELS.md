# Implemented knowledge graph models

Use the **Model ID** with `--model` in the common CLI or as `EmbeddingRunOptions.model` in Kotlin. For example, run TransE from the repository root.

```sh
./gradlew run --args="--model transe --epochs 1 --device cpu"
```

See the [CLI and Kotlin API](CLI.md) for options and the [FB15k benchmark](BENCHMARKS.md) for measured results.

## Translation, rotation, and geometric models

| Model | Scoring method | Model ID | Fast implementation |
| --- | --- | --- | --- |
| [Fast TransE](MODEL_PREDICTION.md#fast-transe) | L1 translation distance with sparse CPU updates | `transe` | FastTransX |
| [TransD](MODEL_PREDICTION.md#transd) | L1 distance with dynamic relation-space projection | `transd` | FastTransX |
| [TransH](MODEL_PREDICTION.md#transh) | Relation-hyperplane translation distance | `transh` | FastTransX |
| [TransR](MODEL_PREDICTION.md#transr) | Translation in relation-specific spaces | `transr` | FastTransX |
| [PTransE](MODEL_PREDICTION.md#ptranse-link-prediction) | Translation with relation-path composition | `ptranse` | — |
| [RotatE](MODEL_PREDICTION.md#rotate-link-prediction) | Complex-valued rotation distance | `rotate` | — |
| [Fast PairRE](MODEL_PREDICTION.md#pairre) | Paired relation projections with shared batch calculations | `pairre` | Fast PairRE |
| [TripleRE](MODEL_PREDICTION.md#triplere) | Relation projections and translation | `triplere` | Fast TripleRE |
| [Fast LineaRE](MODEL_PREDICTION.md#fast-lineare) | Directional reuse of entity and relation terms | `lineare` | Fast LineaRE |
| [BoxE](MODEL_PREDICTION.md#boxe) | Bumped entity points and head/tail relation boxes | `boxe` | — |

## Factorization and vector similarity models

| Model | Scoring method | Model ID | Fast implementation |
| --- | --- | --- | --- |
| [DistMult](MODEL_PREDICTION.md#distmult) | Bilinear similarity | `distmult` | — |
| [ComplEx](MODEL_PREDICTION.md#complex) | Complex-valued similarity | `complex` | — |
| HolE | Circular correlation similarity | `hole` | — |
| QuatE | Quaternion-valued similarity | `quate` | — |
| HyperComplEx | Hyperbolic, complex and Euclidean scores combined with relation-specific attention | `hypercomplex` | — |
| [Fast RESCAL](MODEL_PREDICTION.md#fast-rescal) | Bilinear scoring with relation-row updates | `rescal` | Fast RESCAL |
| [TuckER](MODEL_PREDICTION.md#tucker) | Tucker decomposition with reciprocal relations and 1-N scoring | `tucker` | Fast TuckER |
| [Fast CP-N3](MODEL_PREDICTION.md#cp-n3-link-prediction) | Canonical decomposition with N3 regularization | `cp-n3` | Fast CP-N3 |
| [AutoSF](MODEL_PREDICTION.md#autosf) | Dataset-specific searched bilinear score | `autosf` | — |
| [CustomizE](MODEL_PREDICTION.md#customize) | ComplEx similarity with adaptive embedding dimensions | `customize` | — |
| [AdaE](MODEL_PREDICTION.md#adae) | ComplEx with learned entity prefix lengths | `adae` | — |

## Convolution, graph, and language models

| Model | Scoring method | Model ID | Fast implementation |
| --- | --- | --- | --- |
| ConvE | 2D convolution of head and relation embeddings | `conve` | — |
| ConvKB | Convolution across head, relation, and tail embeddings | `convkb` | — |
| [CompGCN](MODEL_PREDICTION.md#compgcn) | Compositional graph convolution with a link prediction decoder | `compgcn` | — |
| [HittER](MODEL_PREDICTION.md#hitter) | Hierarchical Transformers over entity–relation pairs and their graph neighborhoods | `hitter` | — |
| [KGaP](MODEL_PREDICTION.md#kgap) | Graph-conditioned language model log likelihood | `kgap` | — |

## Embedding size and Matryoshka variants

| Model | Scoring method | Model ID | Fast implementation |
| --- | --- | --- | --- |
| DistMult (128 dimensions) | Bilinear similarity | `distmult-128` | — |
| [DistMult with Matryoshka training](MODEL_PREDICTION.md#distmult-with-matryoshka-training) | Nested 16-, 32-, 64-, and 128-dimensional embeddings | `distmult-matryoshka` | — |
| [RotatE with Matryoshka training](MODEL_PREDICTION.md#rotate-with-matryoshka-training) | Nested complex embedding dimensions | `rotate-matryoshka` | — |
| QuatE with Matryoshka training | Nested quaternion embedding dimensions | `quate-matryoshka` | — |

[XKE-TRUE](XKE.md#xke-true-explanations) and [XKE-PRED](XKE.md#xke-pred-explanations) explain model predictions.
