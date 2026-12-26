# TUGraph

A Kotlin/JVM playground for knowledge graph embeddings and deep learning experiments using [Deep Java Library (DJL)](https://djl.ai/) with the PyTorch engine. Train entity and relation embeddings, score triples, and evaluate head and tail link prediction using the included datasets.

## Models and examples

The following runnable examples are in the `jp.live.ugai.tugraph` package.

| Model | Scoring method | Main class |
| --- | --- | --- |
| TransE | Translation distance | `Test6Kt` (default), `TestTransEKt` (TSV dataset) |
| TransD | Dynamic relation-space projection and translation distance | `TestTransDKt` |
| TransR | Translation in relation-specific spaces | `TestTransRKt` |
| TransH | Relation-hyperplane translation distance | `TestTransHKt` |
| ComplEx | Complex-valued similarity | `TestComplExKt` |
| HolE | Circular correlation similarity | `TestHolEKt` |
| DistMult | Bilinear similarity | `TestDistMultKt` |
| ConvE | 2D convolution of head and relation embeddings | `TestConvEKt` |
| RotatE | Complex-valued rotation distance | `TestRotatEKt` |
| ConvKB | Convolution across head, relation, and tail embeddings | `TestConvKBKt` |
| QuatE | Quaternion-valued similarity | `TestQuatEKt` |
| HyperComplEx | Hyperbolic, complex and Euclidean scores combined with relation-specific attention | `TestHyperComplExKt` |
| QuatE with Matryoshka training | Nested quaternion embedding dimensions | `TestMatryoshkaKt` |
| RotatE with Matryoshka training | Nested complex embedding dimensions | `TestMatryoshkaRotatEKt` |

Run a listed example with `./gradlew execute -PmainClass=jp.live.ugai.tugraph.<MainClass>`. The triple-scoring demos report head and tail rankings on the training triples.

Additional deep learning examples include `TestTransformerKt`, `TransformerEncoderExample`, `EmbeddingExample`, `BertExampleKt`, `BertExample2Kt` and `BertQaInference`. Examples that load pretrained models may download model files on first use.

## Requirements

- JDK 17 or later (the Kotlin and Java sources target JVM 17).
- Gradle 9.9.4, provided through the Gradle wrapper.
- Kotlin 2.5.0 and DJL 0.41.0, managed by Gradle.

The [Gradle build](build.gradle.kts) uses PyTorch JNI `2.5.1-0.41.0` and the matching Linux x86-64 native runtime `2.5.1`. Gradle selects CUDA 12.4 when NVIDIA GPUs are available and CPU otherwise. Override the selection with `-PpytorchFlavor=cpu` or `-PpytorchFlavor=cu124`. GPU execution requires a compatible NVIDIA driver. Other platforms may require changing the native runtime dependency.

When launching a JAR directly, set `-DPYTORCH_VERSION=2.5.1` and `-DPYTORCH_FLAVOR=cpu` or `-DPYTORCH_FLAVOR=cu124` to match its bundled runtime.

## Quick start

Run these commands from the repository root so that the examples can locate their datasets. On Windows, use `gradlew.bat` in place of `./gradlew`.

Compile the Kotlin sources.

```sh
./gradlew compileKotlin
```

Run the default TransE example using `data/sample.csv`.

```sh
./gradlew run
```

Run another example using the `execute` task and its fully qualified main class.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestComplExKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestMatryoshkaRotatEKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestTransEKt
```

The [test.sh](test.sh) script runs a series of eight embedding model demos.

Run the TransR FB15k link-prediction configuration with three TSV splits sharing the same entity and relation IDs.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestTransRKt --args='train.tsv valid.tsv test.tsv'
```

TransR starts from TransE embeddings selected on the validation split and initializes its relation matrices as identities. It trains for 500 epochs with 50 dimensions, learning rate 0.001, batch size 4,800, L1 distance, margin 1, and Bernoulli corruption. Entity, relation, and projected entity vectors are constrained to the unit L2 ball. Test output includes raw and filtered mean rank and Hits@10, with filtering based on all three splits.

## Data

The embedding models consume triples in `(head, relation, tail)` order, using non-negative integer IDs for entities and relations.

- [data/sample.csv](data/sample.csv) is the headerless CSV dataset used by most model demos. `CsvToNdarray` reads it as an array of shape `(number of triples, 3)`.
- [data/ex/train2id-hrt.txt](data/ex/train2id-hrt.txt) is the dataset used by `TestTransEKt`. `TsvToNdarray` reads whitespace-separated triples in the same order and skips an optional single-integer count header by default.
- `data/ex/` also contains entity and relation ID mappings and the original `train2id.txt`. The `train2id.txt` files use head, tail, relation order and must be reordered before passing them to the triple readers.

Example CSV rows

```csv
2,0,1
2,1,3
0,0,1
```

The demos derive entity and relation counts from the maximum IDs plus one. They train on the selected input dataset and report ranking metrics on those same triples.

## Training and evaluation

- `train/EmbeddingTrainer` handles batched training, negative sampling and periodic loss evaluation. It supports multiple negatives per positive triple, with Bernoulli head/tail corruption for TransE and TransR.
- TransE, TransR, RotatE and QuatE use margin ranking loss. ComplEx and DistMult use logistic loss with L2 regularization and optional self-adversarial negative weighting.
- HyperComplEx combines ranking, cross-space consistency and regularization losses, with adaptive dimension allocation, sharded embedding parameters and mixed-precision support.
- Matryoshka training adds weighted loss terms over nested embedding dimensions for RotatE and QuatE.
- `eval/ResultEval` and its model-specific subclasses compute head and tail `HIT@1`, `HIT@10`, `HIT@100` and mean reciprocal rank (MRR). Candidate scores are computed in batches and entity chunks to limit memory usage. Optional filtered evaluation removes competing known triples from the supplied input list.
- Lower scores are better for TransE, TransR and RotatE. Higher scores are better for ComplEx, DistMult, QuatE and HyperComplEx.

## Configuration

Shared hyperparameters are defined in [`Commons.kt`](src/main/kotlin/jp/live/ugai/tugraph/Commons.kt).

| Setting | Default |
| --- | --- |
| `DIMENSION` | 200 |
| `NEPOCH` | 30 |
| `BATCH_SIZE` | 1000 |
| `LEARNING_RATE` | 0.005 |
| `ADAGRAD_LEARNING_RATE` | 0.1 |
| `NEGATIVE_SAMPLES` | 1 |
| `NEGATIVE_RESAMPLE_CAP` | 10 |
| `SELF_ADVERSARIAL_TEMP` | 0.0 (disabled for ComplEx and DistMult) |
| `EVAL_EVERY` | 5 epochs |
| `RESULT_EVAL_BATCH_SIZE` | 8 |
| `RESULT_EVAL_ENTITY_CHUNK_SIZE` | 8000 |
| `DISTMULT_L2`, `COMPLEX_L2` | 0.0001 |

The same file defines `HYPERCOMPLEX_*` settings for curvature, loss weights, Adam, sharding and mixed precision, as well as `MATRYOSHKA_QUATE_*` and `MATRYOSHKA_ROTATE_*` settings for nested dimensions and their loss weights. Individual examples select the optimizer and configure the DJL training device.

## Repository structure

- [`src/main/kotlin/jp/live/ugai/tugraph/`](src/main/kotlin/jp/live/ugai/tugraph/) contains embedding models, data readers, shared configuration and runnable examples.
  - `train/` contains the trainer, losses, negative sampler and optimizer utilities, including `DenseAdagrad`.
  - `eval/` contains link prediction evaluators.
  - `demo/` contains shared dataset and trainer setup helpers.
- [`src/main/java/`](src/main/java/) contains additional DJL transformer and embedding examples and fill-mask translators.
- [`src/test/kotlin/`](src/test/kotlin/) contains JUnit tests for model scoring, training, evaluation, integration and regressions, including GPU memory usage.
- [`binder/`](binder/) contains Binder environment configuration.

## Build, tests and static analysis

```sh
./gradlew build
./gradlew test
./gradlew detekt
./gradlew ktlintCheck
```

Tests use JUnit Jupiter and Gradle generates a JaCoCo coverage report after the test task. The GPU memory regression test requires CUDA and skips when no GPU is available. Detekt uses [`config/detekt.yml`](config/detekt.yml), and the Gradle `check` task includes ktlint. [GitHub Actions](.github/workflows/main.yml) runs the build on Ubuntu with JDK 17, 21 and 23.

## KGaP

The [KGaP](https://doi.org/10.1016/j.is.2026.102701) example runs graph learning,
layerwise prompt training, and filtered link prediction in Kotlin/DJL.
Place a Hugging Face BERT checkpoint under `backbones/encoder/` and a Llama
checkpoint under `backbones/decoder/`. Each directory needs `config.json`,
`tokenizer.json`, and either `model.safetensors` or the safetensors index
and all of its shards. Include `tokenizer_config.json` when the decoder defines
its special tokens there. The runner loads these files directly.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestKGaP \
  --args="train.tsv valid.tsv test.tsv entities.tsv relations.tsv backbones build/kgap/model.params"
```

The runner supports BERT with absolute position embeddings and GELU, and
Llama with standard or Llama 3 rotary embeddings and SiLU. It loads F32,
F16, and BF16 weights as FP32 tensors. Provision memory for the FP32 decoder
weights and the training activations.

The split format is zero-based `head relation tail`. Both description files
use `ID<TAB>description` with consecutive IDs. Entity descriptions also serve
as the decoder answer labels and must tokenize distinctly. The optional
arguments after the output path are clusters, graph epochs, prompt epochs,
batch size, graph width, prompt length, and scorer (`conve` or `transe`).

DKGL uses training triples, their inverses, and self-loops. Its loss weights
observed links and detached top-1% confidence targets equally. Stage two
updates the prompt projector while holding the graph embeddings and Llama
weights fixed. Evaluation ranks complete dictionary answers by log likelihood
with known positives filtered across all splits and saves the projector and
graph embeddings as a DJL NDList. The default ConvE scorer and full dictionary
evaluation require substantial compute on benchmark-scale graphs.

## CustomizE

The Kotlin/DJL implementation of the [CustomizE ComplEx variant](https://aclanthology.org/2025.coling-main.604.pdf)
uses frequency buckets, straight-through dimension selection, and per-dimension alignment.
It trains the selector and the ComplEx parameters on separate splits of each shuffled training epoch.
The outer update uses the paper's one-step approximation with a central finite difference for the mixed derivative.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestCustomizE \
  --args="train.tsv valid.tsv test.tsv 20 64,128,256,512,768 512"
```

Inputs are zero-based, whitespace-separated `head relation tail` files. The optional arguments are epochs, complex dimensions, and batch size.
The example reports filtered head/tail MRR and Hits@1/3/10, together with a histogram of selected dimensions.
The candidate embedding tables remain dense during optimization. The example uses the repository's DenseAdagrad optimizer.

## License

[Apache License 2.0](LICENSE).
