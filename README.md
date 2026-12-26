# TUGraph

A Kotlin/JVM playground for knowledge graph embeddings and deep learning experiments using [Deep Java Library (DJL)](https://djl.ai/) with the PyTorch engine. Train entity and relation embeddings, score triples, and evaluate head and tail link prediction using the included datasets.

## Models and examples

The following runnable examples are in the `jp.live.ugai.tugraph` package.

| Model | Scoring method | Main class |
| --- | --- | --- |
| TransE | Translation distance | `Test6Kt` (default), `TestTransEKt` (TSV dataset) |
| TransR | Translation in relation-specific spaces | `TestTransRKt` |
| ComplEx | Complex-valued similarity | `TestComplExKt` |
| DistMult | Bilinear similarity | `TestDistMultKt` |
| RotatE | Complex-valued rotation distance | `TestRotatEKt` |
| QuatE | Quaternion-valued similarity | `TestQuatEKt` |
| HyperComplEx | Hyperbolic, complex and Euclidean scores combined with relation-specific attention | `TestHyperComplExKt` |
| QuatE with Matryoshka training | Nested quaternion embedding dimensions | `TestMatryoshkaKt` |
| RotatE with Matryoshka training | Nested complex embedding dimensions | `TestMatryoshkaRotatEKt` |

Additional deep learning examples include `TestTransformerKt`, `TransformerEncoderExample`, `EmbeddingExample`, `BertExampleKt`, `BertExample2Kt` and `BertQaInference`. Examples that load pretrained models may download model files on first use.

## Requirements

- JDK 17 or later (the Kotlin and Java sources target JVM 17).
- Gradle 9.9.4, provided through the Gradle wrapper.
- Kotlin 2.5.0 and DJL 0.41.0, managed by Gradle.

The [Gradle build](build.gradle.kts) currently declares the PyTorch engine, PyTorch JNI `2.7.1-0.41.0` and the Linux x86-64 PyTorch native runtime `2.5.1` for CUDA 12.4. Running the GPU examples requires a compatible NVIDIA GPU and driver. Other platforms or CPU-only setups may require changing the native runtime dependency.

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

The optional Python entry point implements the two-stage Knowledge Graph as
Prompt method from [Tang et al.](https://doi.org/10.1016/j.is.2026.102701).
It uses PyTorch and Hugging Face Transformers for layerwise access to a frozen
Llama decoder. The Kotlin/Gradle examples use their existing dependencies.

Use Python 3.10–3.13 and install `kgap/requirements.txt` in a virtual
environment with a PyTorch build appropriate for your device. The three split
files use TUGraph's whitespace-separated `head relation tail` format with
zero-based IDs and an optional count header. The two description dictionaries
use UTF-8 `ID<TAB>text`. Each entity description also serves as its output
label and must be distinct after tokenization.

```bash
python -m kgap.train \
  --train train.tsv --valid valid.tsv --test test.tsv \
  --entities entities.tsv --relations relations.tsv \
  --encoder bert-base-uncased --llama /path/to/llama-checkpoint \
  --clusters 2 --output build/kgap/model.pt
```

The first stage mean-pools encoder token embeddings and trains the DKGL
relation-aware graph layers on training triples, their inverses, and self-loops.
The default decoder for this stage is ConvE. Select `--scorer transe` to use
the squared-distance score in Eq. (7). The loss combines observed-link
cross-entropy with the detached top-1% soft target at temperature 1.5, using
equal weights. The second stage holds the learned graph embeddings and Llama
parameters fixed while training a separate two-layer projector whose outputs
supply the prefix positions of every decoder layer.

Evaluation scores complete entity strings (including EOS) with teacher-forced
log likelihood. It filters other known answers from all three splits and reports
MRR and Hits@1/3/10 over forward and inverse test queries. The output checkpoint
stores the projector, graph embeddings, dictionaries, and evaluation metrics.
The implementation uses full-neighborhood graph aggregation and enumerates
candidate entity strings for evaluation, so large graphs and decoder checkpoints
can require substantial compute and memory.

## License

[Apache License 2.0](LICENSE).
