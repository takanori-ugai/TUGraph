# TUGraph

A Kotlin/JVM playground for knowledge graph embeddings and deep learning experiments using [Deep Java Library (DJL)](https://djl.ai/) with the PyTorch engine. Train entity and relation embeddings, score triples, and evaluate head and tail link prediction using the included datasets.

## Models and examples

Use the model ID with `RunEmbedding --model` on the command line or with `EmbeddingRunOptions.model` in Kotlin.

| Model | Scoring method | Model ID |
| --- | --- | --- |
| [TransE](MODEL_PREDICTION.md#transe) | Translation distance | `transe` |
| TransD | Dynamic relation-space projection and translation distance | `transd` |
| [TransR](MODEL_PREDICTION.md#transr) | Translation in relation-specific spaces | `transr` |
| TransH | Relation-hyperplane translation distance | `transh` |
| [ComplEx](MODEL_PREDICTION.md#complex) | Complex-valued similarity | `complex` |
| HolE | Circular correlation similarity | `hole` |
| [BoxE](MODEL_PREDICTION.md#boxe) | Bumped entity points and head/tail relation boxes | `boxe` |
| [RESCAL](MODEL_PREDICTION.md#rescal) | Shared entities and full bilinear relation matrices | `rescal` |
| [DistMult](MODEL_PREDICTION.md#distmult) | Bilinear similarity | `distmult` |
| DistMult (128 dimensions) | Bilinear similarity | Shared runner | `distmult-128` |
| [DistMult with Matryoshka training](MODEL_PREDICTION.md#distmult-with-matryoshka-training) | Nested 16-, 32-, 64-, and 128-dimensional embeddings | Shared runner | `distmult-matryoshka` |
| ConvE | 2D convolution of head and relation embeddings | `conve` |
| [PairRE](MODEL_PREDICTION.md#pairre) | Paired relation projections | `pairre` |
| [TripleRE](MODEL_PREDICTION.md#triplere) | Relation projections and translation | `triplere` |
| [RotatE](MODEL_PREDICTION.md#rotate-link-prediction) | Complex-valued rotation distance | `rotate` |
| ConvKB | Convolution across head, relation, and tail embeddings | `convkb` |
| QuatE | Quaternion-valued similarity | `quate` |
| HyperComplEx | Hyperbolic, complex and Euclidean scores combined with relation-specific attention | `hypercomplex` |
| QuatE with Matryoshka training | Nested quaternion embedding dimensions | `quate-matryoshka` |
| [RotatE with Matryoshka training](MODEL_PREDICTION.md#rotate-with-matryoshka-training) | Nested complex embedding dimensions | `rotate-matryoshka` |
| [CompGCN](MODEL_PREDICTION.md#compgcn) | Compositional graph convolution with a link prediction decoder | `compgcn` |
| [HittER](MODEL_PREDICTION.md#hitter) | Hierarchical Transformers over entity–relation pairs and their graph neighborhoods | `hitter` |
| [KGaP](MODEL_PREDICTION.md#kgap) | Graph-conditioned language model log likelihood | `kgap` |
| [CustomizE](MODEL_PREDICTION.md#customize) | ComplEx similarity with adaptive embedding dimensions | `customize` |
| [AutoSF](MODEL_PREDICTION.md#autosf) | Dataset-specific searched bilinear score | `autosf` |
| [TuckER](MODEL_PREDICTION.md#tucker) | Tucker decomposition with reciprocal relations and 1-N scoring | `tucker` |

Run a model with `./gradlew run --args="--model <id>"`. The default application entry point is `jp.live.ugai.tugraph.RunEmbedding`.

See the [model prediction guide](MODEL_PREDICTION.md) for model-specific commands and settings, and [XKE explanations](MODEL_PREDICTION.md#xke-true-explanations) for relation-path explanations.

Additional deep learning examples include `TestTransformerKt`, `TransformerEncoderExampleKt`, `EmbeddingExample`, `BertExampleKt`, `BertExample2Kt` and `BertQaInference`. Examples that load pretrained models may download model files on first use.

## Requirements

- JDK 17 or later (the Kotlin and Java sources target JVM 17).
- Gradle 9.9.4, provided through the Gradle wrapper.
- Kotlin 2.5.0 and DJL 0.41.0, managed by Gradle.

### PyTorch runtime

On Linux x86-64, the [Gradle build](build.gradle.kts) uses DJL 0.41.0
and defaults to PyTorch 2.5.1. Set `-PpytorchVersion=2.7.1` to use
PyTorch 2.7.1 with the matching DJL JNI. Gradle selects the build for
visible NVIDIA devices when available, and the CPU build otherwise.
Use `-PpytorchFlavor` to select a build explicitly.

| PyTorch | CPU | NVIDIA GPU |
| --- | --- | --- |
| 2.5.1 (default) | `cpu` | `cu124` (CUDA 12.4) |
| 2.7.1 | `cpu` | `cu128` (CUDA 12.8) |

Run a sample on PyTorch 2.7.1 with CPU execution.

```sh
CUDA_VISIBLE_DEVICES="" ./gradlew -PpytorchVersion=2.7.1 -PpytorchFlavor=cpu run \
  --args="--model distmult --epochs 1 --device cpu"
```

For GPU execution, check that `nvidia-smi` lists the target GPU and that
its NVIDIA driver supports CUDA 12.8. The command below exposes physical
GPU 0 and selects it as `gpu:0` inside the process.

```sh
nvidia-smi
CUDA_VISIBLE_DEVICES=0 ./gradlew -PpytorchVersion=2.7.1 -PpytorchFlavor=cu128 run \
  --args="--model lineare --epochs 1 --device gpu:0"
```

DJL downloads the Linux CUDA 12.8 libraries on first use and caches them
under `~/.djl.ai/pytorch/`. Set `ENGINE_CACHE_DIR` to relocate the engine
cache. Gradle applies the selected runtime to `run`, `execute`, `test`,
and the generated application launcher. When running a JAR directly,
set `-DPYTORCH_VERSION=2.7.1` and the matching `-DPYTORCH_FLAVOR=cpu`
or `-DPYTORCH_FLAVOR=cu128` for the build you are running.
[DJL PyTorch engine documentation](https://docs.djl.ai/master/engines/pytorch/pytorch-engine/index.html)

### PyTorch 2.16.0 on Linux x86-64

Select PyTorch 2.16.0 with `-PpytorchVersion=2.16.0`. DJL 0.41.0 uses the
JNI library built locally against the matching official LibTorch release.
The build needs Git, CMake, a C++17 compiler, and a JDK with
`JAVA_HOME` set.

Download and extract the CPU package, then build JNI and run a sample
with training and filtered link prediction.

```sh
curl -fL -o libtorch.zip https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.16.0%2Bcpu.zip
unzip libtorch.zip -d pytorch-2.16-cpu
./scripts/build-pytorch-2.16-jni.sh cpu pytorch-2.16-cpu/libtorch
export PYTORCH_LIBRARY_PATH="$PWD/pytorch-2.16-cpu/libtorch/lib"
CUDA_VISIBLE_DEVICES="" ./gradlew -PpytorchVersion=2.16.0 -PpytorchFlavor=cpu \
  run \
  --args="--model distmult --epochs 1 --device cpu"
```

For NVIDIA GPU execution, use the CUDA 13.2 package and an NVIDIA driver
compatible with CUDA 13.2 on the target GPU. Make the CUDA toolkit's
`nvcc` available on `PATH` before building the GPU JNI. The build was
verified with the CUDA 13.1 toolkit.

```sh
curl -fL -o libtorch-cu132.zip https://download.pytorch.org/libtorch/cu132/libtorch-shared-with-deps-2.16.0%2Bcu132.zip
unzip libtorch-cu132.zip -d pytorch-2.16-cu132
./scripts/build-pytorch-2.16-jni.sh cu132 pytorch-2.16-cu132/libtorch
export PYTORCH_LIBRARY_PATH="$PWD/pytorch-2.16-cu132/libtorch/lib"
CUDA_VISIBLE_DEVICES=0 ./gradlew -PpytorchVersion=2.16.0 -PpytorchFlavor=cu132 \
  run \
  --args="--model distmult --epochs 1 --device gpu:0"
```

Use the same Gradle properties with `test`. For a direct Java launch,
keep `PYTORCH_LIBRARY_PATH` and pass `-DPYTORCH_VERSION=2.16.0` and the
matching `-DPYTORCH_FLAVOR=cpu` or `-DPYTORCH_FLAVOR=cu132`.
Unset `PYTORCH_LIBRARY_PATH` before returning to the bundled runtime.
[PyTorch 2.16.0 release](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)

## Quick start

Run these commands from the repository root so that the examples can locate their datasets. On Windows, use `gradlew.bat` in place of `./gradlew`.

Compile the Kotlin sources.

```sh
./gradlew compileKotlin
```

Train TransE with the common CLI on the bundled `data/sample.csv` dataset.

```sh
./gradlew run \
  --args="--model transe --epochs 10 --device cpu"
```

The [test.sh](test.sh) script runs a series of eight embedding model demos.

## Common CLI and Kotlin API

### Command syntax

Pass the options as one Gradle `--args` string. Inside the string, use space-separated
`--option value` pairs. Specify `--model` once, using the ID in the
[model table](#models-and-examples). The option pairs can appear in any order.

```sh
./gradlew run \
  --args="--model rotate --train train.tsv --valid valid.tsv --test test.tsv --device cpu --epochs 10"
```

To list the available models and options, run:

```sh
./gradlew run --args="--help"
```

### Common options

| Option | Value | Default and behavior |
| --- | --- | --- |
| `--model` | Model ID, such as `transe`, `complex`, or `rotate` | Required. |
| `--train` | Training file path | `data/sample.csv`. |
| `--valid` | Validation file path | Optional. TransE can use this split for early stopping, and RotatE uses it to select the best checkpoint. |
| `--test` | Test file path | Optional. |
| `--format` | `csv` or `tsv` | Inferred per file. A `.csv` extension selects CSV, while other extensions select whitespace-separated input. An explicit value applies to all splits. |
| `--epochs` | Positive integer | 30 by default, 15 prompt epochs for KGaP, 20 for CustomizE, and 300 or 500 for HittER depending on the profile. |
| `--device` | `cpu` or a zero-based GPU such as `gpu:0` | DJL's default device when omitted. |
| `--rank` | `filtered` or `raw` | `filtered` excludes other known positives from the candidate rankings. `raw` includes them. |
| `--parallel-eval` | `true` or `false` | `true`. For TransE and DistMult, head and tail scoring run concurrently on CPU and GPU for splits with at least 16 queries. |
| `--seed` | Integer | Sets DJL's seed and the run-specific random generator for models such as ConvE, KGaP, and CustomizE. RotatE Matryoshka and LineaRE also use it for training shuffles and directional negative sampling. |
| `--model-output` | Checkpoint file path | Optional. Saves trained parameters. |
| `--model-input` | Checkpoint file path | Optional. Loads parameters and skips training. |

Use disjoint splits that share the same zero-based entity and relation IDs.
Training uses training triples only. Filtered evaluation uses known facts from
all supplied splits. The runner reports head and tail rankings for each supplied
validation and test split. If both are omitted, it reports training rankings.

The common runner uses FP32 for model weights and scoring. Direct HyperComplEx
callers can explicitly opt in to mixed-precision scoring.

### Model-specific options

| Model ID | Option | Value or default |
| --- | --- | --- |
| `transd` | `--transd-init-transe` | TransE checkpoint path for initializing a new TransD training run. Use it without `--model-input`. |
| [`autosf`](MODEL_PREDICTION.md#autosf) | `--autosf-profile` | `fb15k` (default), `fb15k-237`, `wn18`, `wn18rr`, or `yago3-10`. |
| [`autosf`](MODEL_PREDICTION.md#autosf) | `--autosf-dimension` | Total embedding width, a positive multiple of four. Defaults to the profile's width. |
| [`autosf`](MODEL_PREDICTION.md#autosf) | `--batch-size` | Positive integer. Defaults to the profile's batch size. |
| [`rotate-matryoshka`](MODEL_PREDICTION.md#rotate-with-matryoshka-training) | `--mrl-reuse-scores`, `--mrl-eval-prefix` | Booleans. Score reuse defaults to `true`, and evaluation at both widths defaults to `false`. |
| [`ptranse`](MODEL_PREDICTION.md#ptranse-link-prediction) | `--ptranse-composition` | `add` (default), `mul`, or `rnn`. |
| [`ptranse`](MODEL_PREDICTION.md#ptranse-link-prediction) | `--embedding-dim`, `--batch-size`, `--learning-rate`, `--ptranse-rerank` | Defaults to 100, 512, 0.001, and 500. |
| [`lineare`](MODEL_PREDICTION.md#lineare-link-prediction) | `--embedding-dim`, `--negatives`, `--batch-size` | Positive dimensions, negatives per positive, and batch size. Defaults to 200, 128, and 128. |
| [`cp-n3`](MODEL_PREDICTION.md#cp-n3-link-prediction) | `--embedding-rank`, `--batch-size` | Positive rank and batch size. Defaults to 200 and 100. |
| [`cp-n3`](MODEL_PREDICTION.md#cp-n3-link-prediction) | `--learning-rate`, `--n3-weight` | Positive learning rate and N3 penalty weight. Defaults to 0.1 and 0.05. |
| [`pairre`](MODEL_PREDICTION.md#pairre) | `--pairre-dimension`, `--batch-size` | Positive embedding width and batch size. `--epochs` sets the optimizer update budget in units of batches per epoch. |
| [`triplere`](MODEL_PREDICTION.md#triplere) | `--triplere-variant` | `v1` (default), `v2`, or `v3`. |
| [`triplere`](MODEL_PREDICTION.md#triplere) | `--triplere-dimension`, `--batch-size` | Positive embedding width and batch size. |
| [`hitter`](MODEL_PREDICTION.md#hitter) | `--hitter-profile` | `fb15k-237` (default, 300 epochs) or `wn18rr` (500 epochs). |
| [`customize`](MODEL_PREDICTION.md#customize) | `--dimensions` | Comma-separated, increasing positive dimensions. Defaults to `64,128,256,512,768`. |
| [`customize`](MODEL_PREDICTION.md#customize) | `--batch-size` | Positive integer. Defaults to 512. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--entities`, `--relations`, `--bundle` | Required paths to the entity and relation description files and to the backbone directory. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--graph-scorer` | `conve` (default) or `transe`. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--graph-epochs`, `--graph-batch-size` | Graph-training epochs (15) and batch size (defaults to `--batch-size`). |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--batch-size` | Batch size for text encoding, prompt training, and evaluation. Defaults to 8. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--clusters`, `--width`, `--prefix-length` | Graph clusters (2), graph embedding width (200), and prompt prefix length (10). |

### Save or load a model

#### Train and save

Use `--model-output <path>` with the common training CLI to save the trained model.
For example, the following command trains ComplEx and writes its checkpoint.

```sh
./gradlew run \
  --args="--model complex --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20 --model-output build/models/complex.params"
```

For TransE, use `--model transe --model-output build/models/transe.params`.
TransD can use that checkpoint via `--transd-init-transe build/models/transe.params`.
In Kotlin, set `EmbeddingRunOptions.modelOutput` to save or `EmbeddingRunOptions.transdInitTransE`
to initialize TransD. Use the same numeric training triples and entity and relation ID mapping.
The training fingerprint is insensitive to row order.

For models supported as XKE teachers, pass the same `--model` and the saved checkpoint
via `--teacher-input` to either XKE CLI. Loading skips embedding training and still fits the explainer.
KGaP writes its graph and prompt state in its [model-specific format](MODEL_PREDICTION.md#kgap).
KGaP also accepts its legacy `--output` option. Use one output option per run.

#### Load and evaluate

Pass `--model-input <path>` to the common CLI to skip training and run link prediction
evaluation with the saved weights.

```sh
./gradlew run \
  --args="--model complex --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --model-input build/models/complex.params"
```

Use the same model, training triples, entity and relation ID mapping, and model settings
such as the AutoSF profile and dimension. Keep the same entity and relation vocabulary
when changing the evaluation split. The training split also supplies known facts for
filtered ranking and the graph for graph-based models. In Kotlin, use
`EmbeddingRunOptions.modelInput`.

New HittER checkpoints store the neighborhood seed and limit. The runner restores
both settings and reconstructs neighborhoods from a canonical training row order.
With an older checkpoint, supply the original training row order, seed, and
neighborhood settings.

KGaP also requires the matching entity and relation descriptions, decoder bundle, and
prefix length. It restores the projector and graph embeddings from the checkpoint
and skips both graph and prompt training.

### Kotlin API

For the same run from Kotlin, pass an `EmbeddingRunOptions` instance to `runEmbedding`.

```kotlin
import ai.djl.Device
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.LinkPredictionResult
import jp.live.ugai.tugraph.demo.runEmbedding

val rankings: List<LinkPredictionResult> = runEmbedding(
    EmbeddingRunOptions(
        model = "rotate",
        train = "train.tsv",
        valid = "valid.tsv",
        test = "test.tsv",
        epochs = 10,
        device = Device.cpu(),
        filtered = true,
    ),
)
for (result in rankings) {
    println("${result.split} head MRR = ${result.head.getValue("MRR")}")
    println("${result.split} tail MRR = ${result.tail.getValue("MRR")}")
}
```

Each result contains its evaluation split, the ranking mode, and separate head and tail metric maps. These maps include `MRR` and Hits metrics such as `HIT@1` and `HIT@10`. Additional metric keys depend on the model.

Kotlin applications compiled against an earlier TUGraph JAR should be rebuilt with the updated JAR when upgrading the runner API.

## Data

The embedding models consume triples in `(head, relation, tail)` order, using non-negative integer IDs for entities and relations.

- [data/sample.csv](data/sample.csv) is the headerless CSV dataset used by most model demos. `CsvToNdarray` reads it as an array of shape `(number of triples, 3)`.
- [data/ex/train2id-hrt.txt](data/ex/train2id-hrt.txt) can be passed to `RunEmbedding` with `--model transe --train data/ex/train2id-hrt.txt --format tsv`. `TsvToNdarray` reads whitespace-separated triples in the same order and skips an optional single-integer count header by default.
- `data/ex/` also contains entity and relation ID mappings and the original `train2id.txt`. The `train2id.txt` files use head, tail, relation order and must be reordered before passing them to the triple readers.

Example CSV rows

```csv
2,0,1
2,1,3
0,0,1
```

The demos derive entity and relation counts from the maximum IDs plus one. By default, they train on the selected input dataset and report ranking metrics on those same triples. DistMult also accepts separate FB15k splits.

## Training and evaluation

- `train/EmbeddingTrainer` handles batched training, negative sampling and periodic loss evaluation. TransE samples a fresh minibatch at each update, draws one uniform head or tail replacement per positive triple, and sums the minibatch loss for SGD. TransR uses relation-specific Bernoulli corruption.
- TransE, TransR and QuatE use margin ranking loss. RotatE uses the paper’s logistic loss with self-adversarial negative weighting. ComplEx uses logistic loss with L2 regularization and optional self-adversarial negative weighting.
- DistMult uses margin ranking loss with one head and one tail corruption per positive, relation-only L2 regularization and entity normalization after each update.
- HyperComplEx combines ranking, cross-space consistency and regularization losses, with adaptive dimension allocation, sharded embedding parameters and mixed-precision support.
- Matryoshka training adds weighted loss terms over nested embedding dimensions for RotatE, QuatE, and DistMult. See the [DistMult Matryoshka example](MODEL_PREDICTION.md#distmult-with-matryoshka-training).
- `eval/ResultEval` and its model-specific subclasses compute head and tail `HIT@1`, `HIT@10`, `HIT@100` and mean reciprocal rank (MRR). Candidate scores are computed in batches and entity chunks to limit memory usage. Optional filtered evaluation removes competing known triples from the supplied known triples.
- Lower scores are better for TransE, TransR and RotatE. Higher scores are better for ComplEx, DistMult, QuatE and HyperComplEx.

By default, a CPU coroutine prepares one batch of training IDs while DJL
trains on the current batch. Set `TUGRAPH_PREFETCH_NEGATIVES=false` for
sequential preparation, or pass `prefetchNegatives = false` when constructing
`EmbeddingTrainer`. Interrupting the training thread cancels prefetch and can
raise `InterruptedException`. Sequential preparation has no interrupt check.

## FB15k benchmark

These GPU runs used the FB15k train, validation, and test splits with a 20-epoch training budget and seed 42.
Metrics are the mean of filtered head and tail rankings on the test split. A dash indicates an unreported metric.
Model-specific training settings apply, including the TransE initialization used for TransD.

| Model | MRR | Hits@1 | Hits@3 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LineaRE (200 dimensions) | 0.60174 | 49.58% | — | 78.33% | 90.99% |
| RESCAL | 0.57032 | 46.95% | 62.59% | 76.15% | 92.51% |
| PairRE | 0.56092 | 43.56% | — | 77.20% | 91.35% |
| TripleRE v1 | 0.54938 | 43.49% | — | 75.10% | 90.63% |
| CP-N3 (rank 200) | 0.53576 | 43.07% | 59.85% | 72.07% | 89.39% |
| TripleRE v3 | 0.53022 | 39.98% | — | 75.44% | 90.81% |
| TuckER | 0.51261 | 40.58% | 57.45% | 70.44% | 88.88% |
| TripleRE v2 | 0.51214 | 38.06% | — | 74.05% | 90.36% |
| BoxE | 0.47028 | 35.66% | — | 68.33% | 90.73% |
| HittER (gradient reset, 700-epoch LR schedule) | 0.41908 | 31.18% | 46.94% | 62.60% | 85.30% |
| ConvKB | 0.41231 | 29.02% | — | 64.89% | 85.82% |
| CompGCN | 0.40615 | 30.02% | 45.95% | 60.13% | 82.68% |
| HyperComplEx (FP32) | 0.38755 | 25.86% | — | 64.05% | 90.39% |
| RotatE | 0.34773 | 24.19% | 39.93% | 54.34% | 78.42% |
| TransD (TransE initialization) | 0.32592 | 16.86% | — | 58.92% | 83.17% |
| ConvE | 0.30002 | 21.23% | — | 47.25% | 70.78% |
| ComplEx | 0.28986 | 18.47% | — | 49.36% | 78.08% |
| DistMult | 0.25066 | 15.75% | — | 43.39% | 73.93% |
| RotatE Matryoshka | 0.24215 | 15.75% | 27.48% | 40.34% | 65.85% |
| QuatE | 0.22830 | 14.50% | — | 38.68% | 66.55% |
| TransH | 0.22217 | 12.84% | — | 38.38% | 62.57% |
| HolE | 0.22060 | 13.46% | — | 39.31% | 73.29% |
| QuatE Matryoshka | 0.21835 | 13.69% | — | 37.69% | 67.13% |
| AutoSF | 0.21711 | 14.80% | 23.66% | 35.27% | 60.65% |
| TransE (FP16 run) | 0.19845 | 10.39% | — | 37.54% | 67.77% |
| TransR | 0.16252 | 2.59% | — | 39.54% | 67.22% |
| CustomizE | 0.12275 | 7.40% | 12.66% | 21.45% | 49.13% |

TripleRE v3 uses standalone 600-dimensional entity embeddings. The v1 and v2 runs use 200 dimensions.

### Evaluations in progress

Snapshot from 2026-12-28 (JST).

- **KGaP** completed 20/20 graph training epochs and 16/20 prompt training epochs.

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
| `SELF_ADVERSARIAL_TEMP` | 0.0 (disabled for ComplEx) |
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

## License

[Apache License 2.0](LICENSE).
