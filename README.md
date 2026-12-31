# TUGraph

The `FastTransX` branch ports the TransE, TransD, TransR, and TransH training
algorithms from the [Fast-TransX C++ implementation](https://github.com/thunlp/Fast-TransX)
to Kotlin. Fast RESCAL and Fast LineaRE apply the same efficiency-oriented
approach to their own algorithms. Fast RESCAL updates only the relation
matrices used in each batch, and Fast LineaRE reuses computations shared by
positive and negative triples.

A Kotlin/JVM playground for knowledge graph embeddings and deep learning experiments using [Deep Java Library (DJL)](https://djl.ai/) with the PyTorch engine. Train entity and relation embeddings, score triples, and evaluate head and tail link prediction using the included datasets.

## Models and examples

Use the model ID with `RunEmbedding --model` on the command line or with `EmbeddingRunOptions.model` in Kotlin.

| Model | Scoring method | Model ID | Fast implementation |
| --- | --- | --- | --- |
| [Fast TransE](MODEL_PREDICTION.md#fast-transe) | L1 translation distance with sparse CPU updates | `transe` | FastTransX |
| [TransD](MODEL_PREDICTION.md#transd) | L1 distance with dynamic relation-space projection | `transd` | FastTransX |
| [TransR](MODEL_PREDICTION.md#transr) | Translation in relation-specific spaces | `transr` | FastTransX |
| [TransH](MODEL_PREDICTION.md#transh) | Relation-hyperplane translation distance | `transh` | FastTransX |
| [ComplEx](MODEL_PREDICTION.md#complex) | Complex-valued similarity | `complex` | — |
| HolE | Circular correlation similarity | `hole` | — |
| [BoxE](MODEL_PREDICTION.md#boxe) | Bumped entity points and head/tail relation boxes | `boxe` | — |
| [Fast LineaRE](MODEL_PREDICTION.md#fast-lineare) | Directional reuse of entity and relation terms | `lineare` | Fast LineaRE |
| [Fast RESCAL](MODEL_PREDICTION.md#fast-rescal) | Bilinear scoring with relation-row updates | `rescal` | Fast RESCAL |
| [DistMult](MODEL_PREDICTION.md#distmult) | Bilinear similarity | `distmult` | — |
| DistMult (128 dimensions) | Bilinear similarity | `distmult-128` | — |
| [DistMult with Matryoshka training](MODEL_PREDICTION.md#distmult-with-matryoshka-training) | Nested 16-, 32-, 64-, and 128-dimensional embeddings | `distmult-matryoshka` | — |
| ConvE | 2D convolution of head and relation embeddings | `conve` | — |
| [PTransE](MODEL_PREDICTION.md#ptranse-link-prediction) | Translation with relation-path composition | `ptranse` | — |
| [CP-N3](MODEL_PREDICTION.md#cp-n3-link-prediction) | Canonical decomposition with N3 regularization | `cp-n3` | — |
| [PairRE](MODEL_PREDICTION.md#pairre) | Paired relation projections | `pairre` | Fast PairRE |
| [TripleRE](MODEL_PREDICTION.md#triplere) | Relation projections and translation | `triplere` | — |
| [RotatE](MODEL_PREDICTION.md#rotate-link-prediction) | Complex-valued rotation distance | `rotate` | — |
| ConvKB | Convolution across head, relation, and tail embeddings | `convkb` | — |
| QuatE | Quaternion-valued similarity | `quate` | — |
| HyperComplEx | Hyperbolic, complex and Euclidean scores combined with relation-specific attention | `hypercomplex` | — |
| QuatE with Matryoshka training | Nested quaternion embedding dimensions | `quate-matryoshka` | — |
| [RotatE with Matryoshka training](MODEL_PREDICTION.md#rotate-with-matryoshka-training) | Nested complex embedding dimensions | `rotate-matryoshka` | — |
| [CompGCN](MODEL_PREDICTION.md#compgcn) | Compositional graph convolution with a link prediction decoder | `compgcn` | — |
| [HittER](MODEL_PREDICTION.md#hitter) | Hierarchical Transformers over entity–relation pairs and their graph neighborhoods | `hitter` | — |
| [KGaP](MODEL_PREDICTION.md#kgap) | Graph-conditioned language model log likelihood | `kgap` | — |
| [CustomizE](MODEL_PREDICTION.md#customize) | ComplEx similarity with adaptive embedding dimensions | `customize` | — |
| [AutoSF](MODEL_PREDICTION.md#autosf) | Dataset-specific searched bilinear score | `autosf` | — |
| [TuckER](MODEL_PREDICTION.md#tucker) | Tucker decomposition with reciprocal relations and 1-N scoring | `tucker` | — |

Run `./gradlew execute --args="--help"` or `./gradlew run --args="--help"`
to list the model IDs and options. See the [model prediction guide](MODEL_PREDICTION.md)
for model-specific commands and [XKE explanations](MODEL_PREDICTION.md#xke-true-explanations)
for the separate relation-path explanation workflow.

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
  --args="--model transe --epochs 1 --device cpu"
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

Train Fast TransE with the common CLI on the bundled `data/sample.csv` dataset.

```sh
./gradlew execute --args="--model transe --epochs 10 --device cpu"
```

The [test.sh](test.sh) script runs eight embedding configurations through `RunEmbedding`.

## Common CLI and Kotlin API

### Command syntax

Pass the options as one Gradle `--args` string. Inside the string, use space-separated
`--option value` pairs. Specify `--model` once, using the ID in the
[model table](#models-and-examples). The option pairs can appear in any order.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model rotate --train train.tsv --valid valid.tsv --test test.tsv --device cpu --epochs 10"
```

To list the available models and options, run:

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding --args="--help"
```

### Common options

| Option | Value | Default and behavior |
| --- | --- | --- |
| `--model` | Model ID, such as `transe`, `complex`, or `rotate` | Required. |
| `--train` | Training file path | `data/sample.csv`. |
| `--valid` | Validation file path | Optional. RotatE uses it to select the best checkpoint. |
| `--test` | Test file path | Optional. |
| `--format` | `csv` or `tsv` | Inferred per file. A `.csv` extension selects CSV, while other extensions select whitespace-separated input. An explicit value applies to all splits. |
| `--epochs` | Positive integer | 30 by default, 15 prompt epochs for KGaP, 20 for CustomizE, 1000 for TransD, TransH, and TransR on the CLI, and 300 or 500 for HittER depending on the profile. |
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
| `complex` | `--validation-interval` | Select the best filtered validation MRR at the given epoch interval. |
| `rotate` | `--embedding-dim`, `--gamma`, `--temperature`, `--negatives`, `--batch-size`, `--learning-rate` | RotatE architecture and Adam settings. |
| `lineare` | `--embedding-dim`, `--negatives`, `--batch-size` | Defaults to 200 dimensions, 128 negatives, and 128 triples per batch. |
| `rescal` | `--embedding-dim`, `--batch-size`, `--learning-rate` | Rank, requested batch size, and AdaGrad learning rate. |
| `transd` | `--embedding-dim`, `--relation-dim`, `--threads`, `--batches-per-epoch`, `--learning-rate`, `--margin`, `--transd-init-transe` | Fast TransD dimensions, CPU training settings, and optional TransE checkpoint for a new training run. |
| [`transe`](MODEL_PREDICTION.md#fast-transe) | `--threads`, `--embedding-dim` | CPU worker count and embedding width. Defaults to 8 and 200. |
| [`transe`](MODEL_PREDICTION.md#fast-transe) | `--batches-per-epoch` | Number of worker synchronization points per epoch. Defaults to 1. |
| [`transe`](MODEL_PREDICTION.md#fast-transe) | `--learning-rate`, `--margin` | Online SGD step size and pairwise margin. Defaults to 0.001 and 1. |
| [`autosf`](MODEL_PREDICTION.md#autosf) | `--autosf-profile` | `fb15k` (default), `fb15k-237`, `wn18`, `wn18rr`, or `yago3-10`. |
| [`autosf`](MODEL_PREDICTION.md#autosf) | `--autosf-dimension` | Total embedding width, a positive multiple of four. Defaults to the profile's width. |
| [`autosf`](MODEL_PREDICTION.md#autosf) | `--batch-size` | Positive integer. Defaults to the profile's batch size. |
| [`rotate-matryoshka`](MODEL_PREDICTION.md#rotate-with-matryoshka-training) | `--mrl-reuse-scores`, `--mrl-eval-prefix` | Booleans. Score reuse defaults to `true`, and evaluation at both widths defaults to `false`. |
| [`ptranse`](MODEL_PREDICTION.md#ptranse-link-prediction) | `--ptranse-composition` | `add` (default), `mul`, or `rnn`. |
| [`ptranse`](MODEL_PREDICTION.md#ptranse-link-prediction) | `--embedding-dim`, `--batch-size`, `--learning-rate`, `--ptranse-rerank` | Defaults to 100, 512, 0.001, and 500. |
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
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model complex --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20 --model-output build/models/complex.params"
```

For TransD warm starts, train Fast TransE through its `transe` compatibility alias
and use `--model-output build/models/transe.params`. This alias defaults to
200 dimensions and exports in the format read by `--transd-init-transe`.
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
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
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
- [data/ex/train2id-hrt.txt](data/ex/train2id-hrt.txt) can be passed to `RunEmbedding --model transe --train data/ex/train2id-hrt.txt`. `TsvToNdarray` reads whitespace-separated triples in the same order and skips an optional single-integer count header by default.
- `data/ex/` also contains entity and relation ID mappings and the original `train2id.txt`. The `train2id.txt` files use head, tail, relation order and must be reordered before passing them to the triple readers.

Example CSV rows

```csv
2,0,1
2,1,3
0,0,1
```

The demos derive entity and relation counts from the maximum IDs plus one. By default, they train on the selected input dataset and report ranking metrics on those same triples. DistMult also accepts separate FB15k splits.

## Training and evaluation

- `train/EmbeddingTrainer` handles batched training, negative sampling and periodic loss evaluation. Fast TransE uses a separate sparse online trainer. Fast TransR uses CPU workers with batch snapshots and uniform corruption.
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

<a id="transe-and-transr-cpu-benchmark"></a>

<a id="transe-and-transr-cpu-and-gpu-benchmark"></a>

<a id="transe-transd-and-transr-cpu-and-gpu-benchmark"></a>

<a id="transe-transd-transr-and-transh-cpu-and-gpu-benchmark"></a>

## Embedding CPU and GPU benchmark

All configurations trained from scratch for **20 epochs with 200-dimensional
FP32 embeddings**, using the same FB15k subset. The hinge-loss models used
a margin of 1. The subset was sampled independently from the original train and test splits with
`random.Random(42).sample` and contains 20,000 training triples and 256 test
triples. Filtered ranking uses the sampled train and test triples as known
positives. Each test triple is ranked for head and tail prediction against
the same 14,943 entity IDs.

| Implementation | Training and setup (s) | Link prediction (s) | Filtered MRR | Hits@1 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TransE TUGraph `main` (`6538850`), CPU | 3.702 | 1.469 | 0.02690 | 0.78% | 6.05% | 17.77% |
| TransE TUGraph `main` (`6538850`), GPU | 1.000 | 0.115 | 0.03001 | 0.78% | 6.05% | 16.99% |
| TransE TUGraph `FastTransX` (`55581a4`), CPU | 0.742 | 1.433 | 0.13433 | 8.40% | 21.88% | 43.55% |
| TransE TUGraph `FastTransX` (`897bb48`), CPU train / GPU prediction | 0.805 | 0.200 | 0.12955 | 7.03% | 25.00% | 42.38% |
| TransE [Fast-TransX C++](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transE) | 8.709 | 0.144 | 0.11775 | 6.25% | 22.66% | 43.95% |
| TransD TUGraph `main` (`6538850`), CPU | 7.637 | 17.906 | 0.08289 | 3.71% | 14.84% | 23.63% |
| TransD TUGraph `main` (`6538850`), GPU | 2.118 | 0.476 | 0.08465 | 4.49% | 15.43% | 24.61% |
| TransD TUGraph `FastTransX` (`55581a4`), CPU | 5.928 | 11.378 | 0.11389 | 6.64% | 20.51% | 42.19% |
| TransD TUGraph `FastTransX` (`897bb48`), CPU train / GPU prediction | 6.234 | 0.433 | 0.11389 | 6.64% | 20.51% | 42.19% |
| TransD [Fast-TransX C++](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transD) | 21.763 | 0.284 | 0.10994 | 6.25% | 19.14% | 42.38% |
| TransR TUGraph `main` (`6538850`), CPU | 151.653 | 1.988 | 0.02752 | 0.39% | 6.84% | 15.04% |
| TransR TUGraph `main` (`6538850`), GPU | 5.870 | 0.606 | 0.03443 | 0.39% | 7.81% | 16.41% |
| TransR TUGraph `FastTransX` (`55581a4`), CPU | 93.675 | 1.870 | 0.10938 | 6.45% | 20.70% | 39.26% |
| TransR TUGraph `FastTransX` (`897bb48`), CPU train / GPU prediction | 85.155 | 0.675 | 0.10938 | 6.45% | 20.70% | 39.26% |
| TransR [Fast-TransX C++](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transR) | 222.255 | 119.320 | 0.12001 | 7.81% | 20.90% | 38.48% |
| TransH TUGraph `main` (`6538850`), CPU | 5.438 | 11.035 | 0.09537 | 5.66% | 16.02% | 25.39% |
| TransH TUGraph `main` (`6538850`), GPU | 1.759 | 0.323 | 0.09388 | 5.47% | 15.82% | 25.59% |
| TransH TUGraph `FastTransX` (`55581a4`), CPU | 3.356 | 9.608 | 0.10769 | 5.47% | 21.09% | 41.60% |
| TransH TUGraph `FastTransX` (`897bb48`), CPU train / GPU prediction | 3.446 | 0.399 | 0.10700 | 5.27% | 21.09% | 41.60% |
| TransH [Fast-TransX C++](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transH) | 13.015 | 0.384 | 0.11917 | 6.64% | 20.70% | 43.16% |
| RESCAL TUGraph `main` (`6538850`), CPU | 1388.968 | 0.146 | 0.11305 | 6.64% | 20.12% | 35.35% |
| RESCAL TUGraph `main` (`6538850`), GPU | 47.288 | 0.149 | 0.11001 | 7.03% | 18.75% | 37.30% |
| RESCAL TUGraph `FastTransX` (`6f1a9e1`), CPU | 100.899 | 0.198 | 0.11295 | 7.23% | 17.58% | 37.89% |
| RESCAL TUGraph `FastTransX` (`6f1a9e1`), GPU | 7.206 | 0.138 | 0.11001 | 7.03% | 18.75% | 37.30% |
| LineaRE TUGraph `main` (`6538850`), GPU | 11.480 | 0.232 | 0.11741 | 7.03% | 20.51% | 46.48% |
| LineaRE TUGraph `FastTransX` (`a24206d`), CPU | 67.388 | 7.225 | 0.12145 | 7.23% | 21.48% | 47.27% |
| LineaRE TUGraph `FastTransX` (`a24206d`), GPU | 11.022 | 0.277 | 0.12112 | 7.62% | 21.29% | 46.09% |
| PairRE TUGraph `FastTransX` (`ee20bf1`), CPU (PyTorch 2.16.0) | 95.376 | 7.019 | 0.00664 | 0.00% | 2.54% | 9.18% |
| Fast PairRE TUGraph `FastTransX`, CPU (PyTorch 2.16.0) | 57.552 | 5.927 | 0.00600 | 0.00% | 1.95% | 8.59% |
| PairRE TUGraph `FastTransX` (`ee20bf1`), GPU (PyTorch 2.16.0) | 4.319 | 0.347 | 0.01421 | 0.59% | 2.93% | 11.33% |
| Fast PairRE TUGraph `FastTransX`, GPU (PyTorch 2.16.0) | 3.655 | 0.327 | 0.01523 | 0.78% | 2.54% | 10.35% |

Each row reports one run with seed 42. CPU runs used eight physical cores of an Intel Xeon
w5-3535X. The Kotlin and C++ benchmark processes used disjoint sets of cores
and could overlap. The TransE, TransD, TransR, TransH, RESCAL, and LineaRE
Kotlin runs used JDK 21 with DJL and PyTorch 2.7.1 on CPU or PyTorch 2.5.1
with CUDA 12.4 on an NVIDIA RTX 6000 Ada. The PairRE runtime and timing
are detailed below. Fast TransE, TransD, TransR, and TransH
train with CPU workers and transfer weights to the GPU for link prediction
when that device is selected. Each hybrid row is an independent run.
Fast RESCAL and Fast LineaRE use the selected device for both phases.
The Fast-TransX C++ sources were built with GCC 11.4 using
`-O3 -march=native -pthread`.

Kotlin training time includes parameter initialization and training setup.
The PairRE rows also include reading the TSVs. C++ training time includes input preparation and
initialization. The C++ training loops alone took 0.162 s for TransE, 4.664 s for TransD, 73.994 s for TransR, and 2.843 s for TransH. Prediction time excludes
checkpoint I/O and includes the projection work. C++ timing includes the native
evaluator's raw and filtered ranking in one pass. The TransR C++ evaluator
precomputes projections for all entity–relation pairs. MRR and Hits pool
the 512 filtered head and tail ranks produced by each implementation's
evaluator.

### TransE CPU benchmark

`main` used its standard learning rate of 0.005. FastTransX Kotlin and C++
used learning rate 0.001, eight workers, and one batch per epoch.

### TransD benchmark setup

All TransD runs used learning rate 0.001. The `main` runs used their bounded
squared-L2 scorer. FastTransX Kotlin and C++ used the L1 scorer, eight workers,
and 100 batches per epoch. The native evaluator read the binary projections
in the trainer's export order.

### TransR CPU benchmark

All TransR runs used learning rate 0.001. The `main` runs used batches of
1,000 examples, Bernoulli corruption, and identity projection matrices at
initialization. FastTransX Kotlin and C++ used eight workers, 100 batches per
epoch, uniform corruption, and truncated normal initialization for the
projection matrices.


### TransH benchmark setup

All TransH runs used learning rate 0.001. The `main` runs kept their
squared-L2 scorer and soft constraints. FastTransX Kotlin and C++ used the
L1 scorer, eight workers, 100 batches per epoch, and unit hyperplane normals.

### RESCAL benchmark setup

Both RESCAL variants use the same bilinear scorer, initial distribution,
full-vocabulary head and tail cross-entropy, and AdaGrad with learning rate
0.1. The memory cap sets the effective batch size to 66 examples for both.
Fast RESCAL gathers the relation matrices in each batch and updates only
those rows and their AdaGrad state. Both versions use the existing RESCAL
filtered rank evaluator. In this run, Fast RESCAL trained 13.77× faster on
CPU and 6.56× faster on GPU. The two GPU runs reported identical epoch
losses and filtered ranking metrics.

### LineaRE benchmark setup

All LineaRE runs used Adam with learning rate 0.001, a margin of 15,
128 negatives per positive, and 128 positives per batch. Fast LineaRE
shares fixed entity and relation calculations across directional corruptions
while using the same loss, regularization, and filtered rank evaluator.

A separate full-split check used 483,142 training triples, 59,071 test triples,
and known positives from train, validation, and test. At 200 dimensions and
20 epochs, the GPU runs returned filtered MRR of 0.60120 for `main` and
0.59818 for Fast LineaRE.

### PairRE benchmark setup

PairRE ran on PyTorch 2.16.0 with DJL 0.41.0 on the same FB15k subset,
using seed 42, 200 FP32 dimensions, and 20 intervals of 40 optimizer
updates each. Both versions used batch size 512, 128 uniform negatives
per positive, margin 6, adversarial temperature 1, and Adam with learning
rate 0.001. The CPU runs used eight physical Xeon w5-3535X cores. The
GPU runs used one RTX 6000 Ada with CUDA 13.2. For these rows, training
and setup time includes reading the TSVs and excludes JVM and PyTorch
engine startup. Link prediction uses the same evaluator in both versions.

With the PyTorch 2.16.0 CPU runtime configured as above, run:

```sh
./gradlew -PpytorchVersion=2.16.0 -PpytorchFlavor=cpu run \
  --args="--model pairre --train train-subset.tsv --test test-subset.tsv --epochs 20 --pairre-dimension 200 --batch-size 512 --device cpu --seed 42"
```

For GPU, use the CUDA 13.2 runtime, `-PpytorchFlavor=cu132`, and `--device gpu:0`.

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
| TransD (previous trainer, TransE initialization) | 0.32592 | 16.86% | — | 58.92% | 83.17% |
| ConvE | 0.30002 | 21.23% | — | 47.25% | 70.78% |
| ComplEx | 0.28986 | 18.47% | — | 49.36% | 78.08% |
| DistMult | 0.25066 | 15.75% | — | 43.39% | 73.93% |
| RotatE Matryoshka | 0.24215 | 15.75% | 27.48% | 40.34% | 65.85% |
| QuatE | 0.22830 | 14.50% | — | 38.68% | 66.55% |
| TransH (previous trainer) | 0.22217 | 12.84% | — | 38.38% | 62.57% |
| HolE | 0.22060 | 13.46% | — | 39.31% | 73.29% |
| QuatE Matryoshka | 0.21835 | 13.69% | — | 37.69% | 67.13% |
| AutoSF | 0.21711 | 14.80% | 23.66% | 35.27% | 60.65% |
| TransE (FP16 run) | 0.19845 | 10.39% | — | 37.54% | 67.77% |
| TransR (previous trainer) | 0.16252 | 2.59% | — | 39.54% | 67.22% |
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
