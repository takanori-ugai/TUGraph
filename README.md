# TUGraph

A Kotlin/JVM playground for knowledge graph embeddings and deep learning experiments using [Deep Java Library (DJL)](https://djl.ai/) with the PyTorch engine. Train entity and relation embeddings, score triples, and evaluate head and tail link prediction using the included datasets.

## Models and examples

Use the model ID with `RunEmbedding --model` on the command line or with `EmbeddingRunOptions.model` in Kotlin.

| Model | Scoring method | Example main class | Model ID |
| --- | --- | --- | --- |
| [Fast TransE](MODEL_PREDICTION.md#fast-transe) | L1 translation distance with sparse CPU updates | `fast-transe` |
| [TransD](MODEL_PREDICTION.md#transd) | L1 distance with dynamic relation-space projection | `TestTransDKt` | `transd` |
| [TransR](MODEL_PREDICTION.md#transr) | Translation in relation-specific spaces | `TestTransRKt` | `transr` |
| [TransH](MODEL_PREDICTION.md#transh) | Relation-hyperplane translation distance | `TestTransHKt` | `transh` |
| [ComplEx](MODEL_PREDICTION.md#complex) | Complex-valued similarity | `TestComplExKt` | `complex` |
| HolE | Circular correlation similarity | `TestHolEKt` | `hole` |
| [BoxE](MODEL_PREDICTION.md#boxe) | Bumped entity points and head/tail relation boxes | `RunEmbedding` | `boxe` |
| [RESCAL](MODEL_PREDICTION.md#rescal) | Shared entities and full bilinear relation matrices | `RunEmbedding` | `rescal` |
| [DistMult](MODEL_PREDICTION.md#distmult) | Bilinear similarity | `TestDistMultKt` | `distmult` |
| DistMult (128 dimensions) | Bilinear similarity | Shared runner | `distmult-128` |
| [DistMult with Matryoshka training](MODEL_PREDICTION.md#distmult-with-matryoshka-training) | Nested 16-, 32-, 64-, and 128-dimensional embeddings | Shared runner | `distmult-matryoshka` |
| ConvE | 2D convolution of head and relation embeddings | `TestConvEKt` | `conve` |
| [PairRE](MODEL_PREDICTION.md#pairre) | Paired relation projections | `RunEmbedding` | `pairre` |
| [TripleRE](MODEL_PREDICTION.md#triplere) | Relation projections and translation | `RunEmbedding` | `triplere` |
| [RotatE](MODEL_PREDICTION.md#rotate-link-prediction) | Complex-valued rotation distance | `TestRotatEKt` | `rotate` |
| ConvKB | Convolution across head, relation, and tail embeddings | `TestConvKBKt` | `convkb` |
| QuatE | Quaternion-valued similarity | `TestQuatEKt` | `quate` |
| HyperComplEx | Hyperbolic, complex and Euclidean scores combined with relation-specific attention | `TestHyperComplExKt` | `hypercomplex` |
| QuatE with Matryoshka training | Nested quaternion embedding dimensions | `TestMatryoshkaKt` | `quate-matryoshka` |
| [RotatE with Matryoshka training](MODEL_PREDICTION.md#rotate-with-matryoshka-training) | Nested complex embedding dimensions | `TestMatryoshkaRotatEKt` | `rotate-matryoshka` |
| [CompGCN](MODEL_PREDICTION.md#compgcn) | Compositional graph convolution with a link prediction decoder | `RunEmbedding` | `compgcn` |
| [HittER](MODEL_PREDICTION.md#hitter) | Hierarchical Transformers over entity–relation pairs and their graph neighborhoods | `RunEmbedding` | `hitter` |
| [KGaP](MODEL_PREDICTION.md#kgap) | Graph-conditioned language model log likelihood | `TestKGaP` | `kgap` |
| [CustomizE](MODEL_PREDICTION.md#customize) | ComplEx similarity with adaptive embedding dimensions | `TestCustomizE` | `customize` |
| [AutoSF](MODEL_PREDICTION.md#autosf) | Dataset-specific searched bilinear score | `RunEmbedding` | `autosf` |
| [TuckER](MODEL_PREDICTION.md#tucker) | Tucker decomposition with reciprocal relations and 1-N scoring | `RunEmbedding` | `tucker` |

The example main classes are in the `jp.live.ugai.tugraph` package and can be launched with `./gradlew execute -PmainClass=jp.live.ugai.tugraph.<MainClass>`.

See the [model prediction guide](MODEL_PREDICTION.md) for model-specific commands and settings, and [XKE explanations](MODEL_PREDICTION.md#xke-true-explanations) for relation-path explanations.

Additional deep learning examples include `TestTransformerKt`, `TransformerEncoderExampleKt`, `EmbeddingExample`, `BertExampleKt`, `BertExample2Kt` and `BertQaInference`. Examples that load pretrained models may download model files on first use.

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

Train Fast TransE with the common CLI on the bundled `data/sample.csv` dataset.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model fast-transe --epochs 10 --device cpu"
```

The [test.sh](test.sh) script runs a series of eight embedding model demos.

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
| `transd` | `--embedding-dim`, `--relation-dim`, `--threads`, `--batches-per-epoch`, `--learning-rate`, `--margin`, `--transd-init-transe` | Fast TransD dimensions, CPU training settings, and optional TransE checkpoint for a new training run. |
| [`fast-transe`](MODEL_PREDICTION.md#fast-transe) | `--threads`, `--embedding-dim` | CPU worker count and embedding width. Defaults to 8 and 100. |
| [`fast-transe`](MODEL_PREDICTION.md#fast-transe) | `--batches-per-epoch` | Number of worker synchronization points per epoch. Defaults to 1. |
| [`fast-transe`](MODEL_PREDICTION.md#fast-transe) | `--learning-rate`, `--margin` | Online SGD step size and pairwise margin. Defaults to 0.001 and 1. |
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
- [data/ex/train2id-hrt.txt](data/ex/train2id-hrt.txt) can be passed to `RunEmbedding --model fast-transe --train data/ex/train2id-hrt.txt`. `TsvToNdarray` reads whitespace-separated triples in the same order and skips an optional single-integer count header by default.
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

## TransE, TransD, and TransR CPU and GPU benchmark

The benchmarks use the same FB15k subset. Compare implementations within each model.
TransE used 200 dimensions and two epochs. TransD and TransR used 100 dimensions and 20 epochs.

| Implementation | Training and setup (s) | Link prediction (s) | Filtered MRR | Hits@1 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TransE TUGraph `main` (`6538850`), CPU | 0.439 | 1.289 | 0.01301 | 0.39% | 3.12% | 8.59% |
| TransE TUGraph `main` (`6538850`), GPU | 0.106 | 0.052 | 0.01360 | 0.39% | 3.71% | 9.38% |
| TransE TUGraph `FastTransX` (`ad95fd1`), 8 workers | 0.362 | 1.261 | 0.10437 | 6.25% | 19.14% | 30.08% |
| TransE Fast-TransX C++, 8 workers | 8.571 | 0.116 | 0.10288 | 6.05% | 18.36% | 29.30% |
| TransD TUGraph `main` (`6538850`), CPU | 5.44 | 4.80 | 0.07485 | 4.10% | 13.09% | 18.36% |
| TransD TUGraph `main` (`6538850`), GPU | 2.07 | 0.29 | 0.07747 | 4.69% | 13.48% | 21.09% |
| TransD TUGraph `FastTransX` (`9c799ff`) | 3.13 | 3.57 | 0.12280 | 7.23% | 21.48% | 43.36% |
| TransD [Fast-TransX C++](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transD) (`62613dc`) | 8.55 | 0.13 | 0.11610 | 5.86% | 22.07% | 41.41% |
| TransR TUGraph `main` (`6538850`), CPU | 37.75 | 1.04 | 0.03179 | 0.39% | 7.81% | 14.84% |
| TransR TUGraph `main` (`6538850`), GPU | 1.91 | 0.55 | 0.02303 | 0.39% | 5.86% | 13.09% |
| TransR TUGraph `FastTransX` (`661325b`) | 20.21 | 1.18 | 0.11223 | 7.42% | 19.73% | 38.48% |
| TransR [Fast-TransX C++](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transR) (`62613dc`) | 42.81 | 22.62 | 0.11771 | 7.81% | 21.68% | 37.30% |

The `main` GPU runs used an NVIDIA RTX 6000 Ada with DJL, PyTorch 2.5.1
and CUDA 12.4. Use `--device gpu:0` to select the GPU for both training and
link prediction. Each GPU run used the same model settings and sample as
its respective `main` CPU run.

### TransE CPU benchmark

The benchmark used an FB15k subset of 20,000 training triples and 256 test
triples, 200 embedding dimensions, and two epochs on an Intel Xeon w5-3535X.
Kotlin used JDK 21, four OpenMP threads, and seed 42. The TransE rows report the
median of three runs after one warm-up. Training time includes data preparation
and weight initialization.

C++ used the reference truncated-normal initializer, and its update loop took
0.017 s. The C++ prediction time uses the native evaluator, which collects raw,
filtered, and type-constrained ranks in one pass. The accuracy columns use
the same DJL evaluator for all three models and average head and tail ranking
metrics. [Full TransE benchmark and initialization variants](MODEL_PREDICTION.md#cpu-benchmark)

### TransD benchmark setup

TransD used the same data, device settings, and timing boundaries as TransR,
with one run per configuration and the same 14,943 candidate entity IDs.
All versions trained from scratch with learning rate 0.001 and margin 1.
The `main` runs overrode width and learning rate and used their original
bounded squared-L2 scorer. FastTransX Kotlin and C++ used eight training
workers, 100 batches per epoch, and the reference L1 scorer. C++ spent
6.13 s on initialization and input preparation and 2.41 s on updates. The
native evaluator read the binary projections in the trainer's export order.

### TransR CPU benchmark

These runs use the same FB15k subset as the [Fast TransE CPU benchmark](MODEL_PREDICTION.md#cpu-benchmark).
Sample 20,000 training triples and 256 test triples independently using
`random.Random(42).sample` on each split. Each test triple is ranked in both
directions against 14,943 candidate entity IDs. Filtering uses the known
positives in the sampled training and test sets.

Each implementation ran once for 20 epochs. CPU runs used eight physical cores of an
Intel Xeon w5-3535X. All runs used 100 entity and relation dimensions, FP32 weights,
learning rate 0.001, margin 1, and random seed 42. Kotlin CPU runs used JDK 21 and DJL
with PyTorch 2.7.1 CPU and eight intra-op threads. C++ used GCC 11.4 with
`-O3 -march=native -pthread`. For the `main` benchmark, only the width and
learning rate were overridden. It used 1,000 examples per optimizer batch,
Bernoulli corruption, and identity projection initialization. FastTransX
Kotlin and C++ used 100 batches per epoch, eight training workers, uniform
corruption, and truncated normal initialization. They sampled 20,800
examples per epoch with replacement. All runs trained from scratch.

Kotlin training times include parameter initialization and training setup after
reading the TSVs. C++ spent 28.05 s on its initializer and input preparation and 14.76 s in
the update loop. Prediction time excludes checkpoint I/O and includes projection
work. The native evaluator precomputes all entity–relation projections and
collects raw and filtered ranks in one pass. DJL projects relation groups
while ranking. MRR and Hits pool the 512 head and tail ranks, using the same
rule that only strictly better candidate scores increase the rank. Each
implementation uses its own scorer and training rules.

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
| TransH | 0.22217 | 12.84% | — | 38.38% | 62.57% |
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
