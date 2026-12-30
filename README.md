# TUGraph

A Kotlin/JVM playground for knowledge graph embeddings and deep learning experiments using [Deep Java Library (DJL)](https://djl.ai/) with the PyTorch engine. Train entity and relation embeddings, score triples, and evaluate head and tail link prediction using the included datasets.

## Models and examples

Use the model ID with `RunEmbedding --model` on the command line or with `EmbeddingRunOptions.model` in Kotlin.

| Model | Scoring method | Example main class | Model ID |
| --- | --- | --- | --- |
| TransE | Translation distance | `Test6Kt` (default), `TestTransEKt` (TSV dataset) | `transe` |
| TransD | Dynamic relation-space projection and translation distance | `TestTransDKt` | `transd` |
| TransR | Translation in relation-specific spaces | `TestTransRKt` | `transr` |
| TransH | Relation-hyperplane translation distance | `TestTransHKt` | `transh` |
| ComplEx | Complex-valued similarity | `TestComplExKt` | `complex` |
| HolE | Circular correlation similarity | `TestHolEKt` | `hole` |
| BoxE | Bumped entity points and head/tail relation boxes | `RunEmbedding` | `boxe` |
| RESCAL | Shared entities and full bilinear relation matrices | `RunEmbedding` | `rescal` |
| DistMult | Bilinear similarity | `TestDistMultKt` | `distmult` |
| DistMult (128 dimensions) | Bilinear similarity | Shared runner | `distmult-128` |
| DistMult with Matryoshka training | Nested 16-, 32-, 64-, and 128-dimensional embeddings | Shared runner | `distmult-matryoshka` |
| ConvE | 2D convolution of head and relation embeddings | `TestConvEKt` | `conve` |
| PairRE | Paired relation projections | `RunEmbedding` | `pairre` |
| TripleRE | Relation projections and translation | `RunEmbedding` | `triplere` |
| RotatE | Complex-valued rotation distance | `TestRotatEKt` | `rotate` |
| ConvKB | Convolution across head, relation, and tail embeddings | `TestConvKBKt` | `convkb` |
| QuatE | Quaternion-valued similarity | `TestQuatEKt` | `quate` |
| HyperComplEx | Hyperbolic, complex and Euclidean scores combined with relation-specific attention | `TestHyperComplExKt` | `hypercomplex` |
| QuatE with Matryoshka training | Nested quaternion embedding dimensions | `TestMatryoshkaKt` | `quate-matryoshka` |
| RotatE with Matryoshka training | Nested complex embedding dimensions | `TestMatryoshkaRotatEKt` | `rotate-matryoshka` |
| CompGCN | Compositional graph convolution with a link prediction decoder | `RunEmbedding` | `compgcn` |
| HittER | Hierarchical Transformers over entity–relation pairs and their graph neighborhoods | `RunEmbedding` | `hitter` |
| KGaP | Graph-conditioned language model log likelihood | `TestKGaP` | `kgap` |
| CustomizE | ComplEx similarity with adaptive embedding dimensions | `TestCustomizE` | `customize` |
| AutoSF | Dataset-specific searched bilinear score | `RunEmbedding` | `autosf` |
| TuckER | Tucker decomposition with reciprocal relations and 1-N scoring | `RunEmbedding` | `tucker` |

The example main classes are in the `jp.live.ugai.tugraph` package and can be launched with `./gradlew execute -PmainClass=jp.live.ugai.tugraph.<MainClass>`.

[BoxE](https://arxiv.org/abs/2007.06267) supports binary triples through the shared
runner. The default uses L2 distance, uniform corruption that excludes known
training triples, 16 negatives, and Adam. The `BoxE` Kotlin constructor also
supports L1 distance and self-adversarial weighting through a positive temperature.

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

Train TransE with the common CLI on the bundled `data/sample.csv` dataset.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model transe --epochs 10 --device cpu"
```

The [test.sh](test.sh) script runs a series of eight embedding model demos.

Run the TransR FB15k link-prediction configuration with three TSV splits sharing the same entity and relation IDs.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestTransRKt --args='train.tsv valid.tsv test.tsv'
```

TransR starts from TransE embeddings selected on the validation split and initializes its relation matrices as identities. It trains for 500 epochs with 50 dimensions, learning rate 0.001, batch size 4,800, L1 distance, margin 1, and Bernoulli corruption. Entity, relation, and projected entity vectors are constrained to the unit L2 ball. Test output includes raw and filtered mean rank and Hits@10, with filtering based on all three splits.

Run ComplEx with the authors' FB15k configuration by passing three TSV splits with a shared entity and relation ID mapping.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestComplExKt --args='train.tsv valid.tsv test.tsv'
```

This configuration uses 200 complex dimensions, standard normal initialization, AdaGrad with initial learning rate 0.5, and roughly 100 randomly sampled minibatches per epoch. Each positive is paired with 10 uniformly generated head or tail corruptions. The objective averages logistic loss across all triples and uses batch-local L2 regularization with weight 0.01. Validation checks filtered MRR every 50 epochs for at most 1,000 epochs and restores the best embeddings after the first check without improvement. Test output includes raw and filtered MRR and Hits@1, Hits@3, and Hits@10.

To enable TransE early stopping, pass separate training and validation TSV files with a shared ID mapping.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestTransEKt --args='train.tsv valid.tsv'
```

This mode checks raw mean head/tail rank on the validation file every 5 epochs, stops after 5 checks without improvement, and restores the embeddings with the lowest validation mean rank. Training is capped at 1,000 epochs. The original TransE paper specifies the metric and cap. The check interval and patience are implementation defaults.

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
| [`autosf`](#autosf) | `--autosf-profile` | `fb15k` (default), `fb15k-237`, `wn18`, `wn18rr`, or `yago3-10`. |
| [`autosf`](#autosf) | `--autosf-dimension` | Total embedding width, a positive multiple of four. Defaults to the profile's width. |
| [`autosf`](#autosf) | `--batch-size` | Positive integer. Defaults to the profile's batch size. |
| [`rotate-matryoshka`](#rotate-with-matryoshka-training) | `--mrl-reuse-scores`, `--mrl-eval-prefix` | Booleans. Score reuse defaults to `true`, and evaluation at both widths defaults to `false`. |
| [`ptranse`](#ptranse-link-prediction) | `--ptranse-composition` | `add` (default), `mul`, or `rnn`. |
| [`ptranse`](#ptranse-link-prediction) | `--embedding-dim`, `--batch-size`, `--learning-rate`, `--ptranse-rerank` | Defaults to 100, 512, 0.001, and 500. |
| [`lineare`](#lineare-link-prediction) | `--embedding-dim`, `--negatives`, `--batch-size` | Positive dimensions, negatives per positive, and batch size. Defaults to 200, 128, and 128. |
| [`cp-n3`](#cp-n3-link-prediction) | `--embedding-rank`, `--batch-size` | Positive rank and batch size. Defaults to 200 and 100. |
| [`cp-n3`](#cp-n3-link-prediction) | `--learning-rate`, `--n3-weight` | Positive learning rate and N3 penalty weight. Defaults to 0.1 and 0.05. |
| [`pairre`](#pairre) | `--pairre-dimension`, `--batch-size` | Positive embedding width and batch size. `--epochs` sets the optimizer update budget in units of batches per epoch. |
| [`triplere`](#triplere) | `--triplere-variant` | `v1` (default), `v2`, or `v3`. |
| [`triplere`](#triplere) | `--triplere-dimension`, `--batch-size` | Positive embedding width and batch size. |
| [`hitter`](#hitter) | `--hitter-profile` | `fb15k-237` (default, 300 epochs) or `wn18rr` (500 epochs). |
| [`customize`](#customize) | `--dimensions` | Comma-separated, increasing positive dimensions. Defaults to `64,128,256,512,768`. |
| [`customize`](#customize) | `--batch-size` | Positive integer. Defaults to 512. |
| [`kgap`](#kgap) | `--entities`, `--relations`, `--bundle` | Required paths to the entity and relation description files and to the backbone directory. |
| [`kgap`](#kgap) | `--graph-scorer` | `conve` (default) or `transe`. |
| [`kgap`](#kgap) | `--graph-epochs`, `--graph-batch-size` | Graph-training epochs (15) and batch size (defaults to `--batch-size`). |
| [`kgap`](#kgap) | `--batch-size` | Batch size for text encoding, prompt training, and evaluation. Defaults to 8. |
| [`kgap`](#kgap) | `--clusters`, `--width`, `--prefix-length` | Graph clusters (2), graph embedding width (200), and prompt prefix length (10). |

### Save or load a model

#### Train and save

Use `--model-output <path>` with the common training CLI to save the trained model.
For example, the following command trains ComplEx and writes its checkpoint.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model complex --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20 --model-output build/models/complex.params"
```

For TransE, use `--model transe --model-output build/models/transe.params`.
TransD can use that checkpoint via `--transd-init-transe build/models/transe.params`.
In Kotlin, set `EmbeddingRunOptions.modelOutput` to save or `EmbeddingRunOptions.transdInitTransE`
to initialize TransD. Use the same numeric training triples and entity and relation ID mapping.
The training fingerprint is insensitive to row order.

For models supported as XKE teachers, pass the same `--model` and the saved checkpoint
via `--teacher-input` to either XKE CLI. Loading skips embedding training and still fits the explainer.
KGaP writes its graph and prompt state in its [model-specific format](#kgap).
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
- [data/ex/train2id-hrt.txt](data/ex/train2id-hrt.txt) is the dataset used by `TestTransEKt`. `TsvToNdarray` reads whitespace-separated triples in the same order and skips an optional single-integer count header by default.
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
- Matryoshka training adds weighted loss terms over nested embedding dimensions for RotatE, QuatE, and DistMult. DistMult averages the margin losses at 16, 32, 64, and 128 dimensions with equal weight. Run `--model distmult-matryoshka` or set `EmbeddingRunOptions(model = "distmult-matryoshka", train = ...)` to evaluate all four widths from the same trained model. Use `--model distmult-128` for the 128-dimensional baseline. The CLI prints `totalDim` and the Kotlin API returns `totalEmbeddingDimension` on each ranking result.
- `eval/ResultEval` and its model-specific subclasses compute head and tail `HIT@1`, `HIT@10`, `HIT@100` and mean reciprocal rank (MRR). Candidate scores are computed in batches and entity chunks to limit memory usage. Optional filtered evaluation removes competing known triples from the supplied known triples.
- Lower scores are better for TransE, TransR and RotatE. Higher scores are better for ComplEx, DistMult, QuatE and HyperComplEx.

To run the DistMult FB15k protocol, provide three disjoint TSV splits in head, relation, tail order using the same ID mapping for all splits.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestDistMultKt --args="train.tsv valid.tsv test.tsv"
```

This run uses 100 dimensions, 100 epochs, 10 mini-batches per epoch and AdaGrad with an initial learning rate of 0.1. It reports raw and filtered test MRR and Hits@10 averaged across head and tail prediction. Filtered evaluation uses known facts from all three splits.

By default, a CPU coroutine prepares one batch of training IDs while DJL
trains on the current batch. Set `TUGRAPH_PREFETCH_NEGATIVES=false` for
sequential preparation, or pass `prefetchNegatives = false` when constructing
`EmbeddingTrainer`. Interrupting the training thread cancels prefetch and can
raise `InterruptedException`. Sequential preparation has no interrupt check.

## RotatE link prediction

Run the [RotatE](https://arxiv.org/pdf/1902.10197) benchmark workflow with
three disjoint TSV files containing `head relation tail` IDs. Use the same
dense, zero-based entity and relation mappings in all splits.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestRotatEKt \
  --args="train.tsv valid.tsv test.tsv 30 500 12 1.0 256 512 0.0001"
```

The optional arguments are epochs, complex dimensions, score margin,
adversarial temperature, negatives per positive, batch size, and Adam
learning rate. The runner chooses the epoch with the highest filtered
validation MRR. Test ranks filter alternative true triples from all three
splits and report MR, MRR, and Hits@1/3/10. The no-argument demo uses the
bundled sample and labels its results as training-data metrics.

### RotatE with Matryoshka training

Use the common runner to evaluate both the 100- and 200-complex-coordinate embeddings from the same checkpoint.
The CLI prints corresponding total dimensions of 200 and 400. Validation checkpoint selection uses the full width.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model rotate-matryoshka --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --seed 42 --mrl-eval-prefix true"
```

Training shares complex residuals between widths by default and keeps the prefix and full-width loss weights
at 0.3 and 0.7. Set `--mrl-reuse-scores false` to compare against separate scoring passes.
Kotlin callers set these options through `EmbeddingRunOptions.rotateMatryoshka`.

## CP-N3 link prediction

CP-N3 uses separate subject and object factors and learns a separate relation factor for each inverse relation.
Each training query uses a full softmax over entities and a batch-mean N3 penalty on the selected factors.
Head prediction uses the inverse relation. Evaluation uses the final training epoch.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model cp-n3 --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20 --seed 42"
```

The common Kotlin runner accepts `EmbeddingRunOptions(model = "cp-n3", cpN3 = CpN3RunOptions(rank = 200))`.
The default rank of 200 provides a smaller run. Set `--embedding-rank 4000` for the rank used in the paper's FB15k experiments.
Use `--batch-size`, `--learning-rate` and `--n3-weight` to adjust training.
See [Lacroix et al. (2018)](https://proceedings.mlr.press/v80/lacroix18a.html) for the objective and experimental settings.

## LineaRE link prediction

LineaRE uses separate relation slopes for head and tail embeddings and a relation bias. The common trainer
uses Adam, entity L2 regularization, and self-adversarial weighting of head or tail corruptions. The
default margin, sampling temperature, and softplus beta are 15, 1, and 1.25. See the
[LineaRE paper](https://arxiv.org/abs/2004.10037).

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model lineare --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20"
```

The defaults are 200 dimensions, 128 negatives per positive, and 128 triples per batch. Configure them
with `--embedding-dim`, `--negatives`, and `--batch-size`, or pass `LineaRERunOptions` to the Kotlin runner.

## PTransE link prediction

PTransE extracts one- and two-step relation paths from training facts and their inverse edges.
It scores path reliability with PCRA and trains the translation and path margin losses together.
The default ADD composition can be changed to MUL or RNN. RNN follows the released implementation's
linear recurrence initialized to addition.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model ptranse --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20 --seed 42"
```

Use `--ptranse-composition add|mul|rnn`, `--embedding-dim`, `--batch-size`, `--learning-rate`,
or `--ptranse-rerank` to configure the run. The Kotlin equivalent is `EmbeddingRunOptions.ptranse`.
Head and tail prediction combine the forward and inverse translation scores and rerank the top
500 candidates by default. The runner discovers their paths directly from the training graph.
Validation and test facts participate in filtered ranking, and path statistics use training facts.
See the [paper](https://arxiv.org/abs/1506.00379) and the [released implementation](https://github.com/thunlp/KB2E/tree/master/PTransE).

## XKE-TRUE explanations

XKE-TRUE learns a sparse logistic explainer for each relation using grounded training-graph
paths and binary predictions from a frozen teacher. A path records its relation IDs and edge directions.
The queried edge and its reverse are excluded from feature extraction. Search uses simple paths of at
most four hops and bounds partial paths and features per example. Use `--path-workers` to run independent path searches
concurrently on CPU and report their training and test timings. The default is eight workers. Use `--path-workers 1` for sequential search. The Kotlin API `runXkeTrue`
accepts a batched scoring function and `XkeTrueOptions` to configure those search limits.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunXkeTrue \
  --args="--model complex --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20 --seed 42 --explain 0,0,1"
```

The CLI defaults to ComplEx. Use `--model` to select another scalar triple scorer such as `transe`,
`distmult`, or `rotate`. Run `--help` for the complete list. The common runner determines whether
higher or lower scores indicate stronger predictions. Validation examples calibrate
per-relation score thresholds, with a pooled fallback for relations without both classes.
The explainer fits class-balanced logistic regression with L1/L2 regularization on training examples.
The test report includes fidelity to the teacher, accuracy and F1 against sampled labels, path and
explanation coverage, and explanation length. Up to two distinct head/tail corruptions are sampled
per positive by default, excluding known positives and duplicate negative examples across splits.
`--explain` is optional and prints the predicted probability, intercept, and signed path coefficients for one triple.
See the [XKE paper](https://arxiv.org/abs/1806.09504) and [authors' implementation](https://github.com/arthurcgusmao/XKE/tree/xke-master).

### Reusing a trained teacher

Use `--teacher-output teacher.params` to export the trained teacher and
`--teacher-input teacher.params` to load it in either XKE CLI without retraining the embedding model.
Use the same `--model`, training triples, and entity and relation ID mapping for both runs.
The explainers still calibrate the teacher on validation and fit a new explanation model.
`--teacher-input` also accepts checkpoints produced by `RunEmbedding --model-output` for supported teachers.

## XKE-PRED explanations

XKE-PRED uses a graph of teacher predictions as the source of relation-path features. For each
positive training or validation triple, it scores the Cartesian product of the head and tail
neighborhoods, keeping the original relation. Exact Euclidean search over the entity embedding
table includes the original entity in each neighborhood. Candidates are deduplicated and only
those accepted by the calibrated teacher become edges. Test triples are never seeds.
The resulting graph is used by the same sparse explainer as XKE-TRUE.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunXkePred \
  --args="--model complex --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0 --epochs 20 --neighbors 5 --path-workers 8"
```

The CLI reports the candidate and predicted-edge counts alongside the explanation metrics.
The Kotlin `runXkePred` API accepts custom nearest-neighbor and teacher-scoring functions.

## XKE evaluation on FB15k

The full XKE-TRUE runs trained each teacher on an RTX 6000 Ada for 20 epochs with seed 42.
The test set contains 59,071 positive triples and two sampled corruptions per positive. Fidelity
measures agreement with the teacher, and accuracy uses the positive and sampled-negative labels.
Path coverage counts examples with at least one extracted path. Rule coverage counts examples with
at least one path that has a nonzero learned weight.

| Explainer | Teacher | FB15k data | Test examples | Teacher accuracy | Fidelity | Accuracy | Fidelity F1 | Accuracy F1 | Path coverage | Rule coverage |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XKE-TRUE | ComplEx | Full | 177,213 | 93.19% | 91.38% | 95.09% | 86.92% | 92.73% | 92.55% | 78.51% |
| XKE-TRUE | TransE | Full | 177,213 | 92.44% | 91.63% | 94.68% | 87.78% | 92.18% | 92.55% | 78.76% |
| XKE-PRED | ComplEx | Smoke subset | 1,536 | 65.56% | 94.99% | 66.67% | 4.94% | 1.54% | 7.75% | 0.26% |

The XKE-PRED smoke run used two ComplEx training epochs and three nearest neighbors on a subset.
The teacher accepted 5,176 of 66,353 distinct candidate triples into the explanation graph.
The smoke metrics reflect this smaller dataset and shorter training budget.

A paired full FB15k XKE-TRUE benchmark used identical ComplEx scores and examples for both runs.
Eight CPU workers reduced path extraction from 399.09 s to 55.96 s (7.13×) and explainer fitting plus
test evaluation from 442.15 s to 104.23 s (4.24×). All test metrics matched.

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

## KGaP

The [KGaP](https://doi.org/10.1016/j.is.2026.102701) example runs graph learning,
layerwise prompt training, and filtered link prediction in Kotlin/DJL.
Place a Hugging Face BERT checkpoint under `backbones/encoder/` and a Llama
checkpoint under `backbones/decoder/`. Each directory needs `config.json`,
`tokenizer.json`, and either `model.safetensors` or the safetensors index
and all of its shards. Include `tokenizer_config.json` when the decoder defines
its special tokens there. The runner loads these files directly.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model kgap --train train.tsv --valid valid.tsv --test test.tsv --entities entities.tsv --relations relations.tsv --bundle backbones --model-output build/kgap/model.params"
```

The Kotlin API takes the description paths and the backbone directory in `KGaPRunOptions`.

```kotlin
import java.nio.file.Path
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.KGaPRunOptions
import jp.live.ugai.tugraph.demo.runEmbedding

val rankings = runEmbedding(
    EmbeddingRunOptions(
        model = "kgap",
        train = "train.tsv",
        valid = "valid.tsv",
        test = "test.tsv",
        epochs = 15,
        kgap = KGaPRunOptions(
            entityDescriptions = Path.of("entities.tsv"),
            relationDescriptions = Path.of("relations.tsv"),
            bundle = Path.of("backbones"),
            output = Path.of("build/kgap/model.params"),
            graphEpochs = 15,
        ),
    ),
)
```

The runner supports BERT with absolute position embeddings and GELU, and
Llama with standard or Llama 3 rotary embeddings and SiLU. It loads F32,
F16, and BF16 weights as FP32 tensors. Provision memory for the FP32 decoder
weights and the training activations.

The split format is zero-based `head relation tail`. Both description files
use `ID<TAB>description` with consecutive IDs. Entity descriptions also serve
as the decoder answer labels and must tokenize distinctly. Use `--graph-epochs`
for graph training and `--epochs` for prompt training. Use `--graph-batch-size`
to tune DKGL independently. It defaults to `--batch-size`, which also controls
prompt training, text encoding, and evaluation. Set `KGaPRunOptions.graphBatchSize`
for the same override from Kotlin. The shared Kotlin API
takes these settings through `EmbeddingRunOptions.kgap`. The positional
`TestKGaP` command also calls the shared runner.

DKGL uses training triples, their inverses, and self-loops. Its loss weights
observed links and detached top-1% confidence targets equally. Stage two
updates the prompt projector while holding the graph embeddings and Llama
weights fixed. Evaluation ranks complete dictionary answers by log likelihood
with known positives filtered across all splits. Head ranking scores the inverse relation.
With `--model-output`, the runner saves the projector and graph embeddings with a fingerprint
of the descriptions, decoder files, and prefix length. Legacy DJL NDList exports are also
readable. Their asset compatibility depends on supplying the original inputs. The default ConvE scorer and full dictionary
evaluation require substantial compute on benchmark-scale graphs.

## CompGCN

[CompGCN](https://arxiv.org/abs/1911.03082) learns entity and relation embeddings
jointly by passing composed messages over the training graph. Original edges,
inverse edges, and self-loops use separate weights. The default combines
circular correlation and a ConvE decoder. From Kotlin, use
`EmbeddingRunOptions.compgcn` to select subtraction or multiplication,
a TransE or DistMult decoder, additional graph layers, or relation bases.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model compgcn --train train.tsv --valid valid.tsv --test test.tsv --device gpu:0"
```

The runner trains on all-entity targets using binary cross-entropy with label
smoothing. It uses reciprocal queries for head prediction, and reuses the
trained graph encoding across evaluation batches.

Each training batch runs message passing over the entire training graph before
scoring that batch's queries. The runner caps the effective query batch size at
the configured `CompGCNRunOptions.batchSize` and at the candidate budget divided
by the entity count, rounded down to at least one query. The candidate budget
is 1,000,000 for ConvE and DistMult, and `max(1, 4_000_000 / dimension)` for
TransE because it creates a candidate-by-dimension distance tensor. With the
default ConvE setup, FB15k's 14,951 entities yield 66 queries per batch and about
4,148 full-graph encodings per epoch. Smaller batches reduce temporary
candidate memory and increase the number of graph encodings.

## HittER

[HittER](https://arxiv.org/abs/2008.12813) uses the training graph to encode
entity–relation pairs and contextualize each query with a second Transformer.
It trains reciprocal queries for head prediction and uses all entities in the
classification loss. The optional masked-entity recovery task shares the entity
embedding table with link prediction. HittER masks the target edge in training neighborhoods and uses only training
facts to construct context.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model hitter --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --device gpu:0"
```

The model defaults follow the authors' published FB15k-237 configuration with
a 3-layer entity encoder, a 6-layer context encoder, 8 heads, hidden size 320
and up to 50 neighbors. A batch of 512 original triples contributes both
prediction directions to one Adamax update. The schedule warms up over the
first 10% of updates and decays linearly afterwards. Half of the query entities
are masked during training. The default loss uses unsmoothed cross-entropy
without the optional entity-recovery loss, following the released configuration.
The runner checks validation MRR every five epochs and restores the best
validated parameters. With a shorter run, results are reported from the final
parameters. Evaluations use separately scored target triples and rounded mean
ranks for tied candidates.

The CLI defaults to the FB15k-237 profile and a 300-epoch limit. Use
`--hitter-profile wn18rr` for the authors' WN18RR profile, including 12
neighbors, label smoothing, and masked-entity recovery with a 500-epoch limit.
Use `--epochs` to override the limit. From Kotlin, pass `HittERRunOptions.wn18rr()`
as `EmbeddingRunOptions.hitter` and set `EmbeddingRunOptions.epochs` explicitly
for the desired training budget.

## CustomizE

The Kotlin/DJL implementation of the [CustomizE ComplEx variant](https://aclanthology.org/2025.coling-main.604.pdf)
uses frequency buckets, straight-through dimension selection, and per-dimension alignment.
It trains the selector and the ComplEx parameters on separate splits of each shuffled training epoch.
The outer update uses the paper's one-step approximation with a central finite difference for the mixed derivative.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model customize --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --dimensions 64,128,256,512,768 --batch-size 512"
```

Set the candidate dimensions and batch size through `CustomizERunOptions` in Kotlin.

```kotlin
import jp.live.ugai.tugraph.demo.CustomizERunOptions
import jp.live.ugai.tugraph.demo.EmbeddingRunOptions
import jp.live.ugai.tugraph.demo.runEmbedding

val rankings = runEmbedding(
    EmbeddingRunOptions(
        model = "customize",
        train = "train.tsv",
        valid = "valid.tsv",
        test = "test.tsv",
        epochs = 20,
        customize = CustomizERunOptions(
            dimensions = listOf(64, 128, 256, 512, 768),
            batchSize = 512,
        ),
    ),
)
```

The shared loader accepts zero-based triples in head, relation, tail order.
The Kotlin API takes dimensions and batch size through `EmbeddingRunOptions.customize`.
The positional `TestCustomizE` command also calls the shared runner and prints the selected dimension histogram.
The candidate embedding tables remain dense during optimization. The example uses the repository's DenseAdagrad optimizer.

## License

[Apache License 2.0](LICENSE).

## PairRE

[PairRE](https://arxiv.org/pdf/2011.03798) learns head and tail relation projections for normalized entity embeddings.

The training loop follows the [authors' Wikikg implementation](https://github.com/alipay/KnowledgeGraphEmbeddingsViaPairedRelationVectors_PairRE) for alternating head and tail corruption,
uniform negative sampling with replacement, detached self-adversarial weights, and frequency-weighted logistic loss.
The common runner converts `--epochs` to an update budget of `epochs × ceil(train size / batch size)`.
Two independently shuffled head and tail streams continue across those intervals. An interval can repeat or omit
individual triples, and partial batches can change its processed row count. Training uses a fixed Adam learning rate
and full-entity ranking over the selected splits.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model pairre --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --seed 42"
```

Use `--pairre-dimension` and `--batch-size` to override the defaults. Set the training options through `EmbeddingRunOptions.pairre` in Kotlin.

## TripleRE

[TripleRE](https://vixra.org/pdf/2112.0095v3.pdf) learns two relation projections and one translation.
The default is v1. Variant v2 adds a projection offset, and v3 applies equation (4) to normalized learned entity embeddings.

The training loop follows the [authors' Wikikg implementation](https://github.com/yulong-CSAI/TripleRE) for alternating head and tail corruption,
uniform negative sampling with replacement, detached self-adversarial weights, and frequency-weighted logistic loss.
The common runner uses an epoch budget, a fixed Adam learning rate, and full-entity ranking over the selected splits.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model triplere --triplere-variant v2 --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --seed 42"
```

Use `--triplere-dimension` and `--batch-size` to override the defaults. Set the training options and projection offset through `EmbeddingRunOptions.triplere` in Kotlin.

## AutoSF

[AutoSF](https://arxiv.org/pdf/1904.11682) learns entity and relation embeddings with a four-block bilinear
score. Select one of the score structures published in the [authors' implementation](https://github.com/LARS-research/AutoSF/blob/4d635dd4e7e97c7c50cf1230da59ed765707c79a/evaluate.py)
with `--autosf-profile`. Available profiles are `fb15k` (default), `fb15k-237`, `wn18`, `wn18rr`, and `yago3-10`.
Training uses full-entity softmax for both head and tail prediction, AdaGrad, and entity norm clipping.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model autosf --autosf-profile fb15k --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --seed 42"
```

Use `--autosf-dimension` to set the total embedding width to a positive multiple of four and `--batch-size`
to override the profile's batch size. Kotlin callers can set `EmbeddingRunOptions.autosf` with
`AutoSFRunOptions`, which also exposes the learning rate, decay, and relation regularization.

## TuckER

[TuckER](https://arxiv.org/pdf/1901.09590) trains with reciprocal relations and scores all candidate entities together.
The common runner reports head and tail MRR and Hits@1/3/10/100.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model tucker --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --seed 42"
```

Use `EmbeddingRunOptions.tucker` in Kotlin to set the embedding dimensions, dropout rates, learning rate,
decay, batch size, or label smoothing through `TuckERRunOptions`.

The runner caps the effective batch size using both the candidate score matrix
(one million FP32 values per batch) and the contracted relation matrices
(eight million FP32 values per batch). At least one query is processed at a
time. For example, 1,024 entity dimensions cap the batch at seven queries even
for a small graph.

## RESCAL

The standard RESCAL model follows the bilinear score in
[Loconte et al.](https://arxiv.org/pdf/2305.15944) and the
[authors' implementation](https://github.com/april-tools/gekcs/blob/ad53540/src/kbc/models.py#L232).
It shares one FP32 entity embedding table between both directions and learns a
full matrix for each relation. The runner uses Adagrad and full-vocabulary
conditional cross-entropy. It trains both head and tail prediction by default.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model rescal --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --seed 42"
```

Use `EmbeddingRunOptions.rescal` to configure rank, learning rate, batch size,
conditional targets including relation prediction, or optional F2/N3
regularization. The runner may reduce the effective batch size to limit
temporary candidate scores and relation matrices. Evaluation reports head and
tail MRR and Hits@1/3/10/100, with filtered ranking enabled by default.
