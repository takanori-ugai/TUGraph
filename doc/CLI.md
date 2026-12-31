# Common CLI and Kotlin API

## Command syntax

Pass the options as one Gradle `--args` string. Inside the string, use space-separated
`--option value` pairs. Specify `--model` once, using the ID in the
[model catalog](MODELS.md). The option pairs can appear in any order.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model rotate --train train.tsv --valid valid.tsv --test test.tsv --device cpu --epochs 10"
```

To list the available models and options, run:

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding --args="--help"
```

## Common options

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

## Model-specific options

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
| [`adae`](MODEL_PREDICTION.md#adae) | `--embedding-dim` | Maximum ComplEx dimension. Defaults to 256. |
| [`adae`](MODEL_PREDICTION.md#adae) | `--batch-size` | Requested batch size. Defaults to 1024 and is capped by the candidate score budget. |
| [`adae`](MODEL_PREDICTION.md#adae) | `--learning-rate` | AdaGrad learning rate for the embeddings and picker. Defaults to 0.1. |
| [`adae`](MODEL_PREDICTION.md#adae) | `--adae-picker-interval` | Number of embedding updates between picker updates. Defaults to 2. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--entities`, `--relations`, `--bundle` | Required paths to the entity and relation description files and to the backbone directory. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--graph-scorer` | `conve` (default) or `transe`. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--graph-epochs`, `--graph-batch-size` | Graph-training epochs (15) and batch size (defaults to `--batch-size`). |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--batch-size` | Batch size for text encoding, prompt training, and evaluation. Defaults to 8. |
| [`kgap`](MODEL_PREDICTION.md#kgap) | `--clusters`, `--width`, `--prefix-length` | Graph clusters (2), graph embedding width (200), and prompt prefix length (10). |

## Save or load a model

### Train and save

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

### Load and evaluate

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

## Kotlin API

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

- [data/sample.csv](../data/sample.csv) is the headerless CSV dataset used by most model demos. `CsvToNdarray` reads it as an array of shape `(number of triples, 3)`.
- [data/ex/train2id-hrt.txt](../data/ex/train2id-hrt.txt) can be passed to `RunEmbedding --model transe --train data/ex/train2id-hrt.txt`. `TsvToNdarray` reads whitespace-separated triples in the same order and skips an optional single-integer count header by default.
- `data/ex/` also contains entity and relation ID mappings and the original `train2id.txt`. The `train2id.txt` files use head, tail, relation order and must be reordered before passing them to the triple readers.

Example CSV rows

```csv
2,0,1
2,1,3
0,0,1
```

The demos derive entity and relation counts from the maximum IDs plus one. By default, they train on the selected input dataset and report ranking metrics on those same triples. DistMult also accepts separate FB15k splits.
