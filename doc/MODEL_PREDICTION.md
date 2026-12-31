# Model prediction guide

Run the examples from the repository root. See the [common CLI and Kotlin API](CLI.md)
for shared options and the [FB15k benchmark](BENCHMARKS.md#fb15k-benchmark) for model comparisons.
See [XKE explanations](XKE.md) for explaining model predictions.

## BoxE

[BoxE](https://arxiv.org/abs/2007.06267) supports binary triples through the shared
runner. The default uses L2 distance, uniform corruption that excludes known
training triples, 16 negatives, and Adam. The `BoxE` Kotlin constructor also
supports L1 distance and self-adversarial weighting through a positive temperature.

## TransD

The common runner uses [Fast-TransX TransD](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transD).
Training uses CPU workers. The DJL device selected by `--device` handles link prediction.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model transd --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --device cpu"
```

The CLI defaults to 100 dimensions in both spaces, eight workers, 100 batches
per epoch, 1000 epochs, learning rate 0.001, and margin 1. Workers sample with
replacement, corrupt the head or tail uniformly, and exclude known training
positives. They compute L1 hinge updates using the batch's fixed weights
and publish the shared updates after all workers finish. The training
constraints adjust the entity, relation, and projection parameters. Link
prediction scores the resulting projections directly with L1 distance.

The initializer uses truncated normal draws. Use `--transd-init-transe PATH`
for a TUGraph TransE or Fast TransE warm start with identity projections.
The checkpoint must match the training split and both embedding dimensions.
With this flag, the default width is 200 for existing checkpoints. Use
`--embedding-dim` to match a different width.

## TransH

The common runner uses [Fast-TransX TransH](https://github.com/thunlp/Fast-TransX/tree/62613dcd93ff7b0951824190673af073b2a5a988/transH).
CPU workers use fixed weights within each batch and publish the shared
updates at the batch barrier. They sample triples with replacement and
uniformly choose a corruption side while excluding known training positives.
After each update, the trainer constrains the touched entity and relation
embeddings to the unit ball and normalizes the relation's hyperplane normal
to unit length. Link prediction uses the L1 distance in that hyperplane.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model transh --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --device cpu"
```

The CLI defaults to 100 dimensions, 16 workers, 100 batches per epoch, 1000
epochs, learning rate 0.001, and margin 1. Use `--embedding-dim`, `--threads`,
`--batches-per-epoch`, `--learning-rate`, and `--margin` to change those settings.

## TransR

The common runner uses [Fast-TransX TransR](https://github.com/thunlp/Fast-TransX/tree/master/transR).
Training uses CPU workers. Use `--device` to select the DJL device for link prediction.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model transr --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --device cpu"
```

The common CLI defaults to 1000 epochs, 100 dimensions in each space, 8 threads,
100 batches per epoch, learning rate 0.001, and margin 1. Use `--embedding-dim` and
`--relation-dim` to set the two widths. Workers sample triples with replacement
and uniformly choose which side to corrupt while excluding training positives.
Each batch uses fixed weights for scoring and gradients and publishes its
updated weights after all workers finish. Link prediction uses the L1 distance
between the projected head plus the relation and the projected tail.

By default, TransR initializes the embeddings and projection matrices from a
truncated normal distribution. Pass `--transr-init-transe PATH` to initialize
from a TUGraph TransE or Fast TransE checkpoint and use identity projection
matrices. The checkpoint must use the same training data and ID mapping, and
its dimension must match both TransR widths.

## ComplEx

Run ComplEx with the authors' FB15k configuration by passing three TSV splits with a shared entity and relation ID mapping.

```sh
./gradlew execute --args="--model complex --train train.tsv --valid valid.tsv --test test.tsv --epochs 1000 --validation-interval 50"
```

This configuration uses 200 complex dimensions, standard normal initialization, AdaGrad with initial learning rate 0.5, and roughly 100 randomly sampled minibatches per epoch. Each positive is paired with 10 uniformly generated head or tail corruptions. The objective averages logistic loss across all triples and uses batch-local L2 regularization with weight 0.01. Validation checks filtered MRR every 50 epochs for at most 1,000 epochs and restores the best embeddings after the first check without improvement. Test output includes filtered MRR and Hits@1, Hits@3, and Hits@10. Select raw ranking with `--rank raw`, or save the trained model and reload it for a separate raw evaluation.

## Fast TransE

Fast TransE follows [Fast-TransX](https://github.com/thunlp/Fast-TransX/tree/master/transE)
with L1 distance, pairwise margin loss, and one filtered head or tail corruption
per sampled positive. It draws positives with replacement. Each worker performs
`floor(floor(training rows / batches) / workers) + 1` updates per batch, following
the reference's inclusive loop. Workers synchronize at the end of each batch.
Use `--batches-per-epoch` to set the number of batches (default 1).
The sampler selects a uniform rank among eligible corruptions and uses binary
search over sorted known IDs to recover the entity ID.
Each update projects only the affected rows.
Initialization follows Fast-TransX. Each coordinate is drawn from a zero-mean
normal distribution with standard deviation `1 / d`, truncated at
`±6 / sqrt(d)`. The Kotlin trainer draws directly from the normal
distribution and rejects out-of-range values. Entity rows outside the unit L2
ball are projected onto it at initialization. Relation rows are left as drawn.

```sh
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model transe --train train.tsv --test test.tsv --device cpu --epochs 20 --threads 8 --seed 42"
```

CPU workers share two FP32 arrays and lock the rows involved in an update in a
consistent order. Parallel updates may run in a different order between runs.
Use `--threads 1` with a fixed `--seed` for repeatable training. After training,
DJL uses the learned weights for the same head and tail ranking evaluator as
TransE. `--device` selects the DJL device for evaluation and model parameters.
Validation and test splits are evaluated after the final epoch. Use
`--model-output` to save, or `--model-input` and the same `--embedding-dim`
to restore a checkpoint. The `transe` model ID defaults to 200 dimensions and
writes the legacy TransE checkpoint format for TransD warm starts. To load an older 100-dimensional Fast TransE checkpoint, use
`--model transe --embedding-dim 100`.

### CPU benchmark

The README compares the main, FastTransX, and C++ TransE implementations on the
same FB15k subset at 200 dimensions and 20 epochs. [CPU and GPU results](BENCHMARKS.md#embedding-cpu-and-gpu-benchmark)

## DistMult

To run the DistMult FB15k protocol, provide three disjoint TSV splits in head, relation, tail order using the same ID mapping for all splits.

```sh
./gradlew execute --args="--model distmult --train train.tsv --valid valid.tsv --test test.tsv --epochs 100"
```

This run uses 100 dimensions, 100 epochs, 10 mini-batches per epoch and AdaGrad with an initial learning rate of 0.1. It reports head and tail ranking metrics separately. Use `--rank raw` for raw ranking. Filtered evaluation uses known facts from all three splits.

### DistMult with Matryoshka training

DistMult averages the margin losses at 16, 32, 64, and 128 dimensions with equal weight. Run `--model distmult-matryoshka` or set `EmbeddingRunOptions(model = "distmult-matryoshka", train = ...)` to evaluate all four widths from the same trained model. Use `--model distmult-128` for the 128-dimensional baseline. The CLI prints `totalDim` and the Kotlin API returns `totalEmbeddingDimension` on each ranking result.

## RotatE link prediction

Run the [RotatE](https://arxiv.org/pdf/1902.10197) benchmark workflow with
three disjoint TSV files containing `head relation tail` IDs. Use the same
dense, zero-based entity and relation mappings in all splits.

```sh
./gradlew execute --args="--model rotate --train train.tsv --valid valid.tsv --test test.tsv --epochs 30 --embedding-dim 500 --gamma 12 --temperature 1.0 --negatives 256 --batch-size 512 --learning-rate 0.0001"
```

The optional arguments are epochs, complex dimensions, score margin,
adversarial temperature, negatives per positive, batch size, and Adam
learning rate. The runner chooses the epoch with the highest filtered
validation MRR. Test ranks filter alternative true triples from all three
splits and report MR, MRR, and Hits@1/3/10. Without split arguments, the runner uses the bundled sample and reports training-data metrics.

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
Fast CP-N3 compacts the subject and predicate factors to their observed rows in each batch and
updates only those rows and their AdaGrad state. On the GPU, it packs triple and factor IDs into
one transfer and gathers both query factors from a shared buffer. The object factors still use
full-vocabulary cross-entropy. Run it with the `cp-n3` model ID.
See the [CPU and GPU benchmark](BENCHMARKS.md#cp-n3-benchmark-setup).

See [Lacroix et al. (2018)](https://proceedings.mlr.press/v80/lacroix18a.html) for the objective and experimental settings.

## Fast LineaRE

LineaRE uses separate relation slopes for head and tail embeddings and a relation bias. The common trainer
uses Adam, entity L2 regularization, and self-adversarial weighting of head or tail corruptions. The
default margin, sampling temperature, and softplus beta are 15, 1, and 1.25. See the
[LineaRE paper](https://arxiv.org/abs/2004.10037).

The defaults are 200 dimensions, 128 negatives per positive, and 128 triples per batch. Configure them
with `--embedding-dim`, `--negatives`, and `--batch-size`, or pass `LineaRERunOptions` to the Kotlin runner.

Use `--model lineare` to reuse the fixed entity and relation terms
across the positive and negative scores when a batch corrupts one side.
Fast LineaRE uses the same initialization, negative sampling, loss,
regularization, and Adam updates as LineaRE. Batches containing
corruptions on both sides use ordinary triple scoring.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model lineare --train train.tsv --test test.tsv --embedding-dim 200 --epochs 20 --device gpu:0 --seed 42"
```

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
takes these settings through `EmbeddingRunOptions.kgap`. Use `--test-only true` to report only test rankings.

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
The CLI prints the selected dimension histogram after the ranking results.
The candidate embedding tables remain dense during optimization. The example uses the repository's DenseAdagrad optimizer.

## AdaE

[AdaE](https://doi.org/10.1109/TKDE.2025.3566270) learns an integer prefix length
from 1 to the maximum embedding dimension for each entity. The picker combines
frequency buckets and entity embeddings and uses straight-through Gumbel softmax
during training. A shared ComplEx table supplies the prefixes. Remaining
coordinates are padded with the mean of the corresponding initial embedding.

```sh
./gradlew run --args="--model adae --train train.tsv --valid valid.tsv --test test.tsv --epochs 30 --seed 42 --embedding-dim 256"
```

The Kotlin API accepts `EmbeddingRunOptions(model = "adae", adae = AdaERunOptions())`.
The runner uses the paper's first-order bilevel approximation, alternating
AdaGrad updates over separate 80/20 subsets of training triples. It uses
one-vs-all cross-entropy for head and tail queries. The CLI reports filtered
or raw rankings and the distribution of selected dimensions. Use
`--model-output` to save a checkpoint and `--model-input` to evaluate it with
the same training split, vocabulary, and maximum dimension.

## PairRE

[PairRE](https://arxiv.org/pdf/2011.03798) learns head and tail relation projections for normalized entity embeddings.

The training loop follows the [authors' Wikikg implementation](https://github.com/alipay/KnowledgeGraphEmbeddingsViaPairedRelationVectors_PairRE) for alternating head and tail corruption,
uniform negative sampling with replacement, detached self-adversarial weights, and frequency-weighted logistic loss.
The common runner converts `--epochs` to an update budget of `epochs × ceil(train size / batch size)`.
Two independently shuffled head and tail streams continue across those intervals. An interval can repeat or omit
individual triples, and partial batches can change its processed row count. Training uses a fixed Adam learning rate
and full-entity ranking over the selected splits.

Fast PairRE scores the positive and its corruptions together, reusing the fixed entity's projected
embedding and the relation projections. It normalizes a shared entity table once per training step
and uses a compact table for sparse batches. The CLI selects this implementation with `--model pairre`.
See the [CPU and GPU benchmark](BENCHMARKS.md#pairre-benchmark-setup).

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
Fast TripleRE normalizes each shared entity row once per batch and broadcasts the fixed
endpoint and relation terms across corruptions. This training path handles v1, v2, and v3
through the same `triplere` model ID. See the [CPU and GPU benchmark](BENCHMARKS.md#triplere-benchmark-setup).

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
Fast TuckER contracts the core tensor and applies relation dropout per query.
On CPU and GPU, it computes full-vocabulary binary cross-entropy from sparse
positive indices and a uniform label-smoothing term.
On PyTorch, it builds the logit gradient from sigmoid scores, corrects the
positive positions, and passes the resulting gradient directly to backpropagation.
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

## Fast RESCAL

The standard RESCAL model follows the bilinear score in
[Loconte et al.](https://arxiv.org/pdf/2305.15944) and the
[authors' implementation](https://github.com/april-tools/gekcs/blob/ad53540/src/kbc/models.py#L232).
It shares one FP32 entity embedding table between both directions and learns a
full matrix for each relation. The runner uses Adagrad and full-vocabulary
conditional cross-entropy. It trains both head and tail prediction by default.

Use `EmbeddingRunOptions.rescal` to configure rank, learning rate, batch size,
conditional targets including relation prediction, or optional F2/N3
regularization. The runner may reduce the effective batch size to limit
temporary candidate scores and relation matrices. Evaluation reports head and
tail MRR and Hits@1/3/10/100, with filtered ranking enabled by default.

Fast RESCAL uses the same bilinear score, initialization, full-vocabulary
conditional cross-entropy, and AdaGrad update as standard RESCAL. It gathers
the relation matrices used in each batch and computes their gradients and
AdaGrad updates in a compact table. All candidate entities still participate
in head and tail training. Relation prediction uses the full relation table.

```bash
./gradlew execute -PmainClass=jp.live.ugai.tugraph.RunEmbedding \
  --args="--model rescal --train train.tsv --valid valid.tsv --test test.tsv --epochs 20 --seed 42 --device cpu"
```

Fast RESCAL accepts `--embedding-dim`, `--batch-size`, and `--learning-rate`.
The defaults are 100 dimensions, a requested batch size of 1000, and
learning rate 0.1. Use `EmbeddingRunOptions.rescal` to configure training in
Kotlin. A RESCAL checkpoint can be loaded with `--model rescal`
and the matching embedding dimension. Checkpoints saved under the former
Fast RESCAL or Fast LineaRE ID can be loaded with the corresponding current ID.

[RESCAL CPU and GPU benchmark](BENCHMARKS.md#rescal-benchmark-setup)
