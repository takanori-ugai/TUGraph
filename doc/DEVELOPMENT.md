# Training and development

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

## Configuration

Shared hyperparameters are defined in [`Commons.kt`](../src/main/kotlin/jp/live/ugai/tugraph/Commons.kt).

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

- [`src/main/kotlin/jp/live/ugai/tugraph/`](../src/main/kotlin/jp/live/ugai/tugraph/) contains embedding models, data readers, shared configuration and runnable examples.
  - `train/` contains the trainer, losses, negative sampler and optimizer utilities, including `DenseAdagrad`.
  - `eval/` contains link prediction evaluators.
  - `demo/` contains shared dataset and trainer setup helpers.
  - The main Kotlin package also contains DJL transformer and embedding examples and fill-mask translators.
- [`src/test/kotlin/`](../src/test/kotlin/) contains JUnit tests for model scoring, training, evaluation, integration and regressions, including GPU memory usage.
- [`binder/`](../binder/) contains Binder environment configuration.

## Build, tests and static analysis

```sh
./gradlew build
./gradlew test
./gradlew detekt
./gradlew ktlintCheck
```

Tests use JUnit Jupiter and Gradle generates a JaCoCo coverage report after the test task. The GPU memory regression test requires CUDA and skips when no GPU is available. Detekt uses [`config/detekt.yml`](../config/detekt.yml), and the Gradle `check` task includes ktlint. [GitHub Actions](../.github/workflows/main.yml) runs the build on Ubuntu with JDK 17, 21 and 25.
