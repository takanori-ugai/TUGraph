# XKE explanations

Run the examples from the repository root. See the [model list](MODELS.md) and [CLI guide](CLI.md) for training a teacher model.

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
