# Embedding benchmarks

<a id="transe-and-transr-cpu-benchmark"></a>

<a id="transe-and-transr-cpu-and-gpu-benchmark"></a>

<a id="transe-transd-and-transr-cpu-and-gpu-benchmark"></a>

<a id="transe-transd-transr-and-transh-cpu-and-gpu-benchmark"></a>

## Embedding CPU and GPU benchmark

All configurations trained from scratch for **20 epochs** using the same FB15k subset.
The FP32 embedding width was 200 except for TripleRE v3, which used three
200-dimensional entity components. The hinge-loss models used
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
| CP-N3 TUGraph `FastTransX` (`b6f3b50`), CPU (PyTorch 2.16.0) | 155.892 | 0.213 | 0.05359 | 3.32% | 8.20% | 21.48% |
| Fast CP-N3 TUGraph `FastTransX`, CPU (PyTorch 2.16.0) | 81.158 | 0.232 | 0.05359 | 3.32% | 8.20% | 21.48% |
| CP-N3 TUGraph `FastTransX` (`b6f3b50`), GPU (PyTorch 2.16.0) | 13.612 | 0.160 | 0.04665 | 2.73% | 7.81% | 21.09% |
| Fast CP-N3 TUGraph `FastTransX`, GPU (PyTorch 2.16.0) | 13.312 | 0.159 | 0.04665 | 2.73% | 7.81% | 21.09% |
| TripleRE v1 TUGraph `FastTransX` (`2e807aa`), CPU (PyTorch 2.16.0) | 361.242 | 10.347 | 0.13084 | 7.81% | 23.63% | 45.70% |
| Fast TripleRE v1 TUGraph `FastTransX`, CPU (PyTorch 2.16.0) | 108.429 | 15.485 | 0.13548 | 8.59% | 22.66% | 45.70% |
| TripleRE v1 TUGraph `FastTransX` (`2e807aa`), GPU (PyTorch 2.16.0) | 9.794 | 0.344 | 0.13432 | 8.59% | 23.24% | 44.92% |
| Fast TripleRE v1 TUGraph `FastTransX`, GPU (PyTorch 2.16.0) | 3.715 | 0.382 | 0.13446 | 8.40% | 22.66% | 45.51% |
| TripleRE v2 TUGraph `FastTransX` (`2e807aa`), CPU (PyTorch 2.16.0) | 391.387 | 14.346 | 0.08709 | 2.34% | 21.09% | 40.23% |
| Fast TripleRE v2 TUGraph `FastTransX`, CPU (PyTorch 2.16.0) | 95.607 | 13.960 | 0.08642 | 2.34% | 21.68% | 39.84% |
| TripleRE v2 TUGraph `FastTransX` (`2e807aa`), GPU (PyTorch 2.16.0) | 9.958 | 0.341 | 0.09176 | 2.73% | 21.88% | 39.45% |
| Fast TripleRE v2 TUGraph `FastTransX`, GPU (PyTorch 2.16.0) | 3.793 | 0.381 | 0.09316 | 3.12% | 21.68% | 39.45% |
| TripleRE v3 TUGraph `FastTransX` (`2e807aa`), CPU (PyTorch 2.16.0) | 896.493 | 27.974 | 0.06422 | 0.39% | 18.36% | 31.05% |
| Fast TripleRE v3 TUGraph `FastTransX`, CPU (PyTorch 2.16.0) | 338.118 | 28.673 | 0.06423 | 0.39% | 18.55% | 31.84% |
| TripleRE v3 TUGraph `FastTransX` (`2e807aa`), GPU (PyTorch 2.16.0) | 18.888 | 0.561 | 0.06317 | 0.39% | 17.58% | 30.66% |
| Fast TripleRE v3 TUGraph `FastTransX`, GPU (PyTorch 2.16.0) | 6.746 | 0.601 | 0.06252 | 0.39% | 17.19% | 30.66% |
| TuckER TUGraph `FastTransX` (`c4bb24a`), CPU (PyTorch 2.16.0) | 565.656 | 0.214 | 0.03199 | 1.37% | 6.64% | 16.99% |
| Fast TuckER TUGraph `FastTransX`, CPU (PyTorch 2.16.0) | 565.645 | 0.227 | 0.03993 | 2.15% | 7.42% | 17.19% |
| TuckER TUGraph `FastTransX` (`c4bb24a`), GPU (PyTorch 2.16.0) | 32.403 | 0.112 | 0.03731 | 1.95% | 7.03% | 16.80% |
| Fast TuckER TUGraph `FastTransX`, GPU (PyTorch 2.16.0) | 17.450 | 0.127 | 0.03575 | 1.95% | 7.03% | 16.99% |

Each row reports one run with seed 42 except where a repeat count is noted. The earlier CPU runs used eight physical cores of an
Intel Xeon w5-3535X. The Kotlin and C++ benchmark processes used disjoint sets of cores
and could overlap. The TransE, TransD, TransR, TransH, RESCAL, and LineaRE
Kotlin runs used JDK 21 with DJL and PyTorch 2.7.1 on CPU or PyTorch 2.5.1
with CUDA 12.4 on an NVIDIA RTX 6000 Ada. The PairRE, CP-N3, TripleRE, and TuckER setups are described below.
Fast TransE, TransD, TransR, and TransH train with CPU workers and transfer weights to the GPU for link prediction
when that device is selected. Each hybrid row is an independent run.
Fast RESCAL and Fast LineaRE use the selected device for both phases.
The Fast-TransX C++ sources were built with GCC 11.4 using
`-O3 -march=native -pthread`.

Kotlin training time includes parameter initialization and training setup.
The PairRE, CP-N3, TripleRE, and TuckER rows also include reading the TSVs. C++ training time
includes input preparation and initialization. The C++ training loops alone took 0.162 s for TransE, 4.664 s for TransD, 73.994 s for TransR, and 2.843 s for TransH. Prediction time excludes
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

### CP-N3 benchmark setup

Both CP-N3 implementations use reciprocal triples, all entity candidates, and N3
regularization with weight 0.05. The comparison uses rank 200, batch size 100,
and AdaGrad with learning rate 0.01. The initial baseline CPU run with the default
learning rate of 0.1 reached a non-finite loss. All four reported runs use 0.01.
The CPU comparison uses four physical Xeon w5-3535X cores. The GPU comparison
uses one RTX 6000 Ada with CUDA 13.2. All four runs use PyTorch 2.16.0.
Training and setup time includes reading the TSVs and excludes JVM and PyTorch
engine startup.


#### CP-N3 GPU profile

Nsight Systems 2025.5.2 traced CUDA runtime calls and NVTX ranges on the same
RTX 6000 Ada and PyTorch 2.16.0 setup. This profile covers 800 batches from
epochs 2 and 3, after warming up for one epoch. Times are means per batch.
Host elapsed includes dispatch and waits. Kernel time sums the durations
of GPU kernels launched in each phase. The two columns measure overlapping
work on different timelines.

| Phase | Baseline host (µs) | Fast host (µs) | Baseline kernels (µs) | Fast kernels (µs) |
| --- | ---: | ---: | ---: | ---: |
| Batch preparation and factor gathers | 43.8 | 173.9 | 0.0 | 6.4 |
| Forward scoring and N3 penalty | 441.0 | 421.3 | 71.6 | 58.3 |
| Full-vocabulary loss | 95.5 | 112.8 | 13.3 | 14.1 |
| Loss readback | 52.8 | 61.3 | 0.0 | 0.0 |
| Backward | 881.2 | 893.0 | 177.3 | 164.0 |
| AdaGrad update and gradient clearing | 493.5 | 406.0 | 206.1 | 92.6 |

Backward was the largest host phase for Fast CP-N3. It still launches
60 kernels per batch, including two GEMMs for the full-vocabulary
gradients. The compact updates cut AdaGrad kernel time by 113.5 µs per
batch, but preparing the compact batches added 130.1 µs of host time.
The Fast path launched 112 kernels per batch overall, compared with 108
for the baseline. The loss scalar readback added one host synchronization
per batch in both implementations. This trace explains the small change
in uninstrumented GPU time despite the reduction in AdaGrad kernel work.


#### Packed GPU batch preparation

The GPU path combines triple IDs and selected factor IDs in one upload. It
stores the subject and predicate factors in one query-factor buffer so that
each batch gathers and updates them together. The CPU path keeps separate
compact factors. The same corpus, rank, batch size, and learning rate were
used for both GPU paths.

| Measurement | Separate uploads | Packed upload |
| --- | ---: | ---: |
| Batch preparation (µs/batch) | 172.85 | 131.01 |
| CUDA stream synchronizations during preparation (per batch) | 3 | 1 |
| CUDA kernel launches (per batch) | 112 | 102 |
| Training and setup, 20 epochs (s) | 12.963 | 10.082 |

Batch preparation is the median of three 800-batch trace averages.
Training and setup is the median of three separate runs without Nsight.
Filtered test metrics were identical in all six unprofiled GPU runs.


### TripleRE benchmark setup

The TripleRE comparison uses 200-dimensional relation components, batch size
512, 128 negatives per positive, margin 6, adversarial temperature 1, and Adam
at learning rate 0.001. For v3, the entity width is 600 across three components.
Both implementations use the same alternating
head and tail corruption streams and full-entity filtered ranking. The CPU
comparison uses four physical Xeon w5-3535X cores. The GPU comparison uses one
RTX 6000 Ada with CUDA 13.2. All runs use PyTorch 2.16.0. For these rows, training
and setup includes reading the TSVs and excludes JVM and engine startup. The GPU
timings come from a dedicated device. CPU timings use separate four-core CPU sets
on a shared host.

### TuckER benchmark setup

Both implementations ran with DJL 0.41.0 and PyTorch 2.16.0, using FP32
200-dimensional entity and relation embeddings, reciprocal queries, and
full-vocabulary binary cross-entropy. The effective batch size was 66
queries. Adam used a learning rate of 0.003 and an epoch decay of 0.99.
The input, relation, and output dropout rates were 0.2, 0.2, and 0.3, with
label smoothing set to zero.

Both CPU runs used the same four pinned physical cores and four PyTorch
threads. The GPU runs used CUDA 13.2 on the same RTX 6000 Ada with no
concurrent training on that GPU. Timing starts after engine
startup and splits immediately before logging the final training loss.
The prediction interval includes constructing the known-positive filter.
Fast TuckER uses sparse positive labels, contracts each query independently,
and explicitly computes the BCE logit gradient on PyTorch. The Fast TuckER GPU
row averages two runs with the same seed and identical ranking metrics.
In the same comparison session, the previous Fast GPU path with automatic BCE
differentiation averaged 18.279 s for training and setup over two runs and had
filtered MRR 0.03731.

## FB15k benchmark

These runs used the full FB15k splits (483,142 train, 50,000 validation, and 59,071 test triples),
a 20-epoch training budget, and seed 42. Each metric averages filtered head and tail predictions on
the test split. Filtering uses known positives from all three splits. A dash indicates an unreported metric.

The Fast rows use DJL 0.41.0 and PyTorch 2.16.0 with CUDA 13.2 on an NVIDIA RTX 6000 Ada.
Fast TransE, TransD, TransR, and TransH train with eight CPU workers and evaluate on the GPU.
The TransD and TransR warm-start rows use the same 200-dimensional Fast TransE
checkpoint listed in this table. TransR initializes its projection matrices to
identity. Fast PairRE, RESCAL, and LineaRE train and evaluate on the GPU.
Fast CP-N3 trains and evaluates on the GPU at rank 200, with batch size 100,
AdaGrad learning rate 0.1, and N3 regularization weight 0.05.

AdaE used DJL 0.41.0 and PyTorch 2.16.0 with CUDA 13.2 on an NVIDIA RTX 6000 Ada.
It used the first-order bilevel update, one-vs-all cross-entropy, and AdaGrad
with a learning rate of 0.1 and an effective batch size of 267 (requested 1,024).
The picker selected 40 dimensions for all 14,951 entities in this run.

Fast TripleRE used DJL 0.41.0 and PyTorch 2.16.0 with CUDA 13.2 on an NVIDIA RTX 6000 Ada.
The training settings used 128 negatives per positive, batch size 512, margin 6,
adversarial temperature 1, and Adam with a learning rate of 0.0005.

| Model | MRR | Hits@1 | Hits@3 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdaE (maximum 256 dimensions) | 0.60727 | 52.10% | 65.69% | 76.47% | 90.34% |
| Fast LineaRE (200 dimensions) | 0.60074 | 49.44% | — | 78.25% | 91.13% |
| Fast RESCAL (rank 200) | 0.59591 | 49.28% | 65.59% | 78.95% | 93.80% |
| Fast PairRE (200 dimensions) | 0.56105 | 43.50% | — | 77.10% | 91.45% |
| Fast TripleRE v1 | 0.54953 | 43.55% | 62.16% | 75.12% | 90.61% |
| Fast CP-N3 (rank 200) | 0.53576 | 43.07% | 59.85% | 72.07% | 89.39% |
| Fast TripleRE v3 | 0.53103 | 40.08% | 61.80% | 75.58% | 91.00% |
| TuckER | 0.51261 | 40.58% | 57.45% | 70.44% | 88.88% |
| Fast TripleRE v2 | 0.51010 | 37.78% | 59.62% | 73.98% | 90.38% |
| BoxE | 0.47028 | 35.66% | — | 68.33% | 90.73% |
| HittER (gradient reset, 700-epoch LR schedule) | 0.41908 | 31.18% | 46.94% | 62.60% | 85.30% |
| ConvKB | 0.41231 | 29.02% | — | 64.89% | 85.82% |
| CompGCN | 0.40615 | 30.02% | 45.95% | 60.13% | 82.68% |
| HyperComplEx (FP32) | 0.38755 | 25.86% | — | 64.05% | 90.39% |
| Fast TransD (200 dimensions, TransE initialization) | 0.35341 | 22.66% | — | 58.67% | 85.18% |
| Fast TransR (200 dimensions, TransE initialization) | 0.35102 | 22.50% | — | 58.22% | 85.03% |
| RotatE | 0.34773 | 24.19% | 39.93% | 54.34% | 78.42% |
| Fast TransE (200 dimensions) | 0.31623 | 20.38% | — | 52.34% | 80.01% |
| ConvE | 0.30002 | 21.23% | — | 47.25% | 70.78% |
| ComplEx | 0.28986 | 18.47% | — | 49.36% | 78.08% |
| Fast TransH (200 dimensions) | 0.28965 | 18.51% | — | 48.32% | 76.24% |
| DistMult | 0.25066 | 15.75% | — | 43.39% | 73.93% |
| RotatE Matryoshka | 0.24215 | 15.75% | 27.48% | 40.34% | 65.85% |
| QuatE | 0.22830 | 14.50% | — | 38.68% | 66.55% |
| HolE | 0.22060 | 13.46% | — | 39.31% | 73.29% |
| QuatE Matryoshka | 0.21835 | 13.69% | — | 37.69% | 67.13% |
| AutoSF | 0.21711 | 14.80% | 23.66% | 35.27% | 60.65% |
| Fast TransR (100 dimensions) | 0.16803 | 10.91% | — | 28.23% | 56.03% |
| CustomizE | 0.12275 | 7.40% | 12.66% | 21.45% | 49.13% |

Fast TripleRE v3 uses 600-dimensional entity embeddings. The v1 and v2 runs use 200 dimensions.

### Evaluations in progress

Snapshot from 2026-12-28 (JST).

- **KGaP** completed 20/20 graph training epochs and 16/20 prompt training epochs.

## WN18 benchmark

The [OpenKE WN18 splits](https://github.com/thunlp/OpenKE/tree/64c4ec8157abfc39112772e9825a349091da45f1/benchmarks/WN18)
contain 141,442 training, 5,000 validation, and 5,000 test triples over 40,943
entities and 18 relations. The numeric triples were reordered from head–tail–relation
to head–relation–tail. Each run used a 20-epoch training budget and seed 42.
Metrics average filtered head and tail predictions on the test split, using known
positives from all three splits.

These runs used DJL 0.41.0 and PyTorch 2.16.0 with CUDA 13.2 on NVIDIA RTX 6000
Ada GPUs. Fast TransE, TransD, TransR, and TransH trained with eight CPU workers
and evaluated on the GPU. The TransD and 200-dimensional TransR runs used the
WN18 Fast TransE checkpoint from this table. Fast TripleRE v3 used 600 dimensions,
and v1 and v2 used 200.
CP-N3 used learning rate 0.1 and N3 weight 0.05. Its
candidate cap reduced the requested batch size of 100 to 48. AutoSF used the
WN18 profile. HittER used its WN18RR training profile on these WN18 splits.
Other settings follow the corresponding model defaults.

AdaE used DJL 0.41.0 and PyTorch 2.16.0 with CUDA 13.2 on an NVIDIA RTX 6000 Ada.
It used the first-order bilevel update, one-vs-all cross-entropy, and AdaGrad
with a learning rate of 0.1 and an effective batch size of 97 (requested 1,024).
The picker selected 40 dimensions for all 40,943 entities in this run.

Fast TripleRE used DJL 0.41.0 and PyTorch 2.16.0 with CUDA 13.2 on an NVIDIA RTX 6000 Ada.
The training settings used 128 negatives per positive, batch size 512, margin 6,
adversarial temperature 1, and Adam with a learning rate of 0.0005.

| Model | MRR | Hits@1 | Hits@3 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast CP-N3 (rank 200) | 0.94470 | 94.05% | 94.73% | 95.27% | 96.10% |
| Fast RESCAL (rank 200) | 0.94328 | 93.76% | 94.71% | 95.27% | 96.01% |
| TuckER | 0.94157 | 93.61% | 94.62% | 94.96% | 95.77% |
| AdaE (maximum 256 dimensions) | 0.94121 | 93.98% | 94.16% | 94.36% | 94.88% |
| HyperComplEx (FP32) | 0.93519 | 92.53% | 94.42% | 94.88% | 95.55% |
| Fast TripleRE v1 | 0.92479 | 91.24% | 93.45% | 94.47% | 95.65% |
| BoxE | 0.90763 | 88.08% | 92.94% | 94.95% | 96.41% |
| Fast PairRE (200 dimensions) | 0.86488 | 81.13% | 91.13% | 94.70% | 96.62% |
| Fast LineaRE (200 dimensions) | 0.85692 | 82.21% | 88.39% | 91.45% | 94.24% |
| DistMult | 0.78964 | 70.33% | 86.56% | 91.76% | 94.54% |
| AutoSF (WN18 profile) | 0.77974 | 70.21% | 83.73% | 91.66% | 96.24% |
| ConvKB | 0.75078 | 63.43% | 85.66% | 92.79% | 94.86% |
| CompGCN | 0.66788 | 51.91% | 79.13% | 91.77% | 96.20% |
| CustomizE | 0.60834 | 51.11% | 66.46% | 79.19% | 92.20% |
| QuatE | 0.57524 | 53.97% | 59.43% | 63.74% | 73.09% |
| Fast TripleRE v3 | 0.56570 | 33.28% | 77.94% | 90.98% | 96.59% |
| QuatE Matryoshka | 0.55920 | 51.36% | 58.03% | 64.29% | 75.94% |
| HolE | 0.49248 | 41.16% | 53.31% | 64.05% | 81.73% |
| Fast TripleRE v2 | 0.47044 | 18.13% | 72.86% | 91.07% | 96.91% |
| ConvE | 0.42688 | 26.60% | 52.99% | 72.60% | 89.36% |
| Fast TransR (200 dimensions, TransE initialization) | 0.40921 | 6.04% | 74.31% | 87.56% | 93.53% |
| Fast TransE (200 dimensions) | 0.39543 | 6.87% | 70.39% | 84.69% | 91.90% |
| Fast TransD (200 dimensions, TransE initialization) | 0.29615 | 4.74% | 51.47% | 65.59% | 74.10% |
| ComplEx | 0.13558 | 6.96% | 13.83% | 26.22% | 67.03% |
| RotatE | 0.09871 | 6.52% | 10.43% | 16.16% | 34.11% |
| Fast TransH (200 dimensions) | 0.07288 | 4.58% | 7.81% | 12.42% | 25.42% |
| RotatE Matryoshka | 0.06604 | 3.87% | 6.90% | 11.79% | 27.33% |
| Fast TransR (100 dimensions) | 0.01965 | 0.94% | 1.69% | 4.19% | 10.87% |
| HittER (WN18RR profile) | 0.01140 | 0.36% | 1.15% | 2.39% | 7.74% |

## KGRC4SI-RDF 5.0.0 event-link benchmark

The [evaluation splits and IRI mappings](../data/benchmarks/kgrc4si-500) are included in the repository.

The [KGRC4SI-RDF 5.0.0 release](https://github.com/KnowledgeGraphJapan/KGRC-RDF/releases/tag/5.0.0)
was evaluated as a transductive link-prediction task. All 706 scene files contributed
to the graph. We collected the objects of `vh2kg:hasEvent` and retained distinct
asserted IRI triples with one of these events as subject or object. The graph has
7,207 events, 64,654 triples, 23,643 entities, and 10 relations.

The seed-42 triple split contains 51,724 training, 6,465 validation, and 6,465
test triples. Before shuffling, triples were deduplicated and sorted by
subject, predicate, and object IRI. The split keeps at least one occurrence
of every entity and relation in training. The test set covers nine relations.
Scene triples can occur across splits. The test metrics average filtered head and tail rankings
against all 23,643 entities, using known positives from all three splits.

Runs used a 20-epoch budget, seed 42, DJL 0.41.0, and PyTorch 2.16.0 with CUDA 13.2
on NVIDIA RTX 6000 Ada GPUs. Fast TransE, TransD, TransR, and TransH use CPU
training and GPU evaluation. TransD and the 200-dimensional TransR warm-start
from the Fast TransE checkpoint on this split. Fast TripleRE v1 and v2 use 200
dimensions and v3 uses three 200-dimensional components. Fast CP-N3 uses a
learning rate of 0.1 and an N3 weight of 0.05. AutoSF and HittER use the profiles
listed in the table. RotatE and HittER restore the best validation checkpoint
within the training budget. ComplEx uses its default fixed-epoch training.
The other settings follow the model defaults.

| Model | MRR | Hits@1 | Hits@3 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast TripleRE v3 | 0.41156 | 27.55% | 52.25% | 65.34% | 78.20% |
| Fast PairRE (200 dimensions) | 0.37400 | 27.08% | 41.68% | 59.61% | 75.68% |
| Fast RESCAL (rank 200) | 0.35589 | 27.85% | 38.93% | 49.91% | 71.73% |
| Fast TripleRE v2 | 0.28251 | 16.09% | 29.37% | 59.65% | 74.09% |
| CompGCN | 0.28137 | 21.52% | 30.34% | 41.21% | 64.74% |
| Fast CP-N3 (rank 200) | 0.27931 | 21.31% | 30.36% | 40.28% | 63.23% |
| Fast TransD (200 dimensions, TransE initialization) | 0.25686 | 14.28% | 33.14% | 48.22% | 61.79% |
| Fast TuckER | 0.24376 | 18.69% | 26.37% | 34.83% | 54.80% |
| Fast TransR (200 dimensions, TransE initialization) | 0.24002 | 12.68% | 31.73% | 45.92% | 63.25% |
| PTransE | 0.21842 | 19.20% | 23.29% | 26.18% | 30.97% |
| BoxE | 0.21406 | 17.69% | 22.95% | 28.40% | 37.31% |
| HyperComplEx (FP32) | 0.21141 | 15.58% | 23.14% | 30.83% | 52.31% |
| ConvKB | 0.20945 | 9.22% | 29.38% | 43.58% | 56.54% |
| Fast TransE (200 dimensions) | 0.20841 | 12.22% | 25.51% | 38.49% | 51.11% |
| ConvE | 0.19085 | 15.16% | 20.29% | 26.33% | 40.67% |
| AutoSF (FB15k profile) | 0.17463 | 11.63% | 19.54% | 29.23% | 46.03% |
| AdaE (maximum 256 dimensions) | 0.15348 | 10.73% | 17.39% | 23.50% | 38.41% |
| DistMult | 0.14820 | 9.55% | 16.09% | 24.85% | 48.07% |
| Fast TripleRE v1 | 0.14033 | 10.26% | 16.11% | 20.93% | 27.27% |
| Fast LineaRE (200 dimensions) | 0.12634 | 7.57% | 16.06% | 21.18% | 34.34% |
| Fast TransH (200 dimensions) | 0.12013 | 7.67% | 14.57% | 19.77% | 25.93% |
| Fast TransR (100 dimensions) | 0.10455 | 5.16% | 13.95% | 19.27% | 24.50% |
| HittER (WN18RR profile) | 0.08831 | 5.46% | 9.83% | 16.27% | 22.88% |
| CustomizE | 0.04338 | 2.58% | 4.59% | 7.63% | 16.11% |
| RotatE | 0.04057 | 1.35% | 3.94% | 10.78% | 20.45% |
| RotatE Matryoshka | 0.03853 | 1.20% | 3.61% | 10.48% | 20.31% |
| ComplEx | 0.03368 | 0.72% | 3.30% | 9.61% | 20.68% |
| QuatE | 0.02828 | 1.53% | 2.88% | 4.93% | 13.57% |
| HolE | 0.02317 | 1.27% | 2.23% | 4.03% | 12.07% |
| QuatE Matryoshka | 0.02231 | 0.97% | 2.32% | 4.02% | 12.68% |

## SpeckledBand benchmark

The [evaluation splits and IRI mappings](../data/benchmarks/speckledband) are included in the repository.

The [SpeckledBand.ttl file from the TransE Paper branch](https://github.com/UgaiSoftwares2/TransE/blob/854ae226d6edb725d9c12c39b238c42012e07ce0/SpeckledBand.ttl)
contributed 2,974 distinct asserted IRI triples, 943 entities, and 38 relations.
We excluded literal values and used no inferred triples. The seed-42 split
contains 2,380 training, 297 validation, and 297 test triples, with all entities
and relations present in training. The test set covers 23 of the 38 relations. The test metrics average filtered head and
tail predictions over all 943 candidate entities and use known positives from
all three splits.

Runs used a 20-epoch budget, seed 42, DJL 0.41.0, and PyTorch 2.16.0 with CUDA 13.2
on NVIDIA RTX 6000 Ada GPUs. Fast TransE, TransD, TransR, and TransH use CPU
training and GPU evaluation. TransD and the 200-dimensional TransR warm-start
from the Fast TransE checkpoint on this split. Fast TripleRE v1 and v2 use 200
dimensions and v3 uses three 200-dimensional components. Fast CP-N3 uses a
learning rate of 0.1 and an N3 weight of 0.05. AutoSF and HittER use the profiles
listed in the table. RotatE and HittER restore the best validation checkpoint
within the training budget. ComplEx uses its default fixed-epoch training.
The other settings follow the model defaults.

| Model | MRR | Hits@1 | Hits@3 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast RESCAL (rank 200) | 0.32356 | 24.41% | 34.85% | 47.81% | 74.75% |
| Fast CP-N3 (rank 200) | 0.30493 | 23.74% | 31.48% | 43.94% | 72.56% |
| PTransE | 0.27716 | 19.53% | 30.64% | 44.95% | 71.72% |
| Fast TransE (200 dimensions) | 0.25652 | 16.67% | 27.78% | 42.93% | 74.92% |
| Fast TransD (200 dimensions, TransE initialization) | 0.23952 | 14.81% | 26.60% | 42.59% | 76.43% |
| Fast TransH (200 dimensions) | 0.22043 | 12.96% | 25.08% | 39.56% | 69.36% |
| Fast TransR (200 dimensions, TransE initialization) | 0.21947 | 12.29% | 24.75% | 42.26% | 77.61% |
| Fast LineaRE (200 dimensions) | 0.20336 | 13.64% | 22.05% | 32.66% | 51.85% |
| AdaE (maximum 256 dimensions) | 0.19150 | 12.79% | 21.38% | 32.83% | 49.49% |
| Fast TripleRE v3 | 0.17643 | 6.57% | 23.40% | 39.73% | 65.32% |
| Fast TripleRE v1 | 0.17149 | 8.75% | 20.54% | 32.49% | 46.13% |
| Fast TransR (100 dimensions) | 0.16236 | 9.26% | 19.87% | 31.99% | 45.79% |
| AutoSF (FB15k profile) | 0.14113 | 8.25% | 16.50% | 24.58% | 57.58% |
| BoxE | 0.13815 | 7.58% | 15.49% | 27.78% | 45.79% |
| ConvE | 0.13778 | 7.74% | 17.51% | 22.39% | 40.74% |
| Fast TuckER | 0.12524 | 7.24% | 14.81% | 22.56% | 35.35% |
| CompGCN | 0.12140 | 7.07% | 13.97% | 21.21% | 38.38% |
| HittER (WN18RR profile) | 0.11163 | 5.89% | 11.95% | 21.55% | 40.40% |
| DistMult | 0.10870 | 6.73% | 10.61% | 18.69% | 51.01% |
| ConvKB | 0.10298 | 4.38% | 12.96% | 18.35% | 48.82% |
| Fast TripleRE v2 | 0.08979 | 0.00% | 11.11% | 30.47% | 50.51% |
| ComplEx | 0.06887 | 2.36% | 6.73% | 15.99% | 39.06% |
| HolE | 0.06358 | 3.70% | 5.72% | 10.94% | 34.68% |
| QuatE Matryoshka | 0.04344 | 1.85% | 4.38% | 8.42% | 28.96% |
| QuatE | 0.03820 | 1.01% | 3.87% | 8.25% | 27.78% |
| RotatE Matryoshka | 0.02566 | 0.67% | 1.85% | 4.71% | 24.75% |
| HyperComplEx (FP32) | 0.02272 | 0.00% | 2.36% | 5.22% | 20.03% |
| RotatE | 0.02224 | 0.51% | 1.68% | 4.38% | 21.89% |
| CustomizE | 0.01808 | 0.34% | 1.35% | 3.87% | 19.53% |
| Fast PairRE (200 dimensions) | 0.00413 | 0.00% | 0.17% | 0.34% | 6.90% |
