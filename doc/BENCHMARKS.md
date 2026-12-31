# FB15k benchmark

These GPU runs used the FB15k train, validation, and test splits with a 20-epoch training budget and seed 42.
Metrics are the mean of filtered head and tail rankings on the test split. A dash indicates an unreported metric.
Model-specific training settings apply, including the TransE initialization used for TransD.

| Model | MRR | Hits@1 | Hits@3 | Hits@10 | Hits@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdaE (maximum 256 dimensions) | 0.60727 | 52.10% | 65.69% | 76.47% | 90.34% |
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

AdaE used DJL 0.41.0 and PyTorch 2.16.0 with CUDA 13.2 on an NVIDIA RTX 6000 Ada.
It used the first-order bilevel update, one-vs-all cross-entropy, and AdaGrad with
a learning rate of 0.1. The candidate score cap reduced the requested batch size
of 1,024 to 267. The picker selected 40 dimensions for all 14,951 entities in this run.

TripleRE v3 uses standalone 600-dimensional entity embeddings. The v1 and v2 runs use 200 dimensions.

## Evaluations in progress

Snapshot from 2026-12-28 (JST).

- **KGaP** completed 20/20 graph training epochs and 16/20 prompt training epochs.
