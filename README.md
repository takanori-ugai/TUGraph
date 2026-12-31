# TUGraph

The `FastTransX` branch ports the TransE, TransD, TransR, and TransH training
algorithms from the [Fast-TransX C++ implementation](https://github.com/thunlp/Fast-TransX)
to Kotlin. Fast RESCAL and Fast LineaRE apply the same efficiency-oriented
approach to their own algorithms. Fast RESCAL updates only the relation
matrices used in each batch, and Fast LineaRE reuses computations shared by
positive and negative triples.

A Kotlin/JVM playground for knowledge graph embeddings and deep learning experiments using [Deep Java Library (DJL)](https://djl.ai/) with the PyTorch engine. Train entity and relation embeddings, score triples, and evaluate head and tail link prediction using the included datasets.

## Requirements

- JDK 17 or later (the Kotlin and Java sources target JVM 17).
- Gradle 9.9.4, provided through the Gradle wrapper.
- Kotlin 2.5.0 and DJL 0.41.0, managed by Gradle.

See [setup and PyTorch runtimes](doc/SETUP.md) for CPU and GPU configuration.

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

## Documentation

<a id="models-and-examples"></a>
<a id="common-cli-and-kotlin-api"></a>

- [Implemented models](doc/MODELS.md) lists model IDs and Fast implementations.
- [Common CLI and Kotlin API](doc/CLI.md) covers options, datasets, and checkpoints.
- [Model prediction guide](doc/MODEL_PREDICTION.md) covers model-specific commands and settings.
- [XKE explanations](doc/XKE.md) covers XKE-TRUE, XKE-PRED, and their FB15k evaluation.
- [Training and development](doc/DEVELOPMENT.md) covers configuration, evaluation, and build checks.

<a id="transe-and-transr-cpu-benchmark"></a>

<a id="transe-and-transr-cpu-and-gpu-benchmark"></a>

<a id="transe-transd-and-transr-cpu-and-gpu-benchmark"></a>

<a id="transe-transd-transr-and-transh-cpu-and-gpu-benchmark"></a>

## Embedding CPU and GPU benchmark

See the [CPU and GPU benchmark results](doc/BENCHMARKS.md#embedding-cpu-and-gpu-benchmark) for the FB15k subset comparisons, including Fast PairRE on PyTorch 2.16.0.

## FB15k benchmark

See the [FB15k benchmark results](doc/BENCHMARKS.md#fb15k-benchmark) for the full-split evaluation settings, metrics, and run status.

## License

[Apache License 2.0](LICENSE).
