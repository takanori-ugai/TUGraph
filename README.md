# TUGraph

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

Train TransE with the common CLI on the bundled `data/sample.csv` dataset.

```sh
./gradlew run \
  --args="--model transe --epochs 10 --device cpu"
```

The [test.sh](test.sh) script runs a series of eight embedding model demos.

## Documentation

- [Common CLI and Kotlin API](doc/CLI.md) covers options, datasets, and saving or loading a model.
- [Implemented models](doc/MODELS.md) lists all models by approach, with their CLI IDs.
- [Model prediction guide](doc/MODEL_PREDICTION.md) covers model-specific commands and settings.
- [XKE explanations](doc/XKE.md) covers XKE-TRUE, XKE-PRED, and their FB15k evaluation.
- [Training and development](doc/DEVELOPMENT.md) covers training and evaluation, configuration, the repository layout, and build checks.

## FB15k benchmark

See the [FB15k benchmark results](doc/BENCHMARKS.md) for the evaluation settings, metrics, and run status.

## License

[Apache License 2.0](LICENSE).
