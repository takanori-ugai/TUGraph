# Setup and PyTorch runtimes

## Requirements

- JDK 17 or later (the Kotlin and Java sources target JVM 17).
- Gradle 9.9.4, provided through the Gradle wrapper.
- Kotlin 2.5.0 and DJL 0.41.0, managed by Gradle.

## PyTorch runtime

On Linux x86-64, the [Gradle build](../build.gradle.kts) uses DJL 0.41.0
and defaults to PyTorch 2.5.1. Set `-PpytorchVersion=2.7.1` to use
PyTorch 2.7.1 with the matching DJL JNI. Gradle selects the build for
visible NVIDIA devices when available, and the CPU build otherwise.
Use `-PpytorchFlavor` to select a build explicitly.

| PyTorch | CPU | NVIDIA GPU |
| --- | --- | --- |
| 2.5.1 (default) | `cpu` | `cu124` (CUDA 12.4) |
| 2.7.1 | `cpu` | `cu128` (CUDA 12.8) |

Run a sample on PyTorch 2.7.1 with CPU execution.

```sh
CUDA_VISIBLE_DEVICES="" ./gradlew -PpytorchVersion=2.7.1 -PpytorchFlavor=cpu run \
  --args="--model transe --epochs 1 --device cpu"
```

For GPU execution, check that `nvidia-smi` lists the target GPU and that
its NVIDIA driver supports CUDA 12.8. The command below exposes physical
GPU 0 and selects it as `gpu:0` inside the process.

```sh
nvidia-smi
CUDA_VISIBLE_DEVICES=0 ./gradlew -PpytorchVersion=2.7.1 -PpytorchFlavor=cu128 run \
  --args="--model lineare --epochs 1 --device gpu:0"
```

DJL downloads the Linux CUDA 12.8 libraries on first use and caches them
under `~/.djl.ai/pytorch/`. Set `ENGINE_CACHE_DIR` to relocate the engine
cache. Gradle applies the selected runtime to `run`, `execute`, `test`,
and the generated application launcher. When running a JAR directly,
set `-DPYTORCH_VERSION=2.7.1` and the matching `-DPYTORCH_FLAVOR=cpu`
or `-DPYTORCH_FLAVOR=cu128` for the build you are running.
[DJL PyTorch engine documentation](https://docs.djl.ai/master/engines/pytorch/pytorch-engine/index.html)

## PyTorch 2.16.0 on Linux x86-64

Select PyTorch 2.16.0 with `-PpytorchVersion=2.16.0`. DJL 0.41.0 uses the
JNI library built locally against the matching official LibTorch release.
The build needs Git, CMake, a C++17 compiler, and a JDK with
`JAVA_HOME` set.

Download and extract the CPU package, then build JNI and run a sample
with training and filtered link prediction.

```sh
curl -fL -o libtorch.zip https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.16.0%2Bcpu.zip
unzip libtorch.zip -d pytorch-2.16-cpu
./scripts/build-pytorch-2.16-jni.sh cpu pytorch-2.16-cpu/libtorch
export PYTORCH_LIBRARY_PATH="$PWD/pytorch-2.16-cpu/libtorch/lib"
CUDA_VISIBLE_DEVICES="" ./gradlew -PpytorchVersion=2.16.0 -PpytorchFlavor=cpu \
  run \
  --args="--model distmult --epochs 1 --device cpu"
```

For NVIDIA GPU execution, use the CUDA 13.2 package and an NVIDIA driver
compatible with CUDA 13.2 on the target GPU. Make the CUDA toolkit's
`nvcc` available on `PATH` before building the GPU JNI. The build was
verified with the CUDA 13.1 toolkit.

```sh
curl -fL -o libtorch-cu132.zip https://download.pytorch.org/libtorch/cu132/libtorch-shared-with-deps-2.16.0%2Bcu132.zip
unzip libtorch-cu132.zip -d pytorch-2.16-cu132
./scripts/build-pytorch-2.16-jni.sh cu132 pytorch-2.16-cu132/libtorch
export PYTORCH_LIBRARY_PATH="$PWD/pytorch-2.16-cu132/libtorch/lib"
CUDA_VISIBLE_DEVICES=0 ./gradlew -PpytorchVersion=2.16.0 -PpytorchFlavor=cu132 \
  run \
  --args="--model distmult --epochs 1 --device gpu:0"
```

Use the same Gradle properties with `test`. For a direct Java launch,
keep `PYTORCH_LIBRARY_PATH` and pass `-DPYTORCH_VERSION=2.16.0` and the
matching `-DPYTORCH_FLAVOR=cpu` or `-DPYTORCH_FLAVOR=cu132`.
Unset `PYTORCH_LIBRARY_PATH` before returning to the bundled runtime.
[PyTorch 2.16.0 release](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)
