#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ! "$1" =~ ^(cpu|cu132)$ ]]; then
    echo "Usage: $0 cpu|cu132 /path/to/libtorch" >&2
    exit 2
fi

flavor=$1
libtorch=$(realpath "$2")
version=$(cat "$libtorch/build-version")
if [[ "$version" != "2.16.0+$flavor" ]]; then
    echo "Expected LibTorch 2.16.0+$flavor, found $version" >&2
    exit 2
fi

djl_revision=ad58424c9e9cd6c78d0c28c6fe1b3d2e202b48e0
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT

git clone --quiet --depth 1 --branch v0.41.0 https://github.com/deepjavalibrary/djl.git "$build_dir/djl"
test "$(git -C "$build_dir/djl" rev-parse HEAD)" = "$djl_revision"

native="$build_dir/djl/engines/pytorch/pytorch-native"
java_sources="$native/../pytorch-engine/src/main/java"
mkdir -p "$native/build"
"${JAVA_HOME:?Set JAVA_HOME to a JDK}/bin/javac" -sourcepath "$java_sources" \
    "$java_sources/ai/djl/pytorch/jni/PyTorchLibrary.java" \
    -h "$native/build/include" -d "$native/build/classes"

use_cuda=OFF
if [[ "$flavor" == cu132 ]]; then
    use_cuda=ON
fi

cmake -S "$native" -B "$native/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$libtorch" -DUSE_CUDA="$use_cuda"
cmake --build "$native/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
install -m 755 "$native/build/libdjl_torch.so" "$libtorch/lib/0.41.0-libdjl_torch.so"
