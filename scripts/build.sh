#!/usr/bin/env bash
# Build llama-server for RTX 3090 (sm_86) inside a CUDA devel container. Compile only, no GPUs attached.
#
#   BUILD_IMAGE=<cuda-13.0-devel-image> ./scripts/build.sh
#
# Needs in the image: nvcc (we used CUDA 13.0.88 to match driver 580 / CUDA 13.0), gcc 13, ninja, python3 + pip
# (cmake is pip-installed into /tmp if missing). If the image has no nvml.h (ggml-cuda includes it; NVML itself is
# dlopen()ed at runtime), point NVML_DIR at an unpacked NVIDIA redist archive
# cuda_nvml_dev-linux-x86_64-<ver>-archive (header only).
#
# The CUDA build MUST include q4_1-q4_1 in GGML_CUDA_FA_QUANTS, or flash attention with the q4_1 KV cache
# falls back / fails.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${SRC:-$HERE/llama.cpp}"
IMG="${BUILD_IMAGE:?set BUILD_IMAGE to a CUDA 13.0 devel image (nvcc, gcc 13, ninja, python3)}"
NVML_DIR="${NVML_DIR:-}"
JOBS="${JOBS:-14}"
CUDA_ARCH="${CUDA_ARCH:-86}"
NVML_MOUNT=(); NVML_FLAGS=""
if [ -n "$NVML_DIR" ]; then
  NVML_MOUNT=(-v "$NVML_DIR:/nvml:ro"); NVML_FLAGS="-DCMAKE_CUDA_FLAGS=-I/nvml/include -DCMAKE_CXX_FLAGS=-I/nvml/include"
fi
docker run --rm --name glimmer-build \
  --memory "${BUILD_MEM:-16g}" --memory-swap "${BUILD_MEM:-16g}" --cpus "${BUILD_CPUS:-16}" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$SRC:/src" -w /src "${NVML_MOUNT[@]}" \
  --entrypoint bash "$IMG" -c "
    set -e
    if ! command -v cmake >/dev/null; then
      python3 -m pip install -q --target /tmp/pycm cmake
      export PATH=/tmp/pycm/bin:\$PATH PYTHONPATH=/tmp/pycm
    fi
    export PATH=/usr/local/cuda/bin:\$PATH
    cmake -S . -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH \
      $NVML_FLAGS -DGGML_CCACHE=OFF \
      -DGGML_CUDA_FA_QUANTS=\"f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1\" \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build build -j $JOBS --target llama-server llama-mtmd-cli llama-cli
  "
ls -la "$SRC/build/bin/"
