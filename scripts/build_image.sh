#!/usr/bin/env bash
# Wrap llama.cpp/build/bin into a runtime image: local/muse-glimmer-llamacpp:<commit12>, tag saved to IMAGE_TAG.
#   BASE_IMAGE=<image with CUDA 13.0 runtime libs (cudart, cublas) + ffmpeg> ./scripts/build_image.sh
# As tested, BASE_IMAGE was the same CUDA 13.0 devel image used by build.sh (shares layers, ~111 MB extra).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${SRC:-$HERE/llama.cpp}"
BASE="${BASE_IMAGE:-${BUILD_IMAGE:?set BASE_IMAGE (or BUILD_IMAGE)}}"
TAG="$(git -C "$SRC" rev-parse --short=12 HEAD)"
docker build -q --build-arg BASE_IMAGE="$BASE" -t "local/muse-glimmer-llamacpp:$TAG" \
  -f "$HERE/docker/Dockerfile" "$SRC/build/bin"
echo "$TAG" > "$HERE/IMAGE_TAG"
echo "built local/muse-glimmer-llamacpp:$TAG"
