#!/usr/bin/env bash
# Start Muse Glimmer 1.5 30B (INT4 Q4_K GGUF + mmproj + DFlash-2 drafter) on two RTX 3090s with llama-server.
# OpenAI-compatible endpoint, docker container $NAME (restart unless-stopped).
#
#   MODELS_DIR=~/models/muse-glimmer-1.5/GGUF GPUS=0,1 ./scripts/start.sh
#
# Env (defaults in brackets):
#   MODELS_DIR  folder with the three GGUF files from meta-models/Muse-Glimmer-1.5-30B-GGUF  [required]
#   GPUS        host GPUs for docker --gpus, indices or UUIDs, comma separated  [0,1]
#   PORT        host port  [8021]
#   CTX         total KV pool in tokens (shared by all slots when KVU=1)  [1048576]
#   NP          server slots = concurrent requests  [8]
#   KVU         1 = one unified KV pool shared by all slots  [1]
#   PER_SLOT    max context a single request may use (with KVU=1)  [262144]
#   DRAFT       1 = DFlash-2 speculative decoding on  [1]
#   DRAFT_NMAX  max draft tokens per step  [15]
#   NAME        container name  [muse-glimmer]
#   IMAGE       runtime image  [local/muse-glimmer-llamacpp:<IMAGE_TAG>]
# Extra arguments are passed straight to llama-server.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"

NAME="${NAME:-muse-glimmer}"
IMAGE="${IMAGE:-local/muse-glimmer-llamacpp:$(cat "$HERE/IMAGE_TAG")}"
MODELS_DIR="${MODELS_DIR:?set MODELS_DIR to the folder with the Muse-Glimmer-1.5-30B GGUF files}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8021}"
CTX="${CTX:-1048576}"
NP="${NP:-8}"
KVU="${KVU:-1}"
PER_SLOT="${PER_SLOT:-262144}"
DRAFT="${DRAFT:-1}"
DRAFT_NMAX="${DRAFT_NMAX:-15}"

KV_ARGS=()
if [ "$KVU" = 1 ]; then KV_ARGS=(--kv-unified --kv-unified-per-slot "$PER_SLOT"); fi
DRAFT_ARGS=()
if [ "$DRAFT" = 1 ]; then
  DRAFT_ARGS=(--model-draft /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
              --spec-type draft-dflash --spec-draft-n-max "$DRAFT_NMAX" -ngld 999)
fi

if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "$NAME is already running (./scripts/stop.sh first to change flags)"; exit 0
fi
docker rm "$NAME" >/dev/null 2>&1 || true   # a stopped copy of OUR container only

# Inside the container the selected GPUs are renumbered 0..N-1.
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus "\"device=$GPUS\"" \
  -p "$PORT:$PORT" \
  -v "$MODELS_DIR:/models:ro" \
  --log-opt max-size=50m --log-opt max-file=3 \
  --entrypoint /opt/llama/llama-server \
  "$IMAGE" \
  -m /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj /models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 \
  "${DRAFT_ARGS[@]}" \
  -ngl 999 -fa on \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 \
  -c "$CTX" -np "$NP" "${KV_ARGS[@]}" --fit off \
  --split-mode layer \
  --host 0.0.0.0 --port "$PORT" \
  --alias muse-glimmer-1.5-30b \
  --jinja \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --metrics "$@"

echo "started $NAME on :$PORT (KV pool $CTX tokens, $NP slots, unified=$KVU, per-slot cap $PER_SLOT, drafter=$DRAFT)"
echo "logs:   docker logs -f $NAME"
echo "health: curl -s http://localhost:$PORT/health"
