#!/usr/bin/env bash
# Stop and remove the Muse Glimmer container (frees its GPUs). Touches only this container.
set -euo pipefail
NAME="${NAME:-muse-glimmer}"
docker stop "$NAME" 2>/dev/null && echo "stopped $NAME" || echo "$NAME not running"
docker rm "$NAME" >/dev/null 2>&1 || true
