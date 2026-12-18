#!/usr/bin/env bash
# Clone llama.cpp at the exact tree this recipe was tested with:
#   master a4e65a86 (2026-12-18, already contains merged PR #35153: Glimmer 1.5 vision + video)
#   + PR #35154 head 0823873f (hybrid SWA KV cache types: --cache-type-k-swa / --cache-type-v-swa), clean merge.
# The merge commit hash will differ from ours (7a225aee) because of author/date, the tree is the same.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${SRC:-$HERE/llama.cpp}"
LLAMA_MASTER=a4e65a860ebace5bbaa317686a4ecfe540a5d8a5
PR_35154_HEAD=0823873f465a2b963d3f8f9c4000032e6ca449be

if [ ! -d "$SRC/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$SRC"
fi
cd "$SRC"
git fetch origin "$LLAMA_MASTER"
git checkout -B glimmer-3090 "$LLAMA_MASTER"
# fetch the tested PR head by SHA (falls back to the PR ref if the SHA is not advertised)
git fetch origin "$PR_35154_HEAD" || git fetch origin pull/35154/head
git -c user.name=recipe -c user.email=recipe@localhost merge --no-edit "$PR_35154_HEAD"
echo "tree: $(git rev-parse HEAD^{tree})  (tested tree: 08fc32d182cecf5177705b2f260c43636c059891)"
