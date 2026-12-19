# Muse Glimmer 1.5 30B on 2x RTX 3090: llama.cpp recipe with a 1M-token KV pool, vision, tools and DFlash-2

**vLLM version:** [Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090) (same model and box, Meta's INT4 weights served exactly through a custom vLLM plugin).

**Status: working day-0 recipe (2026-12-18).** Meta's Muse Glimmer 1.5 30B (INT4 QAT weights as Q4_K GGUF) on two
RTX 3090 24 GB cards with `llama-server`: **8 concurrent slots sharing a 1,048,576-token KV pool** (up to 262,144
tokens per request), image input (video is built in but untested here), OpenAI-style tool calling, reasoning
effort control, and the DFlash-2 drafter for speculative decoding. Single stream: about **260 tok/s on tool calls,
215-231 on code, 189 on a long reasoning trace** and 88 on plain prose; **3 streams: 320 tok/s aggregate on code**.
Prompt processing 1,650 tok/s on a 16K prompt.

Unofficial community recipe. Not affiliated with Meta. This repo has no weights and no llama.cpp source: it pins the
exact upstream commits and gives the build, run, bench and prompting notes we used.

| | Default recipe (`scripts/start.sh`) |
|---|---|
| GPUs | 2x RTX 3090 24 GB, layer split, 240 W limit |
| Weights | Q4_K GGUF 15.7 GB + vision projector 1.7 GB + DFlash-2 drafter 1.9 GB |
| KV pool | **1,048,576 tokens shared by 8 slots** (4-bit `q4_1` global layers, `f16` sliding-window layers), up to 262,144 per request |
| VRAM used | 19.5 GiB + 16.9 GiB of 24 GiB |
| Throughput, 1 stream | **tool call 260 / code 215-231 / reasoning (`high`) 189** / prose 88 tok/s |
| Throughput, 3 streams (aggregate) | **code 320** / reasoning 257 / prose 132 tok/s |
| Prompt processing | 1,650 tok/s on a 16K prompt (10 s to first token), 1,689 tok/s at 46K |
| Long context | Needle found at 80K tokens; a follow-up on the same prefix reused 79,826 cached tokens (6 s) |
| Vision / tools | Receipt OCR to exact JSON, shape counting, multi-image; parallel tool calls, nested arguments, multi-turn |
| Startup | ~15 s from page cache |

## 1. The model

- **Muse Glimmer 1.5 30B** (Meta Superintelligence Labs, released 2026-12-18, Apache 2.0). Dense 30B, text + image +
  video in, text out. Tool calling. Reasoning with `reasoning_effort` = `low`, `medium`, `high`, `xhigh`
  (default `xhigh`). Native context 1,048,576 tokens.
- From the GGUF: 52 layers, hidden 6656, FFN 19968, 32 query heads, **2 KV heads**, head dim 128, vocab 202,048.
  **13 global attention layers** (every 4th layer: 3, 7, ..., 51) and **39 sliding-window layers (window 2048)**.
  Final logit soft-cap 20.
- Checkpoint used: [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
  (19.2 GB on disk): `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB), `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`
  (1.7 GB), `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.9 GB, 2.8B DFlash-2 drafter, 5 layers, block size 16).
  Meta's Q4_K is a lossless repack of their QAT INT4 weights (group size 256 scales replicated across Q4_K
  sub-blocks), so there is no extra quantization loss versus Meta's INT4.

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF --local-dir ~/models/muse-glimmer-1.5/GGUF
```

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| GPUs | 2x RTX 3090 24 GB (an NVLink pair, `NV4`), 240 W limit each. The box has 4x 3090; the other pair ran a different model the whole time |
| CPU / RAM | Ryzen 9 5900X (24 threads) / 31 GB |
| OS | Ubuntu 24.04, NVIDIA driver 580, CUDA 13.0 |
| Engine | llama.cpp `llama-server`, master [`a4e65a86`](https://github.com/ggml-org/llama.cpp/commit/a4e65a860ebace5bbaa317686a4ecfe540a5d8a5) (2026-12-18, includes merged [PR #35153](https://github.com/ggml-org/llama.cpp/pull/35153): Glimmer 1.5 vision + video) merged with [PR #35154](https://github.com/ggml-org/llama.cpp/pull/35154) head `0823873f` (hybrid SWA KV cache types). Build info string `b13492-7a225aee8` |
| Build | CUDA 13.0.88 devel container, gcc 13, ninja, `CMAKE_CUDA_ARCHITECTURES=86`, about 6 minutes |
| Runtime | docker, `--restart unless-stopped`, one container |

PR #35154 was still open when we built (it has since gained a follow-up commit, `2ab119e5`, which we have not tested).

## 3. Build

```bash
git clone https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090.git
cd Muse-Glimmer-1.5-30B-2x-RTX3090
./scripts/fetch_source.sh                                   # llama.cpp a4e65a86 + PR #35154 @ 0823873f -> ./llama.cpp
BUILD_IMAGE=<your CUDA 13.0 devel image> ./scripts/build.sh # compile llama-server for sm_86 (no GPU needed)
BASE_IMAGE=<same image, or any image with CUDA 13.0 runtime + ffmpeg> ./scripts/build_image.sh
```

What matters in the build:

1. **`-DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1"`.** The recipe stores the global-layer
   KV cache as `q4_1`; flash attention needs the `q4_1-q4_1` kernel compiled in (Meta's guide says the same).
2. **PR #35154** adds `--cache-type-k-swa` / `--cache-type-v-swa`, so the 13 global layers can use `q4_1` while the
   39 sliding-window layers stay `f16`. Without it, `-ctk/-ctv` apply to every layer.
3. **`nvml.h`.** ggml-cuda includes `nvml.h` at compile time (NVML itself is loaded at runtime). Our build image did
   not ship the header, so `build.sh` can mount NVIDIA's redist archive `cuda_nvml_dev-linux-x86_64-13.0.87-archive`
   (header only) via `NVML_DIR=...`. Official `nvidia/cuda` devel images include it, so you can skip this there.
4. **`ffmpeg` / `ffprobe`** must be on `PATH` in the runtime image for video input.
5. Without docker: the same `cmake` lines in `scripts/build.sh` work on a host with the CUDA toolkit.

## 4. Run

```bash
MODELS_DIR=~/models/muse-glimmer-1.5/GGUF GPUS=0,1 ./scripts/start.sh   # 8 slots, 1M shared KV pool, port 8021
python3 -I scripts/smoke.py http://localhost:8021                      # chat, code, image, tool call
./scripts/stop.sh
```

`start.sh` env: `MODELS_DIR` (required), `GPUS` (indices or UUIDs, default `0,1`), `PORT` (8021), `CTX` (KV pool,
1048576), `NP` (slots, 8), `KVU` (1 = unified pool), `PER_SLOT` (per-request cap, 262144), `DRAFT` (1),
`DRAFT_NMAX` (15), `NAME`, `IMAGE`. Extra arguments go straight to `llama-server`. Load takes about 15 s from page
cache.

The exact command it runs:

```bash
llama-server \
  -m /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj /models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 \
  --model-draft /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  -ngl 999 -fa on \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 \
  -c 1048576 -np 8 --kv-unified --kv-unified-per-slot 262144 --fit off \
  --split-mode layer \
  --host 0.0.0.0 --port 8021 --alias muse-glimmer-1.5-30b --jinja \
  --temp 1.0 --top-p 0.95 --top-k 64 --metrics
```

| Flag | Why |
|---|---|
| `-m ...Q4_K.gguf` | Meta's INT4 QAT weights, repacked losslessly as Q4_K (15.7 GB, split across both cards) |
| `--mmproj ... --image-max-tokens 4096` | Vision/video projector (PR #35153). 4096 caps tokens per image |
| `--model-draft dflash-... --spec-type draft-dflash` | DFlash-2 block drafter (2.8B). The server reports it as `draft-dflash2` |
| `--spec-draft-n-max 15 -ngld 999` | Up to 15 drafted tokens per step (Meta's value), drafter fully on GPU |
| `-ngl 999 -fa on` | Everything on GPU, flash attention (needed for the quantized KV cache) |
| `-ctk q4_1 -ctv q4_1` | Global-layer KV in 4-bit: asymmetric INT4, group 32, which is what Meta's QAT used for these layers |
| `--cache-type-k-swa f16 --cache-type-v-swa f16` | Sliding-window layers stay 16-bit (Meta trained them in BF16). Needs PR #35154 |
| `-c 1048576` | Total KV pool in tokens. With `--kv-unified` it is shared by all slots |
| `-np 8 --kv-unified` | 8 slots (8 requests run at once), one shared pool instead of 8 fixed slices |
| `--kv-unified-per-slot 262144` | Cap for any single request. Without it each slot could claim the whole 1M |
| `--fit off` | Do not let llama-server shrink the context or move layers on its own |
| `--split-mode layer` | Layers split across the two GPUs (default proportional split) |
| `--jinja` | Use the GGUF's chat template (reasoning channels, `reasoning_effort`, tool format) |
| `--temp 1.0 --top-p 0.95 --top-k 64` | Meta's recommended sampling as the server default; clients can override |
| `--metrics` | Prometheus `/metrics`, including per-position draft acceptance |

## 5. Slots and KV pool math

Per token of context:

| Part | Layers | Values per token per layer | Type | Bytes per token |
|---|---|---|---|---|
| Global attention KV | 13 | 2 KV heads x 128 dim x (K+V) = 512 | `q4_1` (0.625 B/value) | **4,160 B** |
| Sliding-window KV | 39 | 512 | `f16` (2 B/value) | 39,936 B per cell, but only ~2,048 cells per slot |

- The global KV is what grows with context: **1,048,576 tokens x 4,160 B = 4.06 GiB**. In f16 it would be 13.0 GiB,
  which is why the 4-bit global cache is what makes 1M fit on two 24 GB cards next to 15.7 GB of weights.
- The sliding-window KV does not grow with context: about `slots x 2048 + ubatch` cells, so 8 slots is roughly
  16.9K cells = **0.63 GiB**.
- `--kv-unified` makes the 1M global pool one shared pool. Any slot can use up to `--kv-unified-per-slot` (262,144),
  and together they can use up to 1,048,576. Four requests at the full 262K cap fill it; eight agents at ~100K each
  fit comfortably. If the pool fills, llama-server pauses the newest request and recomputes it later
  (`--kv-unified-preempt`, default on; see `kv_preemptions_total` in `/metrics`).
- Without `--kv-unified`, `-np 2` doubles the global KV (two separate 1M slices, +4.06 GiB) instead.
- VRAM measured with this config: 19,964 MiB on the first card and 17,258 MiB on the second (of 24,576), after hours of mixed
  agent traffic. With 1 slot instead of 8 it was 19,150 / 16,696 MiB. The first card carries the extras (projector,
  drafter, output layer), so the second card has ~2.7 GB more headroom: `-ts` can rebalance it for a bigger pool.

## 6. Measured throughput

`scripts/bench.py`, fixed prompts and seed, Meta's sampling, quiet server (no other requests running). Gen tok/s is
per request; aggregate is all generated tokens divided by the wall time of the batch.

| Workload | 1 stream (run 1 / run 2) | 2 streams: per stream / aggregate | 3 streams: per stream / aggregate | Draft acceptance |
|---|---|---|---|---|
| Code: LRU cache + tests (`low`, ~600 tok) | 231 / 215 | 154 / 268 | 134 / **320** | 45-51% |
| Reasoning: counting problem (`high`, ~1,450 tok) | 189 / 189 | 134 / 203 | 93 / 257 | 34-38% |
| Tool call (`low`) | 259 / 260 | 194 / n/a | 144 / n/a | 57-61% |
| Prose: 350-word explanation (`low`) | 88 / 88 | 56 / 101 | 49 / 132 | 12-14% |
| 16K-token prompt (prompt processing) | 1,652 / 1,647 tok/s, TTFT 10 s | TTFT 17 s | TTFT 24 s | n/a |

Earlier single-request measurements with the 1-slot version of the same config (same weights, flags, drafter):

| Request | Gen tok/s | Draft acceptance |
|---|---|---|
| Code, `reasoning_effort=low` (182 tok) | 235 | 48% |
| Tool call (89 tok) | 271 | 59% |
| Image question (59 tok) | 165 | 32% |
| Riddle, `low` (200 tok) / `xhigh` (668 tok, mostly reasoning) | 185 / 106 | 36% / 17% |
| LRU cache + tests, `high` (3,000 tok) | 114 | 20% |
| 46,007-token prompt, needle found | 1,689 tok/s prompt processing, 100 tok/s gen | |

What drives the numbers: the 30B dense weights are split by layer, so each token runs through the first card and then
the second; without the drafter that is memory-bandwidth bound (our estimate: roughly 50-60 tok/s). The DFlash-2 drafter proposes
up to 15 tokens per step and the target checks them in one pass, so throughput follows the acceptance rate: high on
code and tool calls, low on free-form prose. Across all traffic on the server, acceptance by draft position was
75% / 57% / 44% / 35% / 29% for positions 1-5, falling to 8% at position 15 (3.8 tokens accepted per step on average).

Not yet benchmarked: 4 and 8 concurrent streams (the server was in shared use; `bench.py --conc 4,8` does it).

## 7. Using it

OpenAI-compatible: `http://<host>:8021/v1`, model id `muse-glimmer-1.5-30b`. Answers come back in
`message.content`, the model's private reasoning in `message.reasoning_content`.

```bash
curl http://localhost:8021/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low", "max_tokens": 4000}'
```

The model always reasons before answering. `reasoning_effort` changes how much, it never turns it off, and the
default is `xhigh`. Give it enough `max_tokens` or `content` comes back empty. Full measured notes, with numbers, in
**[PROMPTING.md](PROMPTING.md)**.

## 8. Known limits

- **Reasoning is always on.** `reasoning_effort` sets how much; `none`, `enable_thinking: false` and similar do
  nothing. Budget `max_tokens` for it (PROMPTING.md section 3).
- **`tool_choice: "none"` returns HTTP 500** when the model wants to call a tool, and a named `tool_choice` is not
  enforced (llama.cpp parser + this template, at the pinned commit). Drop `tools` from the request instead.
- **Stop strings also match inside the reasoning** and can end a request before the answer.
- `reasoning_effort` is case-sensitive (`"LOW"` gives HTTP 500); `minimal` and `max` give HTTP 400.
- **Prompt sharing between slots is off** with sliding-window attention (llama-server says it needs `--swa-full`,
  which would cost ~40 GB at 1M). Each slot reuses only its own cached prefix, plus the host-RAM prompt cache
  (`--cache-ram`, 8 GiB default).
- The default per-request cap is 262,144 tokens. `PER_SLOT=1048576` allows one request at the full native context,
  but then a single request can take the whole pool.
- Draft acceptance is low on prose and long reasoning traces, so those run at roughly 90-190 tok/s, not 230+.
- PR #35154 was still open when we built; this recipe pins its head `0823873f`. Video input (PR #35153) is in the
  build but was not tested here.
- All numbers are from one box (2 of its 4 cards); 4- and 8-stream throughput is not measured yet.

## 9. Repo layout

| Path | What |
|---|---|
| `scripts/fetch_source.sh` | Clone llama.cpp at the pinned commits and merge PR #35154 |
| `scripts/build.sh`, `scripts/build_image.sh`, `docker/Dockerfile` | Build `llama-server` for sm_86 and wrap it in a runtime image |
| `scripts/start.sh`, `scripts/stop.sh` | Run / stop the server (env vars above) |
| `scripts/smoke.py` | Five quick functional checks |
| `scripts/bench.py` | Fixed-prompt throughput bench: single stream and N concurrent, per-stream and aggregate tok/s, TTFT, draft acceptance |
| `eval/` | The prompt tests behind PROMPTING.md (stdlib Python) |
| `results/` | Raw JSONL / JSON from those runs |
| `assets/` | Test images (generated, no third-party content) |
| `PROMPTING.md` | How different prompts and request options behave, measured |

## 10. Credits and license

- **Model:** Muse Glimmer 1.5 by Meta Superintelligence Labs, released under the Apache 2.0 license. See the
  [model collection](https://huggingface.co/collections/meta-models/muse-glimmer-15) for the model card and terms.
- **Engine:** [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors (MIT).
- **Glimmer 1.5 support:** [PR #35153](https://github.com/ggml-org/llama.cpp/pull/35153) (vision + video, converter) and
  [PR #35154](https://github.com/ggml-org/llama.cpp/pull/35154) (separate SWA KV cache types), both opened by
  [ruanslv](https://github.com/ruanslv); the PR #35154 commit we built is authored by Ali Sol.
- **Drafter:** DFlash-2 drafter shipped by Meta with the GGUF; llama.cpp's `draft-dflash` implementation.
- This repo (scripts, bench, eval, docs): MIT, see `LICENSE`. Unofficial community recipe, not affiliated with or
  endorsed by Meta or the llama.cpp project.
