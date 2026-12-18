#!/usr/bin/env python3
"""Small fixed-prompt throughput bench for an OpenAI-compatible llama-server (stdlib only).

For each concurrency level N and each workload, N identical-shape requests start together; we report
per-stream generation throughput, aggregate throughput (sum of generated tokens / wall span), TTFT,
draft acceptance, and the server's busy-slot count before the run (background traffic).

  python3 -I bench.py --url http://HOST:8021 --conc 1,2,3 --out results/bench_c123.json
  python3 -I bench.py --conc 1 --workloads code,reason          # subset

Workloads (fixed prompts, fixed seed, Meta's recommended sampling 1.0 / 0.95 / 64):
  code     reasoning_effort=low,  LRU cache class + tests, max_tokens 1200
  reason   reasoning_effort=high, inclusion-exclusion puzzle, max_tokens 3000 (long reasoning trace)
  tool     reasoning_effort=low,  one get_weather tool call
  prose    reasoning_effort=low,  ~350-word explanation, max_tokens 1000
  prefill  ~16K-token unique prompt, max_tokens 16 (cold prefill tok/s + TTFT)
"""
import argparse, json, os, random, statistics, string, threading, time, urllib.request

P = argparse.ArgumentParser()
P.add_argument("--url", default=os.environ.get("GLIMMER_URL", "http://localhost:8021"))
P.add_argument("--model", default=os.environ.get("GLIMMER_MODEL", "muse-glimmer-1.5-30b"))
P.add_argument("--conc", default="1,4,8", help="comma list of concurrency levels")
P.add_argument("--workloads", default="code,reason,tool,prose,prefill")
P.add_argument("--prefill-tokens", type=int, default=16000)
P.add_argument("--out", default="")
P.add_argument("--label", default="")
A = P.parse_args()
BASE = A.url.rstrip("/")


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def get_json(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.loads(r.read())


def metrics():
    out = {}
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=15) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("llamacpp:") and "{" not in line:
                    k, v = line.split()
                    out[k.split(":", 1)[1]] = float(v)
    except Exception:
        pass
    return out


def busy():
    try:
        return sum(1 for s in get_json("/slots") if s.get("is_processing"))
    except Exception:
        return -1


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                          "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}


def filler(n_tokens, seed):
    rnd = random.Random(seed)
    words = ["system", "cache", "river", "packet", "lantern", "orbit", "ledger", "copper", "signal", "harbor",
             "matrix", "glacier", "thread", "beacon", "vector", "meadow", "kernel", "summit", "parcel", "quartz"]
    # about 1.05 tokens per word for this vocabulary (checked with /tokenize)
    return " ".join(rnd.choice(words) for _ in range(int(n_tokens / 1.05)))


def workload(name, idx):
    nonce = "".join(random.choice(string.ascii_lowercase) for _ in range(8))
    base = {"model": A.model, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 1234 + idx}
    if name == "code":
        return {**base, "reasoning_effort": "low", "max_tokens": 1200, "messages": [{"role": "user", "content":
                "Write a Python class LRUCache(capacity) with get(key) and put(key, value), O(1) operations using "
                "OrderedDict, plus 5 pytest tests. Code only."}]}
    if name == "reason":
        return {**base, "reasoning_effort": "high", "max_tokens": 3000, "messages": [{"role": "user", "content":
                "How many integers from 1 to 5000 inclusive are divisible by 6 or by 15 or by 35, but not by 10? "
                "Show your reasoning briefly, end with ANSWER: <n>."}]}
    if name == "tool":
        return {**base, "reasoning_effort": "low", "max_tokens": 600, "tools": [WEATHER], "messages": [
                {"role": "user", "content": "What's the weather in Atlanta right now, in fahrenheit?"}]}
    if name == "prose":
        return {**base, "reasoning_effort": "low", "max_tokens": 1000, "messages": [{"role": "user", "content":
                "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in "
                "about 350 words for a junior engineer."}]}
    if name == "prefill":
        return {**base, "reasoning_effort": "low", "max_tokens": 16, "messages": [{"role": "user", "content":
                f"[{nonce}-{idx}] " + filler(A.prefill_tokens, idx + int(time.time())) +
                "\n\nIgnore the text above. Reply with the single word OK."}]}
    raise SystemExit("unknown workload " + name)


def one(body, out):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    t0 = time.time()
    rec = {"ttft": None, "timings": {}, "error": None}
    try:
        with post("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ch = json.loads(line[5:])
                if ch.get("timings"):
                    rec["timings"] = ch["timings"]
                for c in ch.get("choices", []):
                    d = c.get("delta", {})
                    if rec["ttft"] is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                        rec["ttft"] = time.time() - t0
    except Exception as e:  # noqa
        rec["error"] = repr(e)[:300]
    rec["t_start"], rec["t_end"] = t0, time.time()
    out.append(rec)


def run_level(name, n):
    bodies = [workload(name, i) for i in range(n)]
    recs = []
    b0, m0 = busy(), metrics()
    threads = [threading.Thread(target=one, args=(b, recs)) for b in bodies]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    m1 = metrics()
    ok = [r for r in recs if not r["error"] and r["timings"]]
    span = max(r["t_end"] for r in recs) - min(r["t_start"] for r in recs)
    gen = sum(r["timings"].get("predicted_n", 0) for r in ok)
    dn = sum(r["timings"].get("draft_n", 0) for r in ok)
    da = sum(r["timings"].get("draft_n_accepted", 0) for r in ok)
    res = {"workload": name, "conc": n, "ok": len(ok), "errors": [r["error"] for r in recs if r["error"]],
           "busy_slots_before": b0, "wall_span_s": round(span, 2),
           "gen_tokens": gen,
           "per_stream_tps_mean": round(statistics.mean(r["timings"]["predicted_per_second"] for r in ok), 1) if ok else None,
           "per_stream_tps_min": round(min(r["timings"]["predicted_per_second"] for r in ok), 1) if ok else None,
           "aggregate_tps": round(gen / span, 1) if span else None,
           "ttft_median_s": round(statistics.median(r["ttft"] for r in ok if r["ttft"]), 2) if ok else None,
           "prefill_tps_mean": round(statistics.mean(r["timings"]["prompt_per_second"] for r in ok), 1) if ok else None,
           "prompt_tokens_mean": round(statistics.mean(r["timings"]["prompt_n"] for r in ok)) if ok else None,
           "draft_accept_pct": round(100 * da / dn, 1) if dn else None,
           "kv_preemptions": m1.get("kv_preemptions_total", 0) - m0.get("kv_preemptions_total", 0)}
    return res


def main():
    info = get_json("/props")
    print(f"# bench {A.label}  url={BASE}  build={info.get('build_info')}  slots={info.get('total_slots')}  "
          f"n_ctx/slot={info.get('default_generation_settings', {}).get('n_ctx')}  {time.strftime('%Y-%m-%d %H:%M')}")
    hdr = ("workload", "conc", "busy_before", "per_stream_tps", "min_stream_tps", "aggregate_tps", "ttft_med_s",
           "prefill_tps", "draft_acc_%", "gen_tok", "errors")
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr), flush=True)
    rows = []
    for n in [int(x) for x in A.conc.split(",")]:
        for w in A.workloads.split(","):
            r = run_level(w, n)
            rows.append(r)
            print(f"| {w} | {n} | {r['busy_slots_before']} | {r['per_stream_tps_mean']} | {r['per_stream_tps_min']} | "
                  f"{r['aggregate_tps']} | {r['ttft_median_s']} | {r['prefill_tps_mean']} | {r['draft_accept_pct']} | "
                  f"{r['gen_tokens']} | {len(r['errors'])} |", flush=True)
    if A.out:
        os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
        json.dump({"label": A.label, "url": BASE, "build": info.get("build_info"), "slots": info.get("total_slots"),
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": rows}, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
