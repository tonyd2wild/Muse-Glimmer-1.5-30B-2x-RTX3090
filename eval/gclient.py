"""Tiny stdlib client for the Glimmer llama-server endpoint (used by the prompt tests)."""
import json, os, time, urllib.request, urllib.error

BASE = os.environ.get("GLIMMER_URL", "http://localhost:8021").rstrip("/")
MODEL = os.environ.get("GLIMMER_MODEL", "muse-glimmer-1.5-30b")


def _req(path, body=None, timeout=900):
    req = urllib.request.Request(BASE + path, method="POST" if body is not None else "GET")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    return urllib.request.urlopen(req, data=data, timeout=timeout)


def get(path, timeout=30):
    with _req(path, timeout=timeout) as r:
        return json.loads(r.read())


def busy_slots():
    try:
        return sum(1 for s in get("/slots", 10) if s.get("is_processing"))
    except Exception:
        return -1


def ntok(text):
    if not text:
        return 0
    with _req("/tokenize", {"content": text}, timeout=120) as r:
        return len(json.loads(r.read())["tokens"])


def chat(messages, stream=False, timeout=900, **kw):
    """Returns a dict with content, reasoning, tool_calls, finish, wall, ttft, t_content, timings, usage, error."""
    body = {"model": MODEL, "messages": messages}
    body.update(kw)
    res = {"busy_before": busy_slots(), "content": "", "reasoning": "", "tool_calls": None,
           "finish": None, "timings": {}, "usage": {}, "error": None}
    t0 = time.time()
    try:
        if not stream:
            with _req("/v1/chat/completions", body, timeout) as r:
                out = json.loads(r.read())
            m = out["choices"][0]["message"]
            res.update(content=m.get("content") or "", reasoning=m.get("reasoning_content") or "",
                       tool_calls=m.get("tool_calls"), finish=out["choices"][0].get("finish_reason"),
                       timings=out.get("timings", {}), usage=out.get("usage", {}))
            res["wall"] = time.time() - t0
            return res
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        ttft = t_content = None
        with _req("/v1/chat/completions", body, timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ch = json.loads(payload)
                if ch.get("timings"):
                    res["timings"] = ch["timings"]
                if ch.get("usage"):
                    res["usage"] = ch["usage"]
                for c in ch.get("choices", []):
                    d = c.get("delta", {})
                    now = time.time() - t0
                    if d.get("reasoning_content"):
                        res["reasoning"] += d["reasoning_content"]
                        ttft = ttft or now
                    if d.get("content"):
                        res["content"] += d["content"]
                        ttft = ttft or now
                        t_content = t_content or now
                    if d.get("tool_calls"):
                        ttft = ttft or now
                        res["tool_calls"] = (res["tool_calls"] or []) + d["tool_calls"]
                    if c.get("finish_reason"):
                        res["finish"] = c["finish_reason"]
        res["wall"] = time.time() - t0
        res["ttft"] = ttft
        res["t_content"] = t_content
    except urllib.error.HTTPError as e:
        res["wall"] = time.time() - t0
        try:
            res["error"] = f"HTTP {e.code}: {e.read().decode()[:600]}"
        except Exception:
            res["error"] = f"HTTP {e.code}"
    except Exception as e:  # noqa
        res["wall"] = time.time() - t0
        res["error"] = repr(e)[:600]
    return res


def summary(res):
    tm = res.get("timings") or {}
    acc = None
    if tm.get("draft_n"):
        acc = round(100.0 * tm.get("draft_n_accepted", 0) / tm["draft_n"], 1)
    return {"wall_s": round(res.get("wall", 0), 2),
            "ttft_s": round(res["ttft"], 2) if res.get("ttft") else None,
            "t_content_s": round(res["t_content"], 2) if res.get("t_content") else None,
            "finish": res.get("finish"),
            "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
            "prefill_tps": round(tm.get("prompt_per_second", 0), 1) if tm else None,
            "gen_n": tm.get("predicted_n"),
            "gen_tps": round(tm.get("predicted_per_second", 0), 1) if tm else None,
            "draft_acc_pct": acc, "busy_before": res.get("busy_before"),
            "error": res.get("error")}


def log(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
