#!/usr/bin/env python3
"""Short smoke tests for Muse Glimmer 1.5 on llama-server (stdlib only, a handful of single requests).
Usage: python3 -I scripts/smoke.py [base_url] [models low code image tool]
       base_url defaults to $GLIMMER_URL or http://localhost:8021
"""
import base64, json, os, sys, time, urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GLIMMER_URL", "http://localhost:8021")).rstrip("/")
MODEL = os.environ.get("GLIMMER_MODEL", "muse-glimmer-1.5-30b")
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")


def call(path, body=None, timeout=600):
    req = urllib.request.Request(BASE + path, method="POST" if body else "GET")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    t = time.time()
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        out = json.loads(r.read())
    return out, time.time() - t


def chat(messages, **kw):
    body = {"model": MODEL, "messages": messages, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
    body.update(kw)
    return call("/v1/chat/completions", body)


def show(name, out, dt):
    m = out["choices"][0]["message"]
    tm = out.get("timings", {})
    print(f"\n=== {name}  ({dt:.1f}s wall, finish={out['choices'][0].get('finish_reason')})")
    rc = m.get("reasoning_content") or ""
    if rc:
        print(f"  reasoning_content: {len(rc)} chars: {rc[:160]!r}")
    print(f"  content: {(m.get('content') or '')[:600]!r}")
    if m.get("tool_calls"):
        print(f"  tool_calls: {json.dumps(m['tool_calls'])[:400]}")
    if tm:
        acc = ""
        if tm.get("draft_n"):
            acc = (f", draft accepted {tm.get('draft_n_accepted')}/{tm.get('draft_n')} = "
                   f"{100.0 * tm.get('draft_n_accepted', 0) / tm['draft_n']:.1f}%")
        print(f"  prompt {tm.get('prompt_n')} tok @ {tm.get('prompt_per_second', 0):.1f} tok/s; "
              f"gen {tm.get('predicted_n')} tok @ {tm.get('predicted_per_second', 0):.1f} tok/s{acc}")


which = sys.argv[2:] or ["models", "low", "code", "image", "tool"]

if "models" in which:
    out, dt = call("/v1/models")
    print("=== /v1/models:", json.dumps([d["id"] for d in out["data"]]))

if "low" in which:
    show("chat, reasoning_effort=low", *chat(
        [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
        reasoning_effort="low", max_tokens=512))

if "code" in which:
    show("code, reasoning_effort=low (throughput + draft acceptance)", *chat(
        [{"role": "user", "content": "Write a Python function is_palindrome(s) that ignores case and "
                                     "non-alphanumeric characters, plus 4 pytest unit tests. Code only."}],
        reasoning_effort="low", max_tokens=1200))

if "image" in which:
    img = base64.b64encode(open(os.path.join(ASSETS, "shapes.png"), "rb").read()).decode()
    show("image (assets/shapes.png: 7 red circles, 4 blue squares, 2 green triangles)", *chat(
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
            {"type": "text", "text": "Count the shapes. Reply exactly: red circles=N, blue squares=N, green triangles=N"}]}],
        reasoning_effort="low", max_tokens=2000))

if "tool" in which:
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]
    show("tool call (get_weather)", *chat(
        [{"role": "user", "content": "What's the weather in Atlanta right now, in fahrenheit?"}],
        tools=tools, tool_choice="auto", reasoning_effort="low", max_tokens=1000))
