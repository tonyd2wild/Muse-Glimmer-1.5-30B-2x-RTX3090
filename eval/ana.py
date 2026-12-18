import json, re, sys, os
def load(f):
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
def strip_fence(c):
    c = c.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", c, re.S)
    return m.group(1) if m else c
def jparse(c):
    try: return json.loads(c), "raw"
    except Exception: pass
    try: return json.loads(strip_fence(c)), "fenced"
    except Exception: return None, "invalid"
sec = sys.argv[1]
rows = load(f"res_{sec}.jsonl")
for r in rows:
    c = r["content"]; n = r["name"]; extra = ""
    if sec == "sysprompt":
        if "persona" in n:
            extra = f"signoff={'Arr, Captain Byte' in c[-60:]} pirate_words={sum(c.lower().count(w) for w in ['arr','matey','ye ','aye','ahoy'])} words={len(c.split())}"
        elif "bullets3" in n:
            lines = [l for l in c.strip().splitlines() if l.strip()]
            extra = f"bullet_lines={sum(1 for l in lines if l.lstrip().startswith('- '))} total_lines={len(lines)}"
        elif "json_only" in n:
            o, how = jparse(c); extra = f"json={how} obj={o}"
        elif "words25" in n:
            extra = f"words={len(c.split())}"
        elif "one_word" in n:
            extra = f"words={len(c.split())} {c!r}"
        else:
            extra = repr(c[:200])
    elif sec == "structured":
        o, how = jparse(c)
        extra = f"json={how} keys={sorted(o.keys()) if isinstance(o, dict) else None}"
        if isinstance(o, dict):
            extra += f" items={o.get('items')} priority={o.get('priority')} gift={o.get('gift_wrap')}"
    elif sec in ("tools",):
        tc = r.get("tool_calls") or []
        merged = {}
        for t in tc:
            i = t.get("index", len(merged))
            m = merged.setdefault(i, {"name": "", "arguments": ""})
            f = t.get("function", {})
            m["name"] += f.get("name") or ""
            m["arguments"] += f.get("arguments") or ""
        extra = f"calls={[(m['name'], m['arguments']) for m in merged.values()]} n_deltas={len(tc)} content={c[:160]!r}"
    else:
        extra = repr(c[:300])
    print(f"- {n} | wall {r['wall_s']} | reas {r['reasoning_tok']} | gen {r['gen_n']} @ {r['gen_tps']} acc {r['draft_acc_pct']} | fin {r['finish']} | err {r['error'][:120] if r['error'] else None}\n    {extra}")
