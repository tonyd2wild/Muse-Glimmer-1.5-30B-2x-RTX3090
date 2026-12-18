import json, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
tasks = []
for r in rows:
    if r["task"] not in tasks: tasks.append(r["task"])
med = lambda xs: round(st.median(xs), 2) if xs else None
print("task | effort | n | correct | wall med (min-max) s | time to answer med s | reasoning tok med (min-max) | answer tok med | gen tok/s med | draft acc % med")
for t in tasks:
    for e in ["unset", "low", "medium", "high", "xhigh"]:
        rs = [r for r in rows if r["task"] == t and r["effort"] == e and not r.get("error")]
        if not rs: continue
        w = [r["wall_s"] for r in rs]; rt = [r["reasoning_tok"] for r in rs]
        print(f"{t} | {e} | {len(rs)} | {sum(1 for r in rs if r['correct'])}/{len(rs)} | {med(w)} ({min(w)}-{max(w)}) | "
              f"{med([r['t_content_s'] for r in rs if r.get('t_content_s')])} | {med(rt)} ({min(rt)}-{max(rt)}) | "
              f"{med([r.get('content_tok', 0) for r in rs])} | {med([r['gen_tps'] for r in rs])} | {med([r['draft_acc_pct'] for r in rs if r['draft_acc_pct'] is not None])}")
print("\nALL TASKS by effort:")
for e in ["unset", "low", "medium", "high", "xhigh"]:
    rs = [r for r in rows if r["effort"] == e and not r.get("error")]
    if not rs: continue
    print(e, "n", len(rs), "correct", sum(1 for r in rs if r["correct"]), "wall med", med([r["wall_s"] for r in rs]),
          "reasoning med", med([r["reasoning_tok"] for r in rs]), "max", max(r["reasoning_tok"] for r in rs),
          "gen tps med", med([r["gen_tps"] for r in rs]), "acc med", med([r["draft_acc_pct"] for r in rs if r["draft_acc_pct"]]),
          "busy>0:", sum(1 for r in rs if r["busy_before"]))
