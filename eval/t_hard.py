"""Harder tasks where effort should matter: x reps per effort, streaming, sequential."""
import json, os, re, sys
from gclient import chat, ntok, summary, log

OUT = sys.argv[1] if len(sys.argv) > 1 else "res_hard.jsonl"
REPS = int(os.environ.get("REPS", "2"))
TASKS = [
    ("domino", "In how many ways can a 3 x 8 rectangle be tiled completely with 1 x 2 dominoes? "
               "End with one line exactly in the form: ANSWER: <number>", "153"),
    ("digits", "Let S be the sum of the digits of every integer from 1 to 999 inclusive (add all digits of all those "
               "numbers). Then let T be S modulo 37. What is T? End with one line exactly in the form: ANSWER: <number>",
     str((sum(sum(map(int, str(i))) for i in range(1, 1000))) % 37)),
    ("schedule", "Five meetings A, B, C, D, E must be put in 5 consecutive one-hour slots (1 to 5). Rules: B is before D. "
                 "A is not in slot 1 or slot 5. C is immediately after A. E is in an earlier slot than A. D is not in slot 5. "
                 "How many valid schedules are there? End with one line exactly in the form: ANSWER: <number>", None),
]


def count_sched():
    import itertools
    n = 0
    for p in itertools.permutations("ABCDE"):
        s = {m: i + 1 for i, m in enumerate(p)}
        if s["B"] < s["D"] and s["A"] not in (1, 5) and s["C"] == s["A"] + 1 and s["E"] < s["A"] and s["D"] != 5:
            n += 1
    return str(n)


TASKS[2] = (TASKS[2][0], TASKS[2][1], count_sched())
print("expected:", [(t[0], t[2]) for t in TASKS], flush=True)
for rep in range(REPS):
    for tname, prompt, ans in TASKS:
        for eff in ["unset", "low", "medium", "high", "xhigh"]:
            kw = dict(stream=True, max_tokens=32000)
            if eff != "unset":
                kw["reasoning_effort"] = eff
            res = chat([{"role": "user", "content": prompt}], **kw)
            m = re.findall(r"ANSWER:\s*\**\s*([0-9,]+)", res["content"])
            got = m[-1].replace(",", "") if m else None
            rec = {"task": tname, "effort": eff, "rep": rep, **summary(res), "reasoning_tok": ntok(res["reasoning"]),
                   "content_tok": ntok(res["content"]), "got": got, "expected": ans, "correct": got == ans,
                   "content": res["content"][-600:]}
            log(OUT, rec)
            print(json.dumps({k: rec[k] for k in ("task", "effort", "rep", "wall_s", "t_content_s", "reasoning_tok",
                                                   "gen_tps", "draft_acc_pct", "got", "expected", "correct", "finish",
                                                   "busy_before")}), flush=True)
