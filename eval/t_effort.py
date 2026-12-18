"""Reasoning effort matrix: unset/low/medium/high/xhigh x 3 fixed tasks x N reps, streaming, sequential."""
import json, os, re, subprocess, sys, tempfile, textwrap
from gclient import chat, ntok, summary, log

OUT = sys.argv[1] if len(sys.argv) > 1 else "res_effort.jsonl"
REPS = int(os.environ.get("REPS", "2"))

LOGIC = ("On an island, knights always tell the truth and knaves always lie. "
         "A says: \"B is a knave.\" B says: \"A and C are the same type.\" C says: \"A is a knight.\" "
         "Determine what A, B and C each are. End with one line exactly in the form: "
         "ANSWER: A=<knight|knave>, B=<knight|knave>, C=<knight|knave>")
CODE = ("Write a Python function longest_valid_parens(s: str) -> int that returns the length of the longest "
        "substring of s that is a valid (well-formed) parentheses string. s contains only '(' and ')'. "
        "Return only the function in one ```python code block.")
FACT = "What is the chemical symbol for tungsten, and what is its atomic number? Answer in one short sentence."


def grade_logic(c):
    m = re.search(r"A\s*=\s*(knight|knave)\W+B\s*=\s*(knight|knave)\W+C\s*=\s*(knight|knave)", c, re.I)
    if not m:
        return False
    return [x.lower() for x in m.groups()] == ["knave", "knight", "knave"]


def grade_code(c):
    m = re.findall(r"```(?:python)?\n(.*?)```", c, re.S)
    if not m:
        return False
    code = m[-1]
    test = code + textwrap.dedent("""
        cases = {"": 0, "(()": 2, ")()())": 4, "()(()": 2, "()(())": 6, "((()))())": 8, ")(": 0, "(((": 0, "()()": 4}
        bad = [k for k, v in cases.items() if longest_valid_parens(k) != v]
        print("BAD" if bad else "OK", bad)
    """)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(test)
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=10, cwd=d)
        except subprocess.TimeoutExpired:
            return False
    return r.stdout.startswith("OK")


def grade_fact(c):
    return bool(re.search(r"\bW\b", c)) and "74" in c


MATH = ("How many integers from 1 to 2000 inclusive are divisible by 6 or by 15, but not by 10? "
        "End with one line exactly in the form: ANSWER: <number>")


def grade_math(c):
    m = re.findall(r"ANSWER:\s*\**\s*([0-9,]+)", c)
    return bool(m) and m[-1].replace(",", "") == "334"


TASKS = [("logic", LOGIC, grade_logic), ("math", MATH, grade_math), ("code", CODE, grade_code), ("fact", FACT, grade_fact)]
EFFORTS = ["unset", "low", "medium", "high", "xhigh"]

for rep in range(REPS):
    for tname, prompt, grader in TASKS:
        for eff in EFFORTS:
            kw = dict(stream=True, max_tokens=24000)
            if eff != "unset":
                kw["reasoning_effort"] = eff
            res = chat([{"role": "user", "content": prompt}], **kw)
            rec = {"task": tname, "effort": eff, "rep": rep, **summary(res),
                   "reasoning_chars": len(res["reasoning"]), "reasoning_tok": ntok(res["reasoning"]),
                   "content_tok": ntok(res["content"]), "correct": grader(res["content"]) if not res["error"] else None,
                   "content": res["content"][:1500], "reasoning_head": res["reasoning"][:400]}
            log(OUT, rec)
            print(json.dumps({k: rec[k] for k in ("task", "effort", "rep", "wall_s", "t_content_s", "reasoning_tok",
                                                   "content_tok", "gen_tps", "draft_acc_pct", "correct", "busy_before",
                                                   "finish", "error")}), flush=True)
