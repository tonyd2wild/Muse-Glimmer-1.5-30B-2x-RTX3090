import json, os
from gclient import chat, ntok, summary, log
from t_misc import LOGIC, U, run
s = "followup"
MATH = "How many integers from 1 to 2000 inclusive are divisible by 6 or by 15, but not by 10?"
for rep in range(int(os.environ.get("EFF_REPS", "0"))):
    for eff in ("none", "unset", "low", "xhigh"):
        kw = {"max_tokens": 12000}
        if eff != "unset":
            kw["reasoning_effort"] = eff
        run(s, f"LOGIC effort={eff} rep{rep}", U(LOGIC), **kw)
        run(s, f"MATH effort={eff} rep{rep}", U(MATH), **kw)
run(s, "system 'Reasoning strength: 8.' + param xhigh (LOGIC)", [{"role": "system", "content": "Reasoning strength: 8."}] + U(LOGIC),
    reasoning_effort="xhigh", max_tokens=12000)
run(s, "system 'Reasoning strength: 512.' + param low (LOGIC)", [{"role": "system", "content": "Reasoning strength: 512."}] + U(LOGIC),
    reasoning_effort="low", max_tokens=12000)
run(s, "system 'Reasoning strength: 4096.' (MATH)", [{"role": "system", "content": "Reasoning strength: 4096."}] + U(MATH),
    max_tokens=24000)
from t_misc import TOOLS
for rep in range(1):
    run(s, f"tool_choice=none weather q rep{rep}", U("What's the weather in Atlanta right now?"), tools=TOOLS,
        tool_choice="none", reasoning_effort="low", max_tokens=4000)
    run(s, f"tool_choice=none capital q rep{rep}", U("What is the capital of Italy?"), tools=TOOLS,
        tool_choice="none", reasoning_effort="low", max_tokens=4000)
    run(s, f"tool_choice=named get_time on weather q rep{rep}", U("What's the weather in Atlanta right now?"), tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_time"}}, reasoning_effort="low", max_tokens=4000)
    run(s, f"tool_choice=named calculator on neutral q rep{rep}", U("Help me with 12 times 12."), tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "calculator"}}, reasoning_effort="low", max_tokens=4000)
    run(s, f"tool_choice=required weather q rep{rep}", U("What's the weather in Atlanta right now?"), tools=TOOLS,
        tool_choice="required", reasoning_effort="low", max_tokens=4000)
