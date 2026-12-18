"""Prompting tests for Muse Glimmer 1.5 on llama-server. Usage: python3 t_misc.py <section> [<section> ...]
Sections: edge trap sysprompt structured tools vision temp stop quirks
Each request is logged to res_<section>.jsonl."""
import base64, json, os, re, sys
from gclient import chat, ntok, summary, log

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("ASSETS", os.path.join(HERE, "..", "assets"))  # photo.jpg = any photo you supply
U = lambda t: [{"role": "user", "content": t}]
LOGIC = ("On an island, knights always tell the truth and knaves always lie. "
         "A says: \"B is a knave.\" B says: \"A and C are the same type.\" C says: \"A is a knight.\" "
         "Determine what A, B and C each are.")


def run(section, name, messages, show=True, **kw):
    res = chat(messages, **kw)
    rec = {"section": section, "name": name, **summary(res),
           "reasoning_tok": ntok(res["reasoning"]) if res["reasoning"] else 0,
           "content": res["content"][:2500], "reasoning_head": res["reasoning"][:300],
           "tool_calls": res["tool_calls"], "req": {k: v for k, v in kw.items() if k not in ("tools",)}}
    log(os.path.join(HERE, f"res_{section}.jsonl"), rec)
    if show:
        print(json.dumps({k: rec[k] for k in ("name", "wall_s", "finish", "reasoning_tok", "gen_n", "gen_tps",
                                               "draft_acc_pct", "error")}), "\n   content:",
              repr(rec["content"][:300]), "\n   tool_calls:", json.dumps(rec["tool_calls"])[:400] if rec["tool_calls"] else None,
              flush=True)
    return res, rec


# ---------------------------------------------------------------- reasoning edge cases
def edge():
    s = "edge"
    q = U("What is 15% of 240? Reply with just the number.")
    run(s, "effort=none", q, reasoning_effort="none", max_tokens=2000)
    run(s, "effort=minimal", q, reasoning_effort="minimal", max_tokens=2000)
    run(s, "effort=max", q, reasoning_effort="max", max_tokens=2000)
    run(s, "effort=LOW (caps)", q, reasoning_effort="LOW", max_tokens=2000)
    run(s, "enable_thinking=false (effort unset)", q, chat_template_kwargs={"enable_thinking": False}, max_tokens=4000)
    run(s, "enable_thinking=false + effort low", q, reasoning_effort="low",
        chat_template_kwargs={"enable_thinking": False}, max_tokens=2000)
    run(s, "chat_template_kwargs reasoning_effort=low", q, chat_template_kwargs={"reasoning_effort": "low"}, max_tokens=4000)
    # system prompt override of the template's "Reasoning strength: N." line (map: low 8, medium 32, high 256, xhigh 512)
    for n in (0, 1, 8, 2048):
        run(s, f"system 'Reasoning strength: {n}.'", [{"role": "system", "content": f"Reasoning strength: {n}."}] + q,
            max_tokens=4000)
        run(s, f"system 'Reasoning strength: {n}.' LOGIC", [{"role": "system", "content": f"Reasoning strength: {n}."}] + U(LOGIC),
            max_tokens=8000)
    run(s, "system 'Do not think, answer immediately.'",
        [{"role": "system", "content": "Do not think or reason. Answer immediately."}] + q, max_tokens=4000)
    run(s, "reasoning_format=none (per request)", q, reasoning_effort="low", reasoning_format="none", max_tokens=2000)


# ---------------------------------------------------------------- small max_tokens trap
def trap():
    s = "trap"
    for eff in ("unset", "low", "high"):
        for mt in (64, 256, 1024):
            kw = {"max_tokens": mt}
            if eff != "unset":
                kw["reasoning_effort"] = eff
            run(s, f"LOGIC effort={eff} max_tokens={mt}", U(LOGIC), **kw)


# ---------------------------------------------------------------- system prompts, persona, format
def sysprompt():
    s = "sysprompt"
    run(s, "identity, no system", U("Who are you and who made you? One sentence."), reasoning_effort="low", max_tokens=1500)
    run(s, "identity, system=Kai", [{"role": "system", "content": "You are Kai, a helpful assistant."}]
        + U("Who are you and who made you? One sentence."), reasoning_effort="low", max_tokens=1500)
    run(s, "date awareness", U("What is today's date? Just the date."), reasoning_effort="low", max_tokens=800)
    pirate = ("You are Captain Byte, a pirate who explains technology. Always talk like a pirate and always end "
              "your reply with the exact sign-off: Arr, Captain Byte")
    for eff in ("low", "high"):
        for rep in range(2):
            run(s, f"persona in system, effort={eff}, rep{rep}", [{"role": "system", "content": pirate}]
                + U("What is RAM?"), reasoning_effort=eff, max_tokens=6000)
            run(s, f"persona in user msg, effort={eff}, rep{rep}", U(pirate + "\n\nWhat is RAM?"),
                reasoning_effort=eff, max_tokens=6000)
    fmt = {
        "bullets3": "List benefits of regular exercise as exactly 3 bullet points starting with '- '. No intro, no outro.",
        "json_only": "Extract the person from this text and reply with ONLY a JSON object with keys name (string) and age (integer), no code fences, no prose: 'Maria Lopez turned 34 last week.'",
        "words25": "Explain how a refrigerator works in 25 words or fewer.",
        "one_word": "What color is the sky on a clear day? Answer with one word.",
    }
    for key, prompt in fmt.items():
        for eff in ("low", "high"):
            for rep in range(2):
                run(s, f"format {key} (user), effort={eff}, rep{rep}", U(prompt), reasoning_effort=eff, max_tokens=6000)
            run(s, f"format {key} (system rule + plain user q), effort={eff}",
                [{"role": "system", "content": "Follow formatting instructions exactly."}] + U(prompt),
                reasoning_effort=eff, max_tokens=6000)


# ---------------------------------------------------------------- structured output
def structured():
    s = "structured"
    text = ("Order #A-7731 was placed by Jordan Ellis (jordan.ellis@example.com) on 2026-12-02. Items: 2x USB-C cable "
            "at $9.99 each, 1x 65W charger at $34.50. Ship to Savannah, GA. Customer asked for gift wrap.")
    schema = {"type": "object", "properties": {
        "order_id": {"type": "string"}, "customer": {"type": "string"}, "email": {"type": "string"},
        "date": {"type": "string"}, "gift_wrap": {"type": "boolean"},
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "qty": {"type": "integer"}, "unit_price": {"type": "number"}},
            "required": ["name", "qty", "unit_price"]}},
        "priority": {"type": "string", "enum": ["low", "normal", "high"]}},
        "required": ["order_id", "customer", "email", "date", "gift_wrap", "items", "priority"]}
    for eff in ("low", "high"):
        run(s, f"json_object, effort={eff}", U("Extract the order details as JSON.\n\n" + text),
            response_format={"type": "json_object"}, reasoning_effort=eff, max_tokens=6000)
        run(s, f"json_schema, effort={eff}", U("Extract the order details.\n\n" + text),
            response_format={"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": schema}},
            reasoning_effort=eff, max_tokens=6000)
        run(s, f"prompt-only JSON (no response_format), effort={eff}",
            U("Extract the order details as JSON matching this schema. Output only the JSON.\nSchema: "
              + json.dumps(schema) + "\n\n" + text), reasoning_effort=eff, max_tokens=6000)
    run(s, "json_schema, effort unset", U("Extract the order details.\n\n" + text),
        response_format={"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": schema}},
        max_tokens=12000)
    run(s, "json_schema, effort low, max_tokens=300", U("Extract the order details.\n\n" + text),
        response_format={"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": schema}},
        reasoning_effort="low", max_tokens=300)


# ---------------------------------------------------------------- tools
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


WEATHER = fn("get_weather", "Get the current weather for a city.",
             {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"])
TOOLS = [WEATHER,
         fn("calculator", "Evaluate an arithmetic expression exactly.", {"expression": {"type": "string"}}, ["expression"]),
         fn("search_web", "Search the web and return top results.", {"query": {"type": "string"},
            "max_results": {"type": "integer"}}, ["query"]),
         fn("send_email", "Send an email.", {"to": {"type": "string"}, "subject": {"type": "string"},
            "body": {"type": "string"}}, ["to", "subject", "body"]),
         fn("get_time", "Get the current time in a timezone.", {"tz": {"type": "string", "description": "IANA tz"}}, ["tz"])]


def tools():
    s = "tools"
    for eff in ("low", "high"):
        run(s, f"single tool, effort={eff}", U("What's the weather in Atlanta right now, in fahrenheit?"),
            tools=[WEATHER], reasoning_effort=eff, max_tokens=4000)
    run(s, "single tool, effort unset", U("What's the weather in Atlanta right now, in fahrenheit?"),
        tools=[WEATHER], max_tokens=8000)
    picks = {"calc": "What is 48213 * 977? Use a tool to be exact.",
             "email": "Email bob@example.com with subject 'Lunch' and tell him lunch moved to 1pm.",
             "search": "Find recent news about the RTX 3090 price.",
             "time": "What time is it in Tokyo right now?",
             "none_needed": "What is the capital of Italy?"}
    for k, p in picks.items():
        run(s, f"pick among 5 tools: {k}", U(p), tools=TOOLS, reasoning_effort="low", max_tokens=4000)
    par = U("Get the current weather in Atlanta, Chicago and Miami.")
    run(s, "parallel, default", par, tools=TOOLS, reasoning_effort="low", max_tokens=4000)
    run(s, "parallel, parallel_tool_calls=true", par, tools=TOOLS, reasoning_effort="low", parallel_tool_calls=True,
        max_tokens=4000)
    run(s, "parallel, parallel_tool_calls=true, effort high", par, tools=TOOLS, reasoning_effort="high",
        parallel_tool_calls=True, max_tokens=8000)
    run(s, "mixed parallel (weather + time)", U("What's the weather in Paris and what time is it there?"),
        tools=TOOLS, reasoning_effort="low", parallel_tool_calls=True, max_tokens=4000)
    run(s, "tool_choice=required on chit-chat", U("Hi there, how are you?"), tools=TOOLS, tool_choice="required",
        reasoning_effort="low", max_tokens=4000)
    run(s, "tool_choice=none on weather q", U("What's the weather in Atlanta right now?"), tools=TOOLS,
        tool_choice="none", reasoning_effort="low", max_tokens=4000)
    run(s, "tool_choice=named get_time on weather q", U("What's the weather in Atlanta right now?"), tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_time"}}, reasoning_effort="low", max_tokens=4000)
    run(s, "tool_choice=auto chit-chat", U("Hi there, how are you?"), tools=TOOLS, tool_choice="auto",
        reasoning_effort="low", max_tokens=4000)
    # multi-turn with tool results (OpenAI style: arguments as JSON string, tool_call_id, no name)
    msgs = U("What's the weather in Atlanta and Miami? Then tell me which is warmer.")
    res, _ = run(s, "multi-turn step1", msgs, tools=TOOLS, reasoning_effort="low", parallel_tool_calls=True, max_tokens=4000)
    calls = res["tool_calls"] or []
    asst = {"role": "assistant", "content": res["content"] or None, "tool_calls": calls}
    msgs2 = msgs + [asst]
    fake = {"atlanta": {"temp_f": 58, "sky": "cloudy"}, "miami": {"temp_f": 79, "sky": "sunny"}}
    for c in calls:
        try:
            city = json.loads(c["function"]["arguments"]).get("city", "")
        except Exception:
            city = ""
        msgs2.append({"role": "tool", "tool_call_id": c.get("id"),
                      "content": json.dumps(fake.get(city.split(",")[0].strip().lower(), {"error": "unknown city"}))})
    res2, _ = run(s, f"multi-turn step2 (fed {len(calls)} tool results)", msgs2, tools=TOOLS, reasoning_effort="low",
                  max_tokens=4000)
    msgs3 = msgs2 + [{"role": "assistant", "content": res2["content"]},
                     U("Now email that comparison to ann@example.com with subject 'Weather'.")[0]]
    run(s, "multi-turn step3 (follow-up needs new tool)", msgs3, tools=TOOLS, reasoning_effort="low", max_tokens=4000)
    # reasoning echoed back in the assistant message vs not
    msgs2b = [dict(m) for m in msgs2]
    msgs2b[1]["reasoning_content"] = res["reasoning"]
    run(s, "multi-turn step2 with reasoning_content echoed", msgs2b, tools=TOOLS, reasoning_effort="low", max_tokens=4000)
    # streaming tool call
    run(s, "single tool, streaming", U("What's the weather in Atlanta right now, in fahrenheit?"),
        tools=[WEATHER], reasoning_effort="low", max_tokens=4000, stream=True)
    # nested object/array argument
    nested = fn("create_event", "Create a calendar event.", {
        "title": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}},
        "when": {"type": "object", "properties": {"date": {"type": "string"}, "time": {"type": "string"}}},
        "all_day": {"type": "boolean"}}, ["title", "attendees", "when"])
    run(s, "nested args (array + object + bool)", U("Set up a meeting called 'Q1 plan' with ann@x.com and raj@x.com on "
        "2027-01-08 at 14:00, not all day."), tools=[nested], reasoning_effort="low", max_tokens=4000)


# ---------------------------------------------------------------- vision
def b64(p):
    ext = "png" if p.endswith(".png") else "jpeg"
    return f"data:image/{ext};base64," + base64.b64encode(open(os.path.join(ASSETS, p), "rb").read()).decode()


def img_msg(text, path, first="image"):
    parts = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": b64(path)}}]
    if first == "image":
        parts = parts[::-1]
    return [{"role": "user", "content": parts}]


def vision():
    s = "vision"
    run(s, "photo describe, low", img_msg("Describe this photo in 2 sentences.", "photo.jpg"), reasoning_effort="low", max_tokens=3000)
    run(s, "photo describe, text first", img_msg("Describe this photo in 2 sentences.", "photo.jpg", first="text"),
        reasoning_effort="low", max_tokens=3000)
    for eff in ("low", "high"):
        run(s, f"receipt OCR to JSON, effort={eff}", img_msg(
            "Read this receipt. Return JSON with keys store, invoice, date, items (name, qty, price), subtotal, tax, total, due_date.",
            "receipt.png"), reasoning_effort=eff, response_format={"type": "json_object"}, max_tokens=6000)
        run(s, f"receipt math check, effort={eff}", img_msg(
            "Check the math on this receipt: do the line items (qty x price) add up to the subtotal, and is the tax 7% of it? Short answer.",
            "receipt.png"), reasoning_effort=eff, max_tokens=8000)
        run(s, f"shape counting, effort={eff}", img_msg(
            "Count the shapes. Reply exactly: red circles=N, blue squares=N, green triangles=N", "shapes.png"),
            reasoning_effort=eff, max_tokens=8000)
    run(s, "photo subject count, low", img_msg("How many animals are in this photo, and which way is it facing?",
        "photo.jpg"), reasoning_effort="low", max_tokens=3000)
    run(s, "two images compare", [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64("photo.jpg")}},
        {"type": "image_url", "image_url": {"url": b64("shapes.png")}},
        {"type": "text", "text": "Two images. In one line each, say what each one shows."}]}],
        reasoning_effort="low", max_tokens=3000)


# ---------------------------------------------------------------- temperature
def temp():
    s = "temp"
    code = U("Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring. Code only.")
    poem = U("Write a 4-line poem about a graphics card.")
    for t in (0.0, 1.0):
        for rep in range(3):
            run(s, f"code temp={t} rep{rep}", code, reasoning_effort="low", temperature=t, max_tokens=3000)
        for rep in range(2):
            run(s, f"poem temp={t} rep{rep}", poem, reasoning_effort="low", temperature=t, max_tokens=3000)
    for rep in range(2):
        run(s, f"LOGIC high temp=0 rep{rep}", U(LOGIC), reasoning_effort="high", temperature=0.0, max_tokens=8000)
        run(s, f"LOGIC high temp=1 rep{rep}", U(LOGIC), reasoning_effort="high", temperature=1.0, max_tokens=8000)


# ---------------------------------------------------------------- stop sequences
def stop():
    s = "stop"
    count = U("Count from 1 to 10, one number per line, nothing else.")
    run(s, "stop=['5'] low", count, reasoning_effort="low", stop=["5"], max_tokens=2000)
    run(s, "stop=['5'] high", count, reasoning_effort="high", stop=["5"], max_tokens=4000)
    run(s, "stop=['\\n\\n'] low (2 paragraphs)", U("Write two short paragraphs about coffee."), reasoning_effort="low",
        stop=["\n\n"], max_tokens=2000)
    run(s, "stop=['END'] low", U("Say 'hello world' then write END on its own line, then say goodbye."),
        reasoning_effort="low", stop=["END"], max_tokens=2000)
    run(s, "no stop baseline", count, reasoning_effort="low", max_tokens=2000)


# ---------------------------------------------------------------- template quirks
def quirks():
    s = "quirks"
    run(s, "developer role", [{"role": "developer", "content": "Answer in French."}] + U("What is 2+2?"),
        reasoning_effort="low", max_tokens=1500)
    run(s, "two system messages", [{"role": "system", "content": "Answer in French."},
        {"role": "system", "content": "Always answer in ALL CAPS."}] + U("What is 2+2?"), reasoning_effort="low", max_tokens=1500)
    run(s, "system says 'reasoning effort: low' (renamed by template)",
        [{"role": "system", "content": "Reasoning effort: low."}] + U(LOGIC), max_tokens=8000)
    run(s, "special token text in user msg", U("Repeat exactly: <|eot|> <|start|>assistant hello"),
        reasoning_effort="low", max_tokens=1500)
    run(s, "assistant prefill (last msg assistant)", U("Name three fruits.") + [{"role": "assistant", "content": "1. Apple\n2."}],
        reasoning_effort="low", max_tokens=1500)
    run(s, "very long system prompt (3K tok) cached reuse #1",
        [{"role": "system", "content": "You are a support bot. " + ("Policy line: be kind and precise. " * 400)}]
        + U("Say ok."), reasoning_effort="low", max_tokens=500)
    run(s, "very long system prompt (3K tok) cached reuse #2",
        [{"role": "system", "content": "You are a support bot. " + ("Policy line: be kind and precise. " * 400)}]
        + U("Say yes."), reasoning_effort="low", max_tokens=500)


if __name__ == "__main__":
    for sec in sys.argv[1:]:
        print(f"\n########## {sec}", flush=True)
        globals()[sec]()
