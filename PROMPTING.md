# Prompting Muse Glimmer 1.5 30B (llama.cpp, measured)

How different prompts and request options behave on Muse Glimmer 1.5 30B served by `llama-server` with this
repo's recipe (Q4_K + DFlash-2, 8 slots, `--jinja`). Every number below comes from real requests against the live
server on 2026-12-18: about 250 requests, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64) unless noted.
The test code is in `eval/`, raw results in `results/`.

**How to read the timings.** The reasoning-effort matrix (section 1) and the bench numbers were run one request at a
time on a quiet server, so their seconds and tok/s are clean. The other sections ran 1-3 of our requests at once,
on a server that ~38 agents had just started using, so their tok/s are lower and noisier: trust the token counts
and pass/fail there, not the speed.

## Headline findings

1. **The model always reasons first.** `reasoning_effort` only sets how much (and the default is `xhigh`).
   `low` answered all 12 easy test tasks correctly with a median of 113 reasoning tokens and 1.6 s; leaving it unset
   took a median 752 reasoning tokens and 5.9 s for the same 12/12.
2. **There is no off switch.** `reasoning_effort: "none"` is silently ignored (you get the `xhigh` default),
   `chat_template_kwargs: {"enable_thinking": false}` does nothing, `minimal` / `max` return HTTP 400 and `"LOW"`
   (wrong case) returns HTTP 500. Use `low`.
3. **Small `max_tokens` returns an empty answer.** The reasoning counts against `max_tokens`. At the default effort,
   even 1,024 tokens ran out mid-reasoning on a simple logic puzzle (`content: ""`, `finish_reason: "length"`).
4. **Stop sequences also fire inside the reasoning.** `stop: ["END"]` or `stop: ["5"]` ended the request before the
   answer started, with empty `content`.
5. **A system prompt line "Reasoning strength: N." overrides `reasoning_effort`.** It is a hidden dial
   (N = 2048 thought longer than `xhigh`). And writing "Reasoning effort: low" in a system prompt backfires: the
   template renames it and drops your `reasoning_effort`, so the model thinks at about `xhigh` length.
6. **Tool calling is strong** (right tool 5/5, parallel calls by default, nested arguments, multi-turn with tool
   results) but **`tool_choice: "none"` crashes with HTTP 500** when the model wants a tool, and a named
   `tool_choice` is not enforced. Remove `tools` instead of using `"none"`.
7. **Vision is reliable on documents and counting:** receipt to exact JSON, its math checked, and 7 / 4 / 2 shapes
   counted correctly at both `low` and `high`. An image costs about 1 token per 27 x 27 pixels.
8. **Throughput depends on what the model writes:** tool calls ~260 tok/s, code ~215-230, long reasoning ~189, but
   plain prose ~88 and a pirate persona under 45, because the drafter guesses those far less often.

## 1. Reasoning effort: low / medium / high / xhigh / unset

**Pattern:** `"reasoning_effort": "low" | "medium" | "high" | "xhigh"`, or leave it out (= `xhigh`).

Four fixed tasks, 3 runs each per effort, streaming, one request at a time, `max_tokens` 24,000: a knights-and-knaves
puzzle, an inclusion-exclusion count (answer 334), a coding task (longest valid parentheses, graded by running 9
test cases), and a one-line fact (tungsten: W, 74).

| Effort | Correct | Wall time, median | Reasoning tokens, median (max) | Gen tok/s, median | Draft acceptance |
|---|---|---|---|---|---|
| `low` | 12 / 12 | **1.6 s** | **113** (218) | 177 | 35% |
| `medium` | 12 / 12 | 3.2 s | 361 (670) | 154 | 31% |
| `high` | 12 / 12 | 7.0 s | 851 (1,207) | 137 | 27% |
| `xhigh` | 12 / 12 | 5.6 s | 739 (1,248) | 140 | 26% |
| unset (= `xhigh`) | 12 / 12 | 5.9 s | 752 (1,266) | 145 | 27% |

Per task, median wall time: logic 2.2 s (`low`) vs 9.0 s (unset); code 0.95 s vs 4.6 s; the fact 0.42 s vs 3.2 s.
The code answer was 88 tokens at every effort: only the thinking changed.

Three harder tasks (3x8 domino tilings = 153, a digit-sum modulo, a 5-meeting scheduling count), run under background
load so ignore the seconds:

| Effort | Domino tilings | Digit sum | Schedule | Reasoning tokens on the domino task |
|---|---|---|---|---|
| `low` | **1 of 2 right** (one run answered 71) | right | right | 937 / 236 |
| `medium` | 2 of 2 right | right | right | 1,656 / 1,603 |
| `high` | right | right | right | 3,010 |
| `xhigh` / unset | right (3 runs) | right | right | 3,129-3,213 |

What we saw: `high` and `xhigh` think about the same amount on these tasks; `low` is 3-8x faster and was right on
everything except one of two runs of the hardest counting problem. Draft acceptance (and so tok/s) drops as the
reasoning gets longer.

- **Do:** default to `low` for chat, extraction, tool routing and short answers. Use `medium` for multi-step math or
  logic, `high` for hard problems and real coding work (Meta also recommends `high`/`xhigh` for agentic coding).
- **Don't:** leave it unset on latency-sensitive paths. Unset means `xhigh`.

## 2. Turning thinking off (you can't) and the knobs that look like they would

| Request | Result |
|---|---|
| `"reasoning_effort": "none"` | HTTP 200, **ignored**: 980 / 1,075 reasoning tokens on the logic / math tasks, same as unset |
| `"chat_template_kwargs": {"enable_thinking": false}` | Ignored: still reasoned (100 tokens on a one-line arithmetic question). The template never reads it |
| `"chat_template_kwargs": {"reasoning_effort": "low"}` | Works, same as `"reasoning_effort": "low"` |
| `"reasoning_effort": "minimal"` or `"max"` | HTTP 400 "not supported by the chat template, supported levels: low, medium, high, xhigh" |
| `"reasoning_effort": "LOW"` | **HTTP 500** (a template exception). Values are case-sensitive |
| system prompt "Do not think or reason. Answer immediately." | Still reasoned (68 tokens on a one-line question) |
| `"reasoning_format": "none"` per request | No `reasoning_content`; the raw channel markup leaks into `content`: `" to=self<\|message\|>...<\|eom\|><\|start\|>assistant to=user<\|message\|>36<\|eot\|>"` |
| last message is a partial assistant message ("prefill") | **Zero reasoning tokens**, but wrong answers on anything that needs thought (the 334 count came back as 266 and 233) |

**The hidden dial: "Reasoning strength: N."** The chat template turns `reasoning_effort` into a system line
`Reasoning strength: N.` with low = 8, medium = 32, high = 256, xhigh = 512. If your system prompt already contains
`reasoning strength:`, the template does not add its own line, so your number wins over the request parameter:

| System prompt | `reasoning_effort` param | Reasoning tokens (logic puzzle) |
|---|---|---|
| `Reasoning strength: 0.` or `1.` | unset | 147-169 (like `low`; still not zero) |
| `Reasoning strength: 8.` | `xhigh` | **244** (system wins) |
| `Reasoning strength: 512.` | `low` | **1,050** (system wins) |
| `Reasoning strength: 2048.` | unset | 1,357 (more than `xhigh`) |
| `Reasoning effort: low.` | unset | **871** (the template renames "effort" to "strength", and "low" is not a number) |

- **Do:** use `reasoning_effort` (or `chat_template_kwargs.reasoning_effort`) with a lowercase level. Use a
  numeric "Reasoning strength: N." system line only if you want a level between or above the presets, and know it
  overrides the API parameter for every request using that system prompt.
- **Don't:** send `none`, `enable_thinking`, `reasoning_format: none`, or write "reasoning effort" in a system prompt.
  Don't use assistant prefill as a "no thinking" mode for anything that needs reasoning.

## 3. The small `max_tokens` trap

Reasoning tokens count against `max_tokens`. When the limit hits during the reasoning you get `content: ""` and
`finish_reason: "length"`, with the half-finished thought in `reasoning_content`.

Same logic puzzle (no answer-format line):

| Effort | max_tokens 64 | 256 | 1,024 |
|---|---|---|---|
| unset | empty | empty | **empty** (1,021 reasoning tokens used) |
| `low` | empty | empty | answered (284 reasoning + 315 answer tokens) |
| `high` | empty | empty | **empty** |

Largest totals we saw (reasoning + answer): `low` 379 on easy tasks and ~1,000 on the hard counting task;
`medium` ~1,700; `high` / `xhigh` ~3,300 on the hard tasks, plus whatever the answer itself needs.

| Effort | Safe `max_tokens` (plus the answer you expect) |
|---|---|
| `low` | 2,000 |
| `medium` | 4,000 |
| `high` | 8,000 |
| `xhigh` / unset | 16,000 |

- **Do:** always check `finish_reason`. If it is `length` and `content` is empty, raise `max_tokens` or lower the effort.
- **Don't:** copy `max_tokens: 256` habits from non-reasoning models. Don't treat empty `content` as "the model refused".

## 4. System prompts, persona, format instructions

| Test | Result |
|---|---|
| "Who are you and who made you?" with no system prompt | "I am **Muse Spark**, an AI assistant created by Meta." (it does not call itself Glimmer) |
| Same with system "You are Kai, a helpful assistant." | "I am Kai, a helpful assistant made by Meta." |
| "What is today's date?" | Correct (`2026-12-18`): the template puts the current date and a 2026-02-28 knowledge cutoff into every system prompt |
| Pirate persona with an exact sign-off line, in the system prompt vs in the user message, `low` and `high`, 2 runs each | **8 / 8** in character and ending with the exact sign-off. No difference between system and user placement |
| "Exactly 3 bullet points starting with '- '. No intro, no outro." | 6 / 6 exactly 3 bullet lines and nothing else |
| "Reply with ONLY a JSON object ... no code fences" (no `response_format`) | 6 / 6 valid raw JSON, no fences, correct values |
| "25 words or fewer" | 6 / 6 within the limit (17-25 words) |
| "Answer with one word" | 6 / 6 one word |
| Two system messages (French + ALL CAPS) | Both followed: "2 + 2 FAIT 4" |
| `developer` role as the first message | Treated like a system message |

Persona text was the slowest thing we generated: the pirate answers ran at 7-11% draft acceptance (27-42 tok/s
while 2-3 of our requests ran) versus 25-50% for normal answers.

- **Do:** put stable rules (persona, format, tone) in the system prompt so they are cached across requests
  (a 3,362-token system prompt was reused from cache on the next request: 5 new prompt tokens instead of 3,362).
  Give it a name in the system prompt if the product should not say "Muse Spark".
- **Don't:** expect format instructions to need `high` effort: `low` followed them all.

## 5. Structured output (`response_format`)

Order-extraction prompt (8 fields, an items array, a boolean and an enum `priority` that the text does not mention):

| Mode | Valid JSON | Follows the schema | Notes |
|---|---|---|---|
| `{"type": "json_object"}`, `low` / `high` | 2 / 2 | n/a | Valid, but picks its own key names (`customer_name` vs `customer`, `quantity` vs `qty`) and they changed between runs |
| `{"type": "json_schema", "json_schema": {"strict": true, "schema": ...}}`, `low` / `high` / unset | 3 / 3 | 3 / 3 | Exact keys and types. The required `priority` enum was filled with a guess ("high") because the text had none |
| Schema pasted into the prompt, no `response_format`, `low` / `high` | 2 / 2 | 2 / 2 | Also exact, raw JSON with no fences |
| `json_schema`, `low`, `max_tokens: 300` | 1 / 1 | yes | Fit, because `low` reasoned 98 tokens |

The model still reasons before the JSON (`low` ~100 tokens, `high` ~700-970, unset 1,224 and 24 s). All 4
`json_schema` runs picked "high" for the missing priority; the two prompt-only runs picked "normal". The template
also copies the schema into the system prompt, so the model sees it even before the grammar constrains it.

- **Do:** use `json_schema` when downstream code needs exact keys. Pair it with `low` unless the extraction is hard.
  Give optional facts an escape value (for example add `"unknown"` to an enum, or make the field nullable).
- **Don't:** use `json_object` when key names matter. Don't make a field required if the input may not contain it,
  or the model will invent one.

## 6. Tool calling

Five tools (`get_weather`, `calculator`, `search_web`, `send_email`, `get_time`), OpenAI format, `--jinja`.

| Test | Result |
|---|---|
| Single tool, `low` / `high` / unset | Correct call every time: `get_weather {"city":"Atlanta","unit":"f"}`, `finish_reason: "tool_calls"`. Unset took only 25 reasoning tokens (1.9 s) |
| Pick the right one of 5 tools (math, email, search, time zone, no tool needed) | **5 / 5** right, including answering "capital of Italy" directly with no call and `tz: "Asia/Tokyo"` |
| "Weather in Atlanta, Chicago and Miami" | **3 parallel calls in one turn by default** (also with `parallel_tool_calls: true`, also at `high`) |
| "Weather in Paris and what time is it there" | 2 different tools in parallel: `get_weather` + `get_time {"tz":"Europe/Paris"}` |
| Nested arguments (array + object + boolean) | Exact: `{"title":"Q1 plan","attendees":["ann@x.com","raj@x.com"],"when":{"date":"2027-01-08","time":"14:00"},"all_day":false}` |
| Multi-turn: 2 calls, then tool results as `{"role":"tool","tool_call_id":...}` (no `name`), arguments as JSON strings | Correct final answer from the tool data ("Miami is warmer, by 21°F"); a follow-up asking to email it produced a correct `send_email` call with that text |
| Streaming tool call | Works (arrives as deltas: assemble by `index`) |
| `tool_choice: "required"` on "Hi there, how are you?" | Forced 2 made-up calls (`search_web "weather"`, `get_weather "New York"`) |
| `tool_choice: "auto"` on the same chit-chat | Plain answer, no call |
| **`tool_choice: "none"`** on a weather question (with tools in the request) | **HTTP 500** "The model produced output that does not match the expected peg-native format", 2 of 2 times. On a question that needs no tool it works |
| **Named `tool_choice`** (`get_time`) on a weather question | **Not enforced:** called `get_weather` both times |

The model also writes a short user-visible line next to its tool calls ("Checking the current weather in Atlanta in
Fahrenheit."): it is in `message.content` alongside `tool_calls`. Tool definitions are verbose in this template: one
tool adds about 520 prompt tokens, five tools about 780, all cached after the first request.

- **Do:** use `tool_choice: "auto"` (or leave it out). To forbid tools for one turn, send the request without
  `tools`. Send tool results with `tool_call_id`; `name` is optional. Expect parallel calls and handle a list.
- **Don't:** use `tool_choice: "none"` or rely on a named `tool_choice`. Don't use `"required"` on turns where a
  tool might not make sense. Don't print `content` as the final answer when `tool_calls` is present: it is the
  pre-tool status line.

## 7. Vision

`--mmproj` loaded, `--image-max-tokens 4096`. Test images: a 384 x 384 photo, a generated 900 x 620 receipt
(`assets/receipt.png`), and a generated 900 x 600 shape image (`assets/shapes.png`, 7 red circles, 4 blue squares,
2 green triangles).

| Prompt | `low` | `high` |
|---|---|---|
| "Describe this photo in 2 sentences." | Accurate and specific (animal, facing direction, background) | n/a |
| Receipt to JSON (store, invoice, date, items, subtotal, tax, total, due date), `json_object` | All fields exact, 4.2 s | Exact, 16.4 s |
| "Check the math on this receipt" | Correct: line items = $189.80, 7% = $13.29, total $203.09 | Correct |
| "Count the shapes. Reply exactly: red circles=N, ..." | **red circles=7, blue squares=4, green triangles=2** | Same |
| Two images in one message | Described each correctly | n/a |
| Image before vs after the text in the content array | No difference | n/a |

Image cost: the 384 x 384 photo was ~190 prompt tokens and each 900 x 600 image ~730 (about one token per 27 x 27
pixels, capped at 4,096 tokens per image).

- **Do:** use `low` for OCR, extraction and counting; it was right every time here and 3-4x faster than `high`.
  Downscale big screenshots if you do not need the detail: the token cost grows with pixels.
- **Don't:** send many full-resolution images per request to an agent that loops; they are re-sent each turn.

## 8. Long context: needle in ~80K tokens

One request with an 80,198-token log (synthetic sentences), a distractor ("access code for the Falcon vault is
2284-OSPREY" at 30% depth), the needle ("access code for the Heron vault is 7319-KESTREL" at 50%) and a second
fact at 85%, `low` effort, while other agents were also using the server:

| Question | Answer | Prompt processed | Time to first token | Total |
|---|---|---|---|---|
| Heron vault code | **7319-KESTREL** (correct, ignored the distractor) | 80,198 tokens at 1,141 tok/s | 77 s | 87 s |
| Same document, new question at the end (favorite tea at 85% depth) | **smoked lapsang souchong** (correct) | 519 new tokens, **79,826 reused from cache** | 5.2 s | 6.1 s |

On a quiet server, a cold 16K-token prompt processes at ~1,650 tok/s (bench, 10 s to first token) and an earlier
46K-token run at 1,689 tok/s.

- **Do:** keep the big document at the start and put the changing question at the end, so the next request reuses
  the cached prefix (same slot). For many agents, this is what keeps long contexts fast.
- **Don't:** rebuild the prompt with the document after per-turn content (timestamps, tool output) or the cache misses
  and you pay the full prefill again.

## 9. Temperature 0 vs the recommended 1.0

| Test | temp 0 | temp 1.0 |
|---|---|---|
| Fibonacci function (code), 3 runs, draft acceptance | 46 / 37 / 46% | 38 / 48 / 37% |
| Same, outputs identical across runs? | 2 of 3 identical | all different |
| 4-line poem, 2 runs, acceptance | 10 / 12% | 7 / 9% |
| Logic puzzle at `high`, 2 runs, acceptance | 30 / 33% | 25 / 28% |
| Logic puzzle answers | all correct | all correct |

Temperature 0 is **not deterministic** here: with other requests running at the same time, batch composition changes
the math enough to change outputs (2 of 3 code answers matched, the 2 poems differed). It raises draft acceptance
a few points (about +5 on reasoning), so it is slightly faster.

- **Do:** keep Meta's 1.0 / 0.95 / 64 for general use. Use 0 (or low temperature) for extraction and tool routing if
  you like, for a small speed gain.
- **Don't:** rely on temperature 0 for reproducible outputs on a shared server.

Note: the server also applies llama.cpp's default `min_p` 0.05 on top of Meta's settings unless you send `min_p`.

## 10. Stop sequences

| Request | `content` |
|---|---|
| "Count 1 to 10, one per line", `stop: ["5"]`, `low` | `"1\n2\n3\n4\n"` (worked) |
| Same at `high` | **`""`**: the reasoning contained a "5", the request stopped there |
| "Say hello world, then END, then goodbye", `stop: ["END"]`, `low` | **`""`**: "END" appeared in the reasoning first |
| "Two short paragraphs", `stop: ["\n\n"]`, `low` | First paragraph only (worked) |

- **Do:** use stop strings that cannot appear in the reasoning (unusual delimiters like `<<<END>>>`), or cut the
  answer client-side.
- **Don't:** use common words, digits or punctuation as stop strings with this model.

## 11. Template quirks worth knowing

- The template wraps everything in channels (`to=self` for reasoning, `to=commentary` for user-visible updates,
  `to=user` for the answer, `<|eot|>` / `<|eom|>`). `llama-server --jinja` parses them into `reasoning_content`,
  `content` and `tool_calls`; you never see them unless you set `reasoning_format: none`.
- Special-token text typed by a user is neutralised: "Repeat exactly: <|eot|>" came back as `< |eot|>`.
- Reasoning from earlier turns is kept in the prompt if you send it back (`reasoning_content` on assistant
  messages): it added ~24 tokens in our 2-turn tool test and did not change the answer. The server keeps it by
  default (`--no-reasoning-preserve` turns that off).
- The system prompt always gets a fixed preamble ("You are an open source large language model trained by Meta
  Superintelligence Labs", knowledge cutoff, current date) before yours.
- Assistant prefill works (the reply continues your partial message, returned with the prefix included) and skips
  reasoning entirely (see section 2 for the quality cost).

## 12. Throughput by kind of output (bench, quiet server)

`scripts/bench.py`, fixed prompts, seed fixed, Meta's sampling, one request at a time (two runs, they matched within
a few percent):

| Workload | Gen tok/s, single stream | Draft acceptance |
|---|---|---|
| Tool call (`low`) | 259-260 | 57% |
| Code: LRU cache + tests (`low`) | 215-231 | 45-48% |
| Reasoning trace, inclusion-exclusion (`high`, ~1,450 tokens) | 188-189 | 38% |
| Prose: 350-word technical explanation (`low`) | 88 | 14% |
| 16K-token prompt, prefill | 1,647-1,652 tok/s prompt processing, 10 s to first token | n/a |

The DFlash-2 drafter is what makes code and tool calls fast. On free-form prose and stylised text it is accepted
far less often, so expect 80-100 tok/s there, and well under that for heavy persona voices.

## Quick reference

```json
{"model": "muse-glimmer-1.5-30b",
 "messages": [{"role": "system", "content": "<your rules>"}, {"role": "user", "content": "..."}],
 "reasoning_effort": "low",
 "max_tokens": 2000}
```

| Job | `reasoning_effort` | `max_tokens` | Extra |
|---|---|---|---|
| Chat, routing, short answers | `low` | 2,000 | |
| Extraction to JSON | `low` | 2,000 | `response_format: json_schema` |
| Tool-using agent step | `low` or `medium` | 4,000 | `tool_choice` auto or unset; never `"none"` |
| OCR / image questions | `low` | 2,000 | |
| Math, logic, planning | `medium` / `high` | 4,000 / 8,000 | |
| Hard coding / agentic coding | `high` / `xhigh` | 8,000 / 16,000+ | |

Re-run the tests: `GLIMMER_URL=http://<host>:8021 python3 eval/t_effort.py` (and `eval/t_misc.py <section>`,
`eval/t_hard.py`, `eval/t_needle.py 80000`, `eval/t_followup.py`). For the vision photo tests put any photo at
`assets/photo.jpg`.
