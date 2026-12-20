# Prefix caching for multi-agent workloads

*POC 01 of the Distributed AI Systems Lab.*

## Summary

**What this is.** A measured study of automatic prefix caching in a local vLLM server
when two agents take turns over one growing conversation. It answers one question: how
much prefill work and time to first token (TTFT) does reusing an identical token prefix
save, and what decides whether the reuse happens?

**Findings** (one Mac, one small model, one request at a time; full tables below):

- Reuse cut TTFT by 85 to 95%: for a shared prefix of 512 to 2,048 tokens it fell from
  229 to 997 ms (cold) to 34 to 53 ms (warm).
- **Where the shared text sits decides the reuse.** With the shared guide first, a second
  agent reused 1,024 of its tokens (53 ms); with each agent's own role text first it
  reused 0 (448 ms).
- **Where a change lands decides what survives.** Changing one token near the start left
  16 reusable tokens, in the middle 512, near the end 992.
- **Capacity decides how long it lasts.** A 512 MiB cache evicts an idle prefix in
  least-recently-used order; a prefix requested between other requests stayed cached.
- **Reuse is not always output-neutral.** 70 of 200 cache-hit requests gave different
  greedy text from the uncached run (details below).

**Build it yourself.** What the setup uses, so you can reproduce it on any engine that
reports cached tokens:

1. **Engine.** vLLM 0.35.0 with vLLM-Metal 0.35.0 (MLX 0.32.5) on Apple Silicon. It
   runs Qwen3-0.6B-4bit for experiments A to F and Qwen3-1.7B-4bit for the demo. The
   server runs on loopback with `--max-model-len 4096`, `--kv-cache-memory-bytes
   536870912` (512 MiB) and `--enable-prompt-tokens-details`, with
   `VLLM_SERVER_DEV_MODE=1` so `POST /reset_prefix_cache` exists
   (`scripts/serve_vllm.sh`).
2. **Request.** Raw `POST /v1/completions` with streaming and no chat template. TTFT is
   the time from submission to the first non-empty streamed token. Cached tokens come
   from `usage.prompt_tokens_details.cached_tokens`. A cold run is a cache reset
   before the request.
3. **What can be reused.** The cache stores 16-token blocks. A block's identity is a hash
   of its tokens plus the previous block's identity, and only full blocks are reused,
   so cached counts come in multiples of 16 (528, 1,040, 1,024). One changed token
   invalidates its block and every block after it.
4. **Prompt layout rule.** Put everything the agents share (instructions, reference
   text) first and identical, then the growing conversation, and put anything specific to
   one agent last. This is the whole difference between experiment D's two rows.
5. **Orchestration.** A plain Python loop (standard library only) picks whose turn it is,
   builds the prompt, calls the server, appends the reply and runs any tools. Sam and
   Priya are one model called twice with different prompts, not two models.
6. **Measure.** Per request: prompt tokens, cached tokens, TTFT, end-to-end time. Compare
   a cache-off baseline with the same prompts; always check outputs as well as speed.

**Limits.** One machine, one 4-bit model, concurrency 1, 10 repeats. No tail latency,
no concurrent load, no GPU. Absolute times will differ on your hardware; the ordering
(shared first beats role first; later changes keep more) is what to expect to hold.

**Run it.** [Top-level README](../../README.md#run-the-prefix-caching-demo-yourself): clone, install,
`sh scripts/webdemo.sh`.

## The story: planning a trip to Japan

Two helpers are planning a trip to Japan. The **itinerary helper** plans what to do,
and the **budget helper** works out what it costs. Both need to read the same Japan
travel guide.

1. The itinerary helper asks first. The computer reads the whole guide. **Slow.**
2. The budget helper asks next. The computer still remembers the guide. **Fast!**
3. Lots of people ask about other trips. The computer's memory fills up, and it
   forgets Japan. **Slow again.**
4. The budget helper asks right after. Now it remembers again. **Fast!**
5. Even more people ask about other trips, but Japan planners keep asking too. This
   time it doesn't forget. **Fast!**

**The lesson:** the computer has limited memory, so it keeps what people keep asking
about.

![Five bars showing the wait before the assistant answers. Reading the whole guide
takes 0.45 seconds; remembering it takes 0.03 to 0.04 seconds.](images/story.png)

### Notes for writing about it

- In this five-step story the two "helpers" are two prompts sent one after the other
  by a script. They do not read each other's answers. The next section is the version
  where two agents really take turns.
- "Remembers" means the computer kept the work it did while reading the guide. The
  model did not learn anything, and each request still sends the whole guide.
- Every wait is the time until the answer starts, not until it finishes.
- In moment 5, someone asked about Japan between every two other requests. A guide
  that is asked about less often can still be forgotten.
- The memory was capped at 512 MiB, about 4,700 tokens, on one Mac with a small model
  and one request at a time. The exact seconds will differ elsewhere.
- Do not claim that caching never changes the answer. It did on some cache hits (see
  "Outputs differ" below).

## Two agents taking turns (experiment F)

A small program runs two agents, the **itinerary agent** and the **budget agent**, for
three rounds. Each turn, the program builds the agent's prompt, calls the local model,
keeps the first line of the reply and passes it on, so each agent reads what the other
said. After every itinerary reply the program also runs two small tools (opening hours
and a cost estimate, both over made-up data) and adds their results to the
conversation. The conversation grows the way a real agent's context does.

What is and is not an agent here: the agents take turns, never at the same moment.
The program, not the model, decides when a tool runs, because Qwen3-0.6B is too small
to call tools reliably. The number of rounds is fixed. No sandbox is used: the tools
are plain functions over synthetic data and touch no files or network.

![Six turns for two agents under two prompt layouts. When each agent starts with its
own instructions, its first turn waits about half a second. When both read one shared
conversation, only the very first turn does.](images/agents.png)

Run `20261219T191057Z-agents-b1c408`: 72 turns, no errors, median of 5 conversations
per layout, each starting from an empty cache.

| Layout | Total wait over 6 turns | Prompt tokens remembered |
|---|---|---|
| Each agent starts with its own instructions | 1.38 s | 4,992 of 7,744 (64%) |
| Both agents read one shared conversation | 0.79 s | 6,496 of 7,823 (83%) |

- **The first turn is slow either way** (about 0.46 to 0.48 s): the guide has never
  been seen.
- **The second agent shows the difference.** With its own instructions first, the budget
  agent's first turn re-reads the whole guide (0.52 s, 0% remembered). With the shared
  layout it starts from what the itinerary agent already read (0.08 s, 94% remembered).
- **Later turns are fast in both layouts** (0.04 to 0.11 s), because each agent's
  prompt starts with its own earlier prompt. The shared layout is faster still.
- This is experiment D again, in a loop: what goes first in the prompt decides what
  the next agent can reuse.

**Do not judge the agents by what they said.** Qwen3-0.6B, used as a raw completion
without a chat template, mostly repeated or restated its instructions, and rounds 2
and 3 repeated round 1. The tools' results were added to the prompt but the model did
not meaningfully use them. Only the timings and cache counts are measured here. See
`conversation.md` in the run folder.

Command: `cd python && python3 -m lab.agents --config ../configs/local/poc01_agents.json`

(The web demo below calls these two agents Sam and Priya. The wording here is the one the
measured runs used.)

**Try it yourself (web page).** `sh scripts/webdemo.sh` starts the local model (Qwen3-1.7B) and a page on
this machine only (`http://127.0.0.1:8800`) and opens your browser. You write the trip
request, can edit the shared guide, and choose rounds and layout. The two agents are
**Sam** and **Priya**, friends planning a trip: Sam picks the places, Priya watches the
budget, and they text each other in turns. Each message
appears with the wait before it started, a strip of squares (one
per 16 tokens) showing how much of the prompt was remembered, and the tool results.
"Compare both" runs the private and shared layouts side by side.

![The demo page after a two-round run: the shared layout waited 2.13 s in total against
3.39 s, and the strips show most of each later prompt remembered.](images/web-demo.png)

*The screenshot replays a recorded run through the page.*

"Pace" (default: Slow, 3 seconds between turns; Very slow is 6) pauses between turns and
types each message out letter by letter, so a recording is easy to follow. The pauses
sit outside the timed requests, so the waits shown are still the real ones (a two-round
comparison takes about 3 seconds at Normal and about 30 at Slow).

For screen recordings the page does not scroll by itself. "Compact view" (on by default)
shortens each reply to four lines (click one to read it all) so a two-round run fits on
one screen; tick "Follow along" if you want the page to scroll down as turns arrive.
Browser zoom (Cmd and minus) shrinks it further.

Two things to try: edit one word near the top of the guide and run again (the strips go
blue, because everything after the change is read again), and untick "Start with an
empty memory" and run twice (the second run remembers from its first turn).

**The model.** The web demo uses Qwen3-1.7B (4-bit, about 1 GB; the first start downloads it).
Experiments A to F and the terminal demo stay on Qwen3-0.6B, which is what their numbers
were measured on. The prompt below needs the larger model: the 0.6B one copied the sample
chat instead of following it.

**How the replies are made.** The prompt reads like a script:
- a short description of the two friends (in the private layout, written to the speaker:
  "You are Sam, texting your friend Priya...");
- two short sample chats about other trips, so the model sees the style (one example alone was
  copied word for word);
- the travel notes and the trip request;
- the chat so far, where each message sits under a stage direction in brackets, for example
  `[Priya asks about the cost or the time]`, and the prompt ends with the next speaker's name.

The directions give the chat its arc (Sam suggests a place, Priya asks how much the tickets
cost, Sam answers with the ticket price, Priya says whether it fits the budget, then Sam
suggests another place and Priya asks how to get there or when it opens). After each of Sam's
messages the program runs three small made-up tools and adds their results to the chat:
opening hours, a ticket check (price each and the total for two, computed in code) and a
cost check for the whole trip. Sam is told to answer with the ticket check's price. The model only writes the
message, so it never has to say the direction, which an earlier version with plain
instructions did. Each message is cut to at most two whole sentences, and a reply with no
real words is asked for again (the retry stays inside the wait shown).

Qwen3-1.7B is still small, so the conversation is plausible, not reliable. Across eight
two-round runs (16 conversations, all without errors or retries), Sam's answer to the price
question matched the ticket check in 12, was wrong in 1 ("$32, so $64") and gave no price in 3.
Priya said the plan was over budget in 3 of 16 when the cost check said it was within it, and
one message copied a sample chat. An earlier version, where Sam had no ticket check to read,
made up prices and totals (one run had "$10 a ticket, $100 for us"). So treat any number the
friends say as made up unless it also appears in a tool line. Two three-round runs with an
earlier prompt held together, but that is too few to promise; the default is two rounds.

The screenshot is the first of the eight runs in which both ticket prices matched, Priya did
not wrongly say over budget and nothing was copied: I picked it for readability, so it is a
good run, not an average one. Wording differs every run, but the waiting did not: the shared
layout waited 1.9 to 2.2 s in total against 3.4 to 3.8 s for private instructions, 37% to 46%
less in every run. The demo is about the waiting and the memory, not the quality of the plan.

How to read the strips: orange is prompt text the server had already processed and did not
read again. Each friend also reuses their own earlier prompt, which is why the private
column shows plenty of orange in rounds 2 and later. What the private layout loses is the
big start: the second friend (Priya, turn 2) re-reads the whole guide (0% remembered),
while in the shared layout Priya remembers about 95% of her prompt.

The agents still take turns, the program picks the tools, and nothing is sandboxed.

**Live demo (terminal).** `sh scripts/demo.sh` starts the local model, runs one conversation in each
layout turn by turn (each agent's wait as a bar, how much was remembered, what it said,
which tool ran) and stops the model. An optional number sets the pause after each turn,
for example `sh scripts/demo.sh 2` is easier to screen-record. It needs the model
downloaded once, as for every other run, and about 25 seconds to start.

## The experiment

Which tools did what, every run, and what was monitored: [`how-it-runs.md`](how-it-runs.md).

**Research question.** How much prefill work and TTFT does reusing an exact prefix
save, and how does that depend on prefix length, reuse frequency and capacity?

**Analogy and its limit.** Like Spark `persist`: keep an intermediate instead of
recomputing it. But what is kept is attention keys and values, not a result, and it
is reusable only for an identical token prefix at the same position.

**Architecture.** workload generator → backend (mock or vLLM-Metal) → raw events → CSV.
`lab/block_identity.py` is the base for POC 03.

**Baseline.** Cross-request prefix cache off. Decode KV caching stays on.

**Commands.** See the [top-level README](../../README.md#run-the-prefix-caching-demo-yourself).

## Experiments

| ID | Comparison | Scaffolded |
|---|---|---|
| A | Cache off vs on, cold and warm | yes (mock) |
| B | Shared prefix 512 / 1024 / 2048 | yes |
| C | One token changed near beginning, middle, end | yes |
| D | Guide before vs after role instructions | yes |
| E | Reuse ratio 0–100% | yes; capacity pressure in `lab.eviction` |
| F | Two agents taking turns, with tool results | yes (`lab.agents`) |

Lengths are exact in the running backend's tokens.

## Metrics

- `ttft_ms`: submission to first non-empty token (monotonic clock)
- `end_to_end_ms`: submission to terminal completion
- `reusable_prefix_tokens`: longest common prefix with an earlier request in the case
- `predicted_cached_tokens`: our block-aligned estimate
- `observed_cached_tokens`: engine counter; empty until an engine reports it

## Expected artifacts

| Artifact | State |
|---|---|
| `prefix_cases.jsonl`, `events.jsonl`, `manifest.json`, `cache_results.csv`, `capabilities.json` | written by each mock run |
| `kv_memory_estimate.json` | calculator exists (`lab.kv_memory`); needs a chosen model |
| `ttft_vs_prefix.png` | `python3 -m lab.plot <run dir>` |
| [`source-study.md`](source-study.md) | first pass done; open questions need a running engine |

**Observations.** Run `20261213T090106Z-992af2` (2026-12-13): vLLM-Metal 0.35.0,
`Qwen3-0.6B-4bit`, M2 Pro, one request at a time, 10 repeats (80 requests per
condition in E), no errors. TTFT in ms; median except E, which is the mean.

| Case | Cold | Cache on | Cached tokens per request |
|---|---|---|---|
| Shared prefix 512 | 229 | 34 | 528 |
| Shared prefix 1,024 | 446 | 41 | 1,040 |
| Shared prefix 2,048 | 997 | 53 | 2,064 |
| One token changed near the beginning | 447 | 436 | 16 |
| ... in the middle | 446 | 273 | 512 |
| ... near the end | 446 | 73 | 992 |
| Second role, guide first | 446 | 53 | 1,024 |
| Second role, role first | 448 | 448 | 0 |
| Reuse 0 / 25 / 50 / 75 / 100% | about 449 | 449 / 347 / 245 / 143 / 41 | |

**Outputs differ on some cache hits.** 70 of 200 cache-hit requests in E produced
different greedy text from the cold run; 0 of 200 misses did, and A-D matched. The
200 hits come from 20 prompt slots (a prompt position within one reuse case, 10
repeats each). 7 of the 20 differed, and each of those 7 differed on all 10 repeats;
the other 13 matched on all 10. Whether those 7 slots are 7 different prompt texts
was not checked. Each condition was self-consistent across repeats. In the two prompts
where the difference was reproduced with log-probabilities, the cold run had an
exact tie for the top token and the cached run broke it differently (values within
about 0.1). This points to small numeric differences between cached and fresh
prefill. That cause is an inference; the other prompts were not examined.

**Capacity pressure.** Run `20261213T220925Z-eviction-89e42b`: same model, 512 MiB
cache (292 blocks of 16 tokens, about 4,670 tokens), 5 repeats, no errors. A
1,024-token prefix is cached, then unrelated prompts of about 560 tokens are sent.

| Unrelated tokens sent | Left idle: cached / TTFT ms | Kept in use: cached / TTFT ms |
|---|---|---|
| 0 to 3,354 | 1,040 / 33 to 34 | 1,040 / 33 to 34 |
| 3,913 | 816 / 138 | 1,040 / 33 |
| 4,473 | 272 / 352 | 1,040 / 33 |
| 5,032 to 8,947 | 0 / 447 | 1,040 / 33 |

"Kept in use" requests the prefix again before every unrelated prompt, so at most
about 560 unrelated tokens arrive between two uses. All 320 such reuses hit 1,040
tokens. An idle prefix loses its end first and keeps a shorter usable beginning.
This fits least-recently-used eviction. It does not show behavior under concurrent
requests, where running requests also occupy blocks.

```bash
sh scripts/serve_vllm.sh   # in another terminal
cd python && python3 -m lab.eviction --config ../configs/local/poc01_eviction.json
python3 -m lab.plot ../results/<run_id>
```

**The travel story.** Run `20261213T223523Z-story-4eb803`, same setup, 5 repeats,
for readers new to caching (`python3 -m lab.story --config
../configs/local/poc01_eviction.json`, chart `story.png`).

| Moment | TTFT ms | Cached tokens |
|---|---|---|
| Itinerary agent asks first | 447 | 0 |
| Budget agent asks right after | 45 | 1,024 |
| After 10 other trips, Japan not asked for | 447 | 0 |
| Budget agent asks right after | 45 | 1,024 |
| After 10 more, Japan asked for in between | 34 | 1,040 |

The fourth row shows that a dropped guide is reused again once one request has
recomputed it.

**Limitations.** One machine, one small 4-bit model, concurrency 1. "Cold" resets
the cache before each request; caching stays configured. Prompts are raw
completions without a chat template.
Too few samples for tail latency. The run used uncommitted code.

**Acceptance.** Real streaming inference and experiments A-E run, with raw data and
chart. Capacity pressure is tested below. Still open: the output differences above, and
review.
