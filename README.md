# Recursive Claude Code

A small but working agentic coding assistant. Give it a project folder and a task in
plain English; it reads, searches, writes, and edits files and runs commands in a loop
until the task is done, printing a trace as it goes.

It handles large context with a **Recursive Language Model**: when a tool produces a lot
of output, a separate sub-agent reads it — knowing the main agent's current goal — and
returns only the relevant extract. Content too large for one sub-agent is split into
sections and the process recurses, then the results are merged. Only the extract enters
the main agent's context, so it can work on big projects without context rot.

## Install

Python 3.10+. Installs an `rlm` command you can run from any project.

```bash
pipx install --editable .
```

Then put your key in `~/.zshrc` (or `~/.bashrc`) so it's there in every shell:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Run

`cd` into any project and say what you want. The current directory is both the
working folder and the sandbox boundary — the agent cannot touch anything outside it.

```bash
cd ~/some/project
rlm "add a /login route and a test for it"
rlm "explain how auth works here" -C ../other-project
```

Two checks that need no API key and cost nothing:

```bash
python selftest.py      # sandbox, tools, recursion — against a stubbed model
python demo_offline.py  # the full loop, building and testing a real Flask app
```

## Flags

| Flag | Default | |
|---|---|---|
| `--max-steps` | `30` | Cap on plan-act-observe turns |
| `--model` | `claude-opus-5` | Main agent model |
| `--sub-model` | `claude-opus-5` | Sub-agent model |
| `--effort` / `--sub-effort` | `high` / `low` | Reasoning depth |
| `--direct-limit` | `4000` | Output ≤ this many chars passes through untouched |
| `--leaf-limit` | `24000` | Max chars per sub-agent before splitting |
| `--max-depth` | `2` | Max recursion depth |
| `--no-commands` | off | Disable `run_command` |

Lower `--direct-limit` and `--leaf-limit` to trigger the recursion on small projects.

## Layout

```
rlm_agent/
  agent.py    the plan-act-observe loop
  rlm.py      the recursive delegation
  tools.py    the sandbox and the six tools
  llm.py      the only module that calls the Anthropic API
  trace.py    the trace output
  config.py   tunable constants
  cli.py      argument parsing
```

Tools: `list_dir`, `read_file`, `search_code`, `write_file`, `edit_file`, `run_command`,
`done`. The first two — plus `run_command` — route their output through the recursive
summariser. The main agent picks one tool per turn as a JSON object; this program
executes it.

## Safety

- Paths are resolved and rejected if they land outside the project directory.
- `--max-steps` bounds the loop, `--max-depth` bounds the recursion.
- `run_command` runs with your permissions — use `--no-commands` for untrusted projects.

Runs cost real money, and recursion multiplies calls: a four-section file costs five
sub-agent calls.

## Benchmarking

`python -m bench` compares this agent against a matched no-RLM baseline on speed,
accuracy and cost over a folder of tasks. Full guide: [BENCHMARK.md](BENCHMARK.md).

```bash
python bench_selftest.py                                    # verify, no API key
python -m bench --agents agent_oracle agent_noop -n 1       # verify, no API key
python mechanism_report.py                                  # measure, no API key
python -m bench                                             # the real comparison
```

The two agents under test are the same program with one flag flipped:

| Agent | Large tool output | Sub-agent calls |
|---|---|---|
| `agent_rlm` | compressed by recursive sub-agents | many |
| `agent_baseline` | pasted into the context raw | **zero** |

Everything else — loop, tools, model, prompts, step budget — is shared code, so
the only variable is how large content reaches the root agent. You can see the
same contrast by hand with `rlm "task"` vs `rlm --no-rlm "task"`.

## Results

### Three delegation policies, one variable

All three arms are the same program with one setting changed — same loop, tools,
model, prompts and step budget.

**Config:** `claude-sonnet-5`, effort medium/medium, task 03 (83k-char file),
**3 runs per arm**. Medians.

| Arm | Delegation | Pass | Steps | LLM calls | *of which sub* | **Tokens** | Time |
|---|---|---|---:|---:|---:|---:|---:|
| `agent_rlm` | eager | 3/3 | 7 | 12 | **5** | **90,979** | 57.0s |
| `agent_rlm_ondemand` | on demand | 3/3 | 5 | 5 | **0** | 157,424 | 24.4s |
| `agent_baseline` | off | 3/3 | 5 | 5 | 0 | 156,157 | 27.3s |

Raw data: [`results/runs-20260822-173717.csv`](results/runs-20260822-173717.csv)

**The on-demand agent never delegated once — now across two independent runs.**
It has the `delegate` tool and a prompt explaining when to use it, and in six runs
spanning two sessions it has never called it. Not reluctantly. Never. It reads the
file, searches it, pulls exact line ranges, and edits. On this task it is
indistinguishable from the baseline: same steps, same calls, same tokens, same
result — and the 2.9s between them is smaller than the noise (see below).

That replication is what makes it the most useful thing here. Coding work is
dominated by *retrieval* — find the exact text, change it — and retrieval is
precisely what a lossy summary is bad at. The paper's policy is sound; it simply
has little to do on a task like this. Recursive summarisation earns its keep when
you need to *comprehend* more than fits, not when you need to locate and edit.

**Eager compression trades tokens for latency, and the trade got cheaper.**
90,979 vs 156,157 tokens is a 1.7x reduction, now costing 2.1x the wall clock
instead of 3.9x — see the latency section below. It still takes 2 more steps than
the other arms (7 vs 5), which is the summary-then-re-read tax showing up in the
data.

**Accuracy was never the differentiator.** All nine runs scored 13/13, as did all
nine in the previous session. Nothing here is a correctness argument; it is
entirely a cost argument, and which cost you care about decides the answer.

> **N=3 on one task**, and the environment is noisier than that sample can
> absorb. One `agent_baseline` run took **120.1s** against 27.3s and 25.2s for its
> siblings — with normal token and step counts, so it was not doing more work.
> That single run drags the arm's *mean* to 57.5s while its median stays 27.3s,
> which is why every figure in this table is a median.
>
> Tasks 01 and 02 are omitted because both files sit under the 4,000-char inline
> threshold, where all three arms are byte-identical by construction.

<details>
<summary>Previous runs</summary>

**2026-08-09** — same config, before the parallelism work:
[`results/runs-20260809-163427.csv`](results/runs-20260809-163427.csv). Eager
87,898 tokens / 102.7s, on-demand 157,320 / 35.0s, baseline 156,263 / 26.3s. All
13/13.

**2026-08-08** — `claude-opus-5`, effort high/low, 2 arms, 1 run per task:
[`results/runs-opus5-eager-vs-off.csv`](results/runs-opus5-eager-vs-off.csv).
Eager 74,230 tokens vs baseline 155,482 on task 03, at 96.2s vs 28.6s, both 13/13.
Tasks 01 and 02 came out identical to within 0.4%, which is what prompted dropping
them from later runs.

</details>

### Latency: everything that can run in parallel now does

The 102.7s above was mostly waiting. Three changes, none of which alter what the
agent sees:

**1. Sections compress concurrently.** They are independent by construction — no
sub-agent reads another's output — so sequencing them bought nothing but wall
clock.

**2. Sections are split evenly.** Greedy packing produced `24k, 24k, 24k, 11k`.
Because sections run in parallel, the *slowest* one is the critical path, so a
tiny remainder section idles while a full-size one grinds. Dividing the same text
across the same number of sections cuts the critical path 5–31% depending on
input size, with byte-identical content and no extra call.

**3. The merge itself parallelises.** With many sections the concatenated
extracts can exceed what one sub-agent should be handed. That merge now splits
into groups processed concurrently, then a final fuse — instead of one slow call
over everything.

Measured on a stubbed harness with latency proportional to input size
(1.5s + 1s per 5k chars), on the real 83k-char file:

| Path | Sequential | Parallel | Calls | Output |
|---|---:|---:|---:|---|
| sections only (merge skipped) | 22.7s | **6.1s** | 4 → 4 | identical |
| sections + merge | 26.7s | **10.1s** | 5 → 5 | identical |
| 249k input, 18 calls, merge splits | 27.5s | **7.7s** | 18 → 18 | identical |

**Same call count, same tokens, same bytes back — only the waiting changed.** Two
tests pin that: one asserts the parallel and sequential paths produce identical
output *and* identical call counts, the other that balanced splitting is lossless
and never adds a section (an extra section would be an extra API call, which
would make this a trade rather than a free win). Merge order is preserved so
`L42-L58` references still read top-to-bottom.

Bounded by `MAX_PARALLEL_SECTIONS` (8) and a process-wide
`MAX_CONCURRENT_LLM_CALLS` (8), so recursive fan-out queues rather than earning a
rate limit.

**Measured end to end:** the eager arm went from **102.7s to 57.0s (-44%)** on
the real benchmark, at unchanged token cost (87,898 → 90,979, within run-to-run
spread). The gap to the baseline narrowed from 3.9x to 2.1x.

How much of that -44% is attributable is worth stating carefully. `agent_rlm` is
the only arm that makes sub-agent calls, so it is the only one the change *can*
affect — yet `agent_rlm_ondemand`, which makes **zero** sub-calls, also came in
30% faster in the same session. That movement has to be environmental. So the
parallelism plainly helped, and the honest estimate of its size is "most of the
44%, not all of it". The remaining 7 root steps are inherently sequential — each
prompt contains the previous observation — so ~57s is close to the floor for this
task without changing the agent loop itself.

### Where this diverges from the RLM paper

Comparing the implementation against the reference notebook surfaced two design
choices that a coding agent is unusually sensitive to:

- **Delegation is eager, not on demand.** The paper's agent calls `llm_query()`
  when *it* decides comprehension is needed, after exploring with free code.
  Compressing every large read automatically spends sub-agent calls on questions
  a `grep` would have answered exactly, for nothing.
- **Summaries are lossy; `edit_file` is not.** A condensed extract saying
  "L42-L58 defines the handler" cannot be pasted into an edit that matches
  `old_text` character-for-character. The agent has to read again anyway.

Both are now addressed. `read_lines(path, start, end)` returns exact text for
zero LLM calls, and a third arm — `agent_rlm_ondemand` — makes delegation an
explicit tool the agent chooses, following the paper. **That three-way comparison
has not been run yet.**

### The mechanism, measured without an API key

The context/call trade-off is decided by code, so it can be measured exactly and
for free (`python mechanism_report.py`):

| Task | Largest file | File | RLM ctx | Baseline ctx | Smaller | RLM sub-calls |
|---|---|---:|---:|---:|---:|---:|
| `01_reverse_string` | *(empty start/)* | – | – | – | – | – |
| `02_flask_login` | `app.py` | 2,306 | 2,306 | 2,306 | – | 0 |
| `03_large_context` | `pricing.py` | 83,097 | **346** | 83,097 | **240x** | **4** |

No file is truncated for the baseline: the raw ceiling is derived from the
model's real 1M-token window, so the control group sees every byte. Its only
handicap is context *volume*, which is the variable under test.

The harness is calibrated at both ends — `agent_oracle` (writes the known answer)
scores 100%, `agent_noop` (does nothing) scores 0% — proving the tasks are
solvable and that none pass for free. Both run without an API key, as does
`RLM_FAKE_LLM=1 python -m bench`, which exercises the entire pipeline offline.
