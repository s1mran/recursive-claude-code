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

### Head to head: recursive compression vs. no compression

Both agents are the same program with one flag flipped — same loop, tools, model,
prompts and step budget — so the only variable is how large content reaches the
root agent.

**Config:** `claude-opus-5`, effort high/low, **1 run per task**.

| Task | Agent | Pass | Steps | LLM calls | **Tokens** | Time |
|---|---|---|---:|---:|---:|---:|
| 01 reverse string *(from scratch)* | rlm | 6/6 | 3 | 3 | 5,933 | 14.5s |
| 01 reverse string | baseline | 6/6 | 3 | 3 | 5,911 | 13.8s |
| 02 flask login *(2.3k file)* | rlm | 11/11 | 4 | 4 | 11,830 | 21.4s |
| 02 flask login | baseline | 11/11 | 4 | 4 | 11,754 | 20.3s |
| **03 large context** *(83k file)* | **rlm** | 13/13 | 6 | **12** | **74,230** | **96.2s** |
| **03 large context** | **baseline** | 13/13 | 5 | **5** | **155,482** | **28.6s** |

Three findings, in order of how much they surprised me:

**1. On small inputs the RLM does literally nothing.** Tasks 01 and 02 are
identical to within 0.4% on every column. Both files sit under the 4,000-char
inline threshold, so no sub-agent is ever spawned. Any "RLM vs baseline" claim
that averages over tasks like these is averaging in two ties.

**2. On the large file it halved token usage — and tripled latency.** 74,230 vs
155,482 tokens, for 96s vs 29s. The baseline's 155k across only 5 calls is ~31k
per call: it re-sends the entire 83k-char file on *every* subsequent turn, and
that accumulation is exactly what compression avoids. The RLM pays for it in
sequential sub-agent calls.

**3. Accuracy was identical.** 13/13 both ways. The compression neither helped
nor hurt correctness here — it only moved cost between two budgets.

So neither "won". The RLM buys tokens with latency at roughly 2:3, and whether
that trade is worth taking depends entirely on which one you are short of.

> **This is one run per task.** It is an anecdote, not a benchmark result. The
> harness prints `TIE` for gaps under 15% precisely because numbers at this
> sample size are noise. The 2x token gap on task 03 is larger than that, but a
> single sample cannot tell you whether it is stable. Treat the direction as
> real and the magnitude as provisional.
>
> Raw data: [`results/runs-opus5-eager-vs-off.csv`](results/runs-opus5-eager-vs-off.csv)

### Latency: sub-agent calls now run concurrently

The 96s above had a simple cause — sections of a split file were compressed one
after another. They are independent by construction (no sub-agent reads another's
output), so sequencing them bought nothing but wall-clock.

They now run in parallel, capped by `MAX_PARALLEL_SECTIONS` (4) and a process-wide
`MAX_CONCURRENT_LLM_CALLS` (8) so recursive fan-out cannot trigger a rate limit.
Measured on a stubbed harness with a 3s-per-call delay:

| | Compression phase | Output |
|---|---:|---|
| sequential | 12.0s | 218 chars |
| parallel x4 | **3.0s** | 218 chars (identical) |

Same call count, same tokens, same bytes back — only the waiting changed. Merge
order is preserved so `L42-L58` references still read top-to-bottom, and a test
asserts both that and determinism across repeated concurrent runs.

**The end-to-end effect on the 96s figure has not been re-measured** — that needs
a live run.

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
