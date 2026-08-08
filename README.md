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

### What is measured

The context/call trade-off is fully determined by the code, so it can be measured
exactly and without an API key (`python mechanism_report.py`). One `read_file` of
each task's largest file:

| Task | Largest file | File | RLM ctx | Baseline ctx | Smaller | RLM sub-calls | Baseline sub-calls |
|---|---|---:|---:|---:|---:|---:|---:|
| `01_reverse_string` | *(empty start/)* | – | – | – | – | – | – |
| `02_flask_login` | `app.py` | 2,306 | 2,306 | 2,306 | – | 0 | 0 |
| `03_large_context` | `pricing.py` | 83,097 | **346** | 83,097 | **240x** | **4** | 0 |

Thresholds: inline ≤ 4,000 chars · one sub-agent ≤ 24,000 · raw ceiling 600,000.

Three things this table says plainly:

- **On small files the RLM does nothing.** Below the 4,000-char inline threshold
  both agents are byte-identical at identical cost. The mechanism only engages
  when there is something to engage on.
- **On the large file it is a real trade, not a free win.** 240x less context is
  bought with 4 extra API calls. Whether that exchange rate is worth it is an
  empirical question, not something the architecture settles.
- **The baseline is not blindfolded.** No file was truncated: the raw ceiling is
  derived from the model's real 1M-token window, so the control group sees every
  byte. Its only handicap is context *volume*, which is the variable under test.

The harness itself is validated the same way, with a cheating agent and a
do-nothing agent bracketing the range (`results/validation.txt`):

| Agent | Pass rate | Purpose |
|---|---:|---|
| `agent_oracle` | 100% | Ceiling. Proves every task is actually solvable. |
| `agent_noop` | 0% | Floor. Proves no task passes without the work being done. |

### What is not measured yet

**Accuracy, wall-clock time and token cost for `agent_rlm` vs `agent_baseline`
have not been run.** Those require a real model and real spend, and no numbers
for them appear anywhere in this repo. To produce them:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python -m bench                      # 3 tasks x 2 agents x 5 runs
```

That writes `results/runs.csv` and prints per-task, overall and head-to-head
tables. When reading them, `total_llm_calls` and `total_tokens` must be read
together — the RLM is *expected* to lose on call count and should win on context
size; the open question is accuracy. With 3 tasks at N=5 the result will be
directional only, and the harness deliberately prints `TIE` for gaps under 15%.
