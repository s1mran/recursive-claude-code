# Benchmarking harness

Compares two agentic coding agents on **speed**, **accuracy**, and **cost** over a
folder of tasks. Built for `agent_rlm` vs `agent_baseline`, but any agent that
exposes one function can be dropped in.

```bash
# 1. Validate the setup without spending anything
python -m bench --dry-run

# 2. Prove the harness and tasks are sound (no API key needed, ~2 seconds)
python bench_selftest.py
python -m bench --agents agent_oracle agent_noop --repeats 1

# 3. The real thing
export ANTHROPIC_API_KEY="sk-ant-..."
python -m bench                      # 3 tasks x 2 agents x 5 runs = 30 runs
```

Results land in `results/runs.csv`, followed by three printed tables.

> **Run step 2 before step 3, every time you add a task.** It costs nothing and
> catches the failure that silently invalidates everything: a task whose tests
> cannot pass, or one whose tests pass without the work being done.

---

## What one run does

For every `(task, agent, run_number)` triple:

1. **Fresh workspace.** `tasks/<task>/start/` is copied into a new temp directory.
   Every run gets its own; nothing carries over.
2. **Run the agent** in its own subprocess, with a wall-clock timeout and a
   `MAX_STEPS` cap. A crash or a timeout is recorded as a failed run, not an
   exception that stops the benchmark.
3. **Measure** wall-clock time, root-agent steps, total LLM calls (sub-calls
   included), and total tokens.
4. **Score.** `tasks/<task>/tests/` is copied in *after* the agent stops, then
   pytest runs. The harness records how many tests passed and whether all did.

Two design points worth knowing, because they affect how you read the numbers:

- **The tests arrive late, on purpose.** They are not in the working directory
  while the agent runs, so it cannot read them, shape code to the assertions, or
  edit them. Every agent is judged on `instruction.txt` alone.
- **`task_success` comes from pytest, never from the agent.** An agent that
  reports `done` on broken code is scored as a failure. The `agent_status` column
  preserves the claim so you can measure that gap — it is one of the more
  interesting things in the CSV.

---

## Adding a task

Create a folder under `tasks/`. Three things are required:

```
tasks/04_my_task/
  start/             the starting codebase (may be empty, but must exist)
  instruction.txt    the plain-English task, exactly as the agent sees it
  tests/             a pytest suite that decides whether it was done right
```

Then:

```bash
python -m bench --dry-run                       # validates structure
python -m bench --tasks 04_my_task --agents agent_oracle --repeats 1
```

Task folders are run in sorted order, which is why the examples are numbered —
it keeps the CSV stable so two result files can be diffed.

### Rules that make a task useful

**Write tests that import inside each test function, not at module level.**

```python
import importlib

def load():
    return importlib.import_module("mymodule")   # working dir is on PYTHONPATH

def test_something():
    assert load().thing() == 42
```

A module-level `import mymodule` of a file the agent never created is a
*collection error*, and a collection error reports **zero tests** — which the
harness has to score as `0/0` instead of an honest `0/6`. Importing inside the
test turns "the agent wrote nothing" into ordinary test failures.

**Grade in layers.** Don't write one all-or-nothing test. Split into "did the
basic thing work", "did it respect the harder requirement", and "did existing
behaviour survive". `tests_passed / tests_total` then tells you *how* an agent
failed, not just that it did. Task 03 is built this way deliberately: an agent
that reads only the top of the big file scores 10/13, and the 3 failures identify
exactly what it missed.

**Expect a non-zero floor on tasks with regression tests.** `agent_noop` scores
3/11 on task 02 and 3/13 on task 03, because the regression tests pass when
nothing has changed — which is correct behaviour for a regression test. So
`tests_passed` is not a percentage of work done; only `task_success` is a clean
yes/no. Check the floor with `--agents agent_noop` when you add a task.

**Keep the suite fast and offline.** It runs after every single agent run. There
is a 180-second cap (`testrunner.PYTEST_TIMEOUT_SECONDS`), and `ANTHROPIC_API_KEY`
is stripped from the test environment so a test can never spend money.

### Scaling to 10–20 tasks

The harness handles any number; the cost is what to watch. 15 tasks x 2 agents x
5 runs = 150 agent runs. Start with `--repeats 1` across all tasks to shake out
task bugs, then raise it.

Aim for a spread of sizes. The example set is one of each on purpose:

| Task | Size | What it isolates |
|---|---|---|
| `01_reverse_string` | tiny, from scratch | Control. Both agents should always pass, cheaply. If this ever differs, suspect the harness. |
| `02_flask_login` | medium, edit existing | Reading conventions from a small file, plus regressions. |
| `03_large_context` | ~2,050 lines | Whether the agent can find requirements scattered through a file too big to hold at once. |

---

## Plugging in an agent

An agent is any importable module with one function:

```python
# agent_mine.py
from bench.interface import AgentOutcome

def run_agent(working_dir: str, instruction: str) -> AgentOutcome:
    ...
    return AgentOutcome(
        status="done",           # "done" | "error" | "max_steps"
        root_steps=7,
        total_llm_calls=23,      # INCLUDING sub-agent / retry / critic calls
        total_tokens=145_000,
        detail="",
    )
```

```bash
python -m bench --agents agent_rlm agent_mine
```

The full contract, including what the harness guarantees you, is documented in
[bench/interface.py](bench/interface.py). If your agent genuinely cannot measure
one of the cost fields, return `UNKNOWN` (`-1`) rather than guessing — the harness
writes unknowns as blank cells so a fake zero can never drag a median down.

### The four agents included

| Module | LLM | Purpose |
|---|---|---|
| `agent_rlm` | yes | Recursive compression **on**. |
| `agent_baseline` | yes | Recursive compression **off**. The control group. |
| `agent_oracle` | no | Writes the known-correct answer. Establishes the ceiling; proves tasks are solvable. |
| `agent_noop` | no | Does nothing. Establishes the floor; catches tests that pass for free. |

### Why the two real agents share one loop

`agent_baseline` is not a separate implementation. It is the same loop, tools,
model, and step budget as `agent_rlm`, with `use_rlm=False`. When that flag is
off, large tool output is pasted into the context raw instead of being compressed
by sub-agents.

The raw path has a truncation ceiling, but it is **derived from the model's real
1M-token context window** (~600,000 chars) rather than picked arbitrarily. That
matters for fairness: a ceiling well below the real window would measure
blindfolding rather than context cost, and would hand the RLM an advantage it did
not earn. At the default, a 2,000-line file reaches the baseline byte-identical
and untruncated. Truncation is a last-resort guard against a hard API error, not
a property of the baseline.

That is deliberate. If the two agents also differed in loop structure or model, a
win for either would be uninterpretable — you would not know which change caused
it. One flag, one variable.

The one intentional exception is the system prompt: each agent is told the truth
about how its own tools behave (`CONDENSED OUTPUT` vs `RAW OUTPUT`, see
[`build_system_prompt`](rlm_agent/agent.py)). Lying to the baseline would measure
prompt accuracy rather than architecture.

Both are also reachable from the same CLI, which is the clearest way to watch the
difference by hand on one task:

```bash
rlm "your task"              # RLM: large reads are compressed by sub-agents
rlm --no-rlm "your task"     # baseline: large reads go into the context raw
```

Both agents read the same environment variables, so budgets always match:

| Variable | Default | Effect |
|---|---|---|
| `BENCH_MAX_STEPS` | `30` | Root-agent step cap. |
| `BENCH_MODEL` | `claude-opus-5` | Model for root **and** sub-agents. |
| `BENCH_BASELINE_CHARS` | `600000` | Baseline's raw-output ceiling (~150k tokens). |
| `BENCH_VERBOSE` | unset | Stream the agent trace to stderr. |

---

## Reading the results

### The CSV

`results/runs.csv`, one row per run — the raw data everything else is derived
from:

| Column | Meaning |
|---|---|
| `task`, `agent`, `run_number` | Which run this is. |
| `task_success` | `1` only if **every** test passed. The headline accuracy number. |
| `tests_passed` / `tests_total` | Partial credit. Has a non-zero floor — see above. |
| `time_sec` | Wall-clock for the agent, excluding test scoring. |
| `root_steps` | Root-agent plan-act-observe turns. |
| `total_llm_calls` | **Every** model call, sub-agents included. |
| `total_tokens` | All billed tokens: prompt + completion + cache. |
| `agent_status` | How it ended: `done`, `error`, `max_steps`, `timeout`, `crashed`, `context_overflow`. |
| `detail` | Error text or last test output. Where you look when a number is odd. |

`agent_status` and `detail` are extras beyond the requested columns; they exist
because a benchmark you cannot debug is a benchmark you cannot trust.

### The three tables

**Per-task** shows which tasks the agents differ on. Usually only some do — a
tiny task cannot exercise context management, so a difference there is noise.

**Overall** is one row per agent. The `not-done` column counts runs that ended in
something other than a clean `done`; a good pass rate built on timeouts means the
timeout is doing the work, not the agent.

**Head to head** compares the pair directly and marks small gaps as ties.

### The columns that reveal the RLM trade-off

This is the point of the whole exercise. **Read `total_llm_calls` and
`total_tokens` together, never separately.**

The RLM spends extra API calls to keep the root agent's context small. So the
expected signature of the RLM working is:

| Column | Expected for `agent_rlm` | Why |
|---|---|---|
| `total_llm_calls` | **higher** | Each large read costs sub-agent calls. This is the price paid, not a defect. |
| `total_tokens` | **lower** on large-context tasks | The root agent never sees the raw file, and its context does not accumulate it across turns. |
| `root_steps` | **lower or equal** | A cleaner context means fewer wasted turns re-reading and recovering. |
| `time_sec` | often **higher** | Sub-agent calls are largely sequential. Latency is the other half of the price. |
| `task_success` | **higher** on task 03 | The payoff: it can see the whole file. |

Concretely, on the ~2,050-line file in task 03, one `read_file` costs:

```
agent_rlm       4 sub-agent calls  ->     352 chars enter the root context
agent_baseline  0 sub-agent calls  ->  83,097 chars enter the root context
                                       (the ENTIRE file, untruncated)
```

That is a 236x difference in context consumed, bought with 4 extra API calls. The
baseline is not blindfolded here — it sees every line, including the `RULES`
registry at the very bottom. Its disadvantage, if any, has to come from having to
reason over 83k chars of mostly-irrelevant text, and from carrying that text in
its history for every subsequent turn. That is the real question, and it is the
one this design lets you answer.

Verify these mechanics yourself with `python bench_selftest.py`, which asserts
them against a fake model.

**Diagnosing an unexpected result:**

- RLM loses on calls, tokens **and** accuracy → compression is not paying for
  itself on these tasks. Most likely the tasks are too small: if nothing exceeds
  `DIRECT_CHAR_LIMIT` (4,000 chars), the RLM never activates and you are
  comparing an agent to itself. Add larger tasks.
- Both agents ~100% everywhere → the tasks are too easy to discriminate. Task 01
  is supposed to look like this; if task 03 does too, make it harder.
- Baseline shows `context_overflow` → it filled the 1M-token window by
  accumulating raw file content across turns. This is the naive approach's
  signature failure and a legitimate result, not a bug. The RLM agent should
  essentially never show it, since its observations are bounded regardless of
  file size.
- Baseline wins on tokens but loses on accuracy → check whether truncation is
  the cause before concluding anything. Grep the trace for `[TRUNCATED]`; at the
  default 600,000-char ceiling it should almost never fire.
- Many `timeout` or `max_steps` statuses → raise `--timeout` or
  `BENCH_MAX_STEPS` before comparing anything; a budget that binds is measuring
  the budget.

### How much to trust the numbers

**Directionally, not definitively.** With ~15 tasks at N=5 there are only 75 runs
per agent, from a non-deterministic model. So:

- **Small gaps are ties.** The harness enforces this: under 15% on cost metrics,
  or under 10 percentage points of pass rate, prints `TIE`. That is a judgement
  call about noise at this sample size, tunable via `TIE_THRESHOLD` in
  [bench/report.py](bench/report.py).
- **Medians, not means,** for time and cost — one retry-heavy outlier moves a
  5-sample mean more than it moves the truth. Pass rate stays a mean, because the
  average of 0s and 1s *is* the rate.
- **To sharpen a tie, add tasks rather than repeats.** More samples of the same
  task shrink the error bars on *that task*; they do not make the result
  generalise. Task variety does.
- **A per-task win on one task is an anecdote.** Look for the same direction
  across several tasks of similar size before believing it.

---

## Reference

```
python -m bench [options]

  -n, --repeats N     runs per (task, agent) pair            [5]
  --tasks NAME ...    only these tasks                       [all]
  --agents MOD ...    agent modules to compare               [agent_rlm agent_baseline]
  --timeout SEC       per-run wall-clock limit               [900]
  --out PATH          CSV destination                        [results/runs.csv]
  --timestamp         append a timestamp so runs don't overwrite
  --keep-workdirs     don't delete temp dirs (debugging one failure)
  --dry-run           validate tasks and agents, then exit
```

Debugging a single bad run:

```bash
BENCH_VERBOSE=1 python -m bench --tasks 03_large_context --agents agent_rlm \
    --repeats 1 --keep-workdirs
```

Layout:

```
bench/
  interface.py    the plug-in contract -- start here
  agents.py       importing agents by name
  tasks.py        finding and validating tasks
  runner.py       the run matrix, isolation, timeouts
  child.py        one agent run, in its own process
  testrunner.py   scoring a working directory with pytest
  report.py       CSV and summary tables
```
