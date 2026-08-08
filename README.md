# RLM Coding Agent

A small but genuinely working agentic coding assistant, in the spirit of Claude Code —
but built around a **Recursive Language Model (RLM)** for handling large context.

You give it a project folder and a task in plain English. It reads, searches, writes,
and edits files and runs commands in a loop until the task is done, printing a full
trace of what it's doing and why.

The interesting part is what happens when a tool produces a *lot* of output. Instead of
dumping a 3,000-line file into the main agent's conversation, a **separate sub-agent**
reads it — with the main agent's current goal in hand — and returns only the relevant
extract. If the content is too big even for one sub-agent, it's split into sections and
the process **recurses**, one sub-agent per section, then merges the results.

---

## Setup

Requires Python 3.10+.

```bash
git clone <this repo> && cd RLM

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY="sk-ant-..."   # from https://console.anthropic.com
```

## Testing it

Three levels, in increasing order of cost. The first two need **no API key and cost
nothing** — do those first.

**1. Unit-ish tests (instant, free).** Sandbox escapes, all six tools, and the recursion
arithmetic, checked against a fake sub-agent:

```bash
python selftest.py
```

**2. Full end-to-end demo (instant, free).** Runs the *real* agent loop, sandbox, tools,
RLM, and TRACE — only the two LLM calls are stubbed, with the root agent's decisions
scripted. It builds a working Flask `/login` app in a temp directory, edits it, and runs
its test suite for real:

```bash
pip install flask pytest    # only needed for the demo's smoke test
python demo_offline.py
```

Expect `4 passed` from pytest and a printed path to the generated project. This is the
fastest way to see the recursion: the demo drops the RLM thresholds to 300/700 chars so
even a 30-line file triggers a split.

**3. The real thing (costs money).** See Usage below.

## Usage

```bash
python -m rlm_agent <project_dir> "<task>"
```

### Example task to try

```bash
mkdir -p ~/demo/flaskapp
python -m rlm_agent ~/demo/flaskapp \
  "Create a Flask app with a /login route that accepts POST with username and
   password, checks them against a hardcoded dict, and returns JSON. Add a
   requirements.txt and a smoke test, then run the test to prove it works."
```

You'll see something like:

```
[step 1/30] list_dir
  why: I need to see whether the project is empty before creating files.
  args: .
  | ./ is empty

[step 2/30] write_file
  why: Starting with the Flask app itself so the route exists before tests.
  args: app.py (1,204 chars)
  | Created app.py (52 lines, 1,204 bytes)
...
[step 6/30] run_command
  why: Running the smoke test to verify /login actually works.
  args: python -m pytest -q
  | $ python -m pytest -q
  | exit code: 0
  | 2 passed in 0.31s

==============================================================================
  DONE after 7 step(s)
==============================================================================
Created app.py with a /login route ...
```

### Seeing the recursion

The RLM only kicks in on large output, so point it at something big:

```bash
python -m rlm_agent ~/some/large/repo \
  "Explain how authentication works in this codebase and where the session is set."
```

Lines marked `>> RLM depth=N` are recursive sub-agent calls. Depth 0 is the tool call
itself; depth 1 and 2 are sub-agents reading sections:

```
[step 3/30] read_file
  args: src/auth/session.py
  >> RLM depth=0 read_file src/auth/session.py (81,204 chars — too big for one sub-agent)
  >> RLM depth=0 split read_file src/auth/session.py into 4 sections
    >> RLM depth=1 read_file src/auth/session.py [section 1/4] (24,000 chars — section)
    << RLM depth=1 read_file src/auth/session.py [section 1/4] 24,000 -> 1,802 chars (8% of original)
    ...
  << RLM depth=0 read_file src/auth/session.py 81,204 -> 2,310 chars (3% of original)
```

To force the recursion on a small project (handy for learning), lower the thresholds:

```bash
python -m rlm_agent ./myproject "Summarise every file" --direct-limit 500 --leaf-limit 1500
```

### Flags

| Flag | Default | What it does |
|---|---|---|
| `--max-steps` | `30` | Hard cap on plan-act-observe turns |
| `--model` | `claude-opus-5` | Model for the root agent |
| `--sub-model` | `claude-opus-5` | Model for RLM sub-agents |
| `--effort` | `high` | Root agent reasoning depth (`low`…`max`) |
| `--sub-effort` | `low` | Sub-agent reasoning depth — extraction is an easy job |
| `--direct-limit` | `4000` | Tool output ≤ this many chars is passed through untouched |
| `--leaf-limit` | `24000` | Max chars given to one sub-agent before splitting |
| `--max-depth` | `2` | Max RLM recursion depth |
| `--no-commands` | off | Disable `run_command` entirely |

---

## Architecture

```
rlm_agent/
  config.py   all tunable constants and the Settings dataclass
  trace.py    the TRACE printed as it runs
  llm.py      the only file that talks to the Anthropic API
  tools.py    the sandbox (Workspace) + the six tools
  rlm.py      >>> the recursive delegation <<<
  agent.py    the plan-act-observe loop and the action schema
  cli.py      argument parsing
selftest.py     offline tests (no API calls)
demo_offline.py end-to-end demo with a stubbed model (no API calls)
```

Lines marked `-- RLM depth=N ... kept verbatim` in the trace are sections small enough to
skip the sub-agent entirely — logged so a pass-through section doesn't look like one that
went missing.

**Tools available to the root agent**

| Tool | RLM-wrapped? | Notes |
|---|---|---|
| `list_dir(path)` | no | Output is small by construction |
| `read_file(path)` | **yes** | Lines are numbered so extracts can cite `L42-L58` |
| `search_code(query, path)` | **yes** | Regex, falls back to literal substring |
| `write_file(path, content)` | n/a | Creates parent dirs |
| `edit_file(path, old_text, new_text)` | n/a | `old_text` must match **exactly once** |
| `run_command(command)` | **yes** (bonus) | Build/test logs get condensed too |
| `done(summary)` | n/a | Ends the loop |

**Safety**

- Every path is resolved (following symlinks) and rejected if it lands outside the
  project directory. `../`, absolute paths, and symlink escapes all fail closed.
- `MAX_STEPS` caps the loop; `--max-depth` caps the recursion.
- Binary files and oversized files are refused rather than read.
- `run_command` runs with your permissions in the project directory — use
  `--no-commands` when pointing the agent at anything you don't trust.

---

## How the tool decision works

The root agent doesn't call functions directly. Each turn it returns **one JSON object**
naming a tool and its arguments, and this program executes it. The shape is enforced by
the API itself via structured outputs (`output_config.format`), so the decision can never
come back as prose or malformed JSON:

```json
{
  "thought": "The route file exists; I need its current contents before editing.",
  "tool": "read_file",
  "path": "app.py",
  "query": "", "content": "", "old_text": "", "new_text": "", "command": "", "summary": ""
}
```

It's one flat object rather than a per-tool union because structured outputs require
`additionalProperties: false` — a free-form `args` bag isn't expressible. Unused fields
come back empty and the tools ignore them.

---

## Cost note

A run costs real money. The root agent is the expensive part (`--effort high`); sub-agents
run at `--sub-effort low` because extraction is a simple job. Recursion multiplies calls:
a 4-section file costs 5 sub-agent calls (4 sections + 1 merge). Lower `--max-steps` while
experimenting.
