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
