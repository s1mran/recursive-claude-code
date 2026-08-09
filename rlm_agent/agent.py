"""The root agent: a plan-act-observe loop over a fixed set of tools.

    plan     -> ask the model for one JSON decision: {thought, tool, ...args}
    act      -> run that tool inside the sandbox
    observe  -> append the (RLM-compressed) result to the conversation
    repeat   -> until the model calls done(), or MAX_STEPS is hit

The model never executes anything itself. It only *names* a tool and its
arguments; this file is the thing with hands.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from . import llm, metrics, tools, trace
from .config import (
    DELEGATION_EAGER,
    DELEGATION_OFF,
    DELEGATION_ONDEMAND,
    ROOT_MAX_TOKENS,
    Settings,
)

# ---------------------------------------------------------------------------
# The action schema
# ---------------------------------------------------------------------------
# One flat object rather than a per-tool union, for two reasons:
#   1. Structured outputs require `additionalProperties: false`, so a free-form
#      `args` bag is not expressible — every field has to be declared.
#   2. A flat schema is far easier to read while you're learning the code.
# Unused fields come back as empty strings, which the tools simply ignore.
ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {
            "type": "string",
            "description": "One or two sentences: what you know now and why this tool is next.",
        },
        "tool": {
            "type": "string",
            "enum": [
                "list_dir",
                "read_file",
                "read_lines",
                "search_code",
                "write_file",
                "edit_file",
                "run_command",
                "delegate",
                "done",
            ],
        },
        "path": {"type": "string", "description": "Project-relative path. '' if unused."},
        "query": {
            "type": "string",
            "description": "search_code pattern, or the delegate question. '' if unused.",
        },
        "start_line": {
            "type": "integer",
            "description": "read_lines: first line (1-based, inclusive). 0 if unused.",
        },
        "end_line": {
            "type": "integer",
            "description": "read_lines: last line (1-based, inclusive). 0 if unused.",
        },
        "content": {"type": "string", "description": "write_file body. '' if unused."},
        "old_text": {"type": "string", "description": "edit_file: exact text to replace. '' if unused."},
        "new_text": {"type": "string", "description": "edit_file: replacement text. '' if unused."},
        "command": {"type": "string", "description": "run_command shell command. '' if unused."},
        "summary": {"type": "string", "description": "done: what you accomplished. '' if unused."},
    },
    "required": [
        "thought", "tool", "path", "query", "start_line", "end_line",
        "content", "old_text", "new_text", "command", "summary",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You are a coding agent working inside a single project directory. You act by \
choosing exactly ONE tool per turn; the harness runs it and shows you the result.

TOOLS
  list_dir(path)                  List one directory. Use "." for the project root.
  read_file(path)                 Read a whole file.
  read_lines(path, start_line, end_line)
                                  Read an EXACT slice of a file, 1-based and inclusive.
                                  Never condensed, never summarised — the literal
                                  characters. Use this before edit_file.
  search_code(query, path)        Regex/substring search across the project.
                                  path is optional.
  write_file(path, content)       Create or overwrite a file with the full content.
  edit_file(path, old_text, new_text)
                                  Replace old_text with new_text. old_text must appear
                                  EXACTLY ONCE and match character-for-character,
                                  including indentation. Prefer this over rewriting a
                                  whole file for small changes.
  run_command(command)            Run a shell command in the project directory.
  delegate(path, query)           Ask sub-agents a question about a whole file.
  done(summary)                   Finish. Only call this when the task is actually complete.

RULES
- Fill in only the fields your chosen tool needs; leave every other field as "".
- Never guess at a file's contents. read_file or search_code first, then edit.
- When read_file gives you line numbers (`  42  code`), those are display only.
  Do NOT include them in old_text/new_text — copy the code itself.
- Prefer small, targeted edits. Do not refactor or add files the task did not ask for.
- If a tool returns an ERROR, read it and adjust; do not retry the identical call.
- Verify your work when it is cheap to do so (run the tests, import the module,
  check the file back). Then call done() with an honest summary — if something is
  incomplete or failing, say so rather than claiming success.
- Work autonomously. Nobody is available to answer questions mid-task.
"""

# ---------------------------------------------------------------------------
# The one prompt difference between the two benchmarked agents
# ---------------------------------------------------------------------------
# Each agent has to be told the truth about how its own tools behave, or the
# comparison measures prompt accuracy instead of architecture. The RLM agent is
# told its reads come back condensed; the baseline is told its reads come back
# raw and may be cut off. Everything above this line is identical for both.

# Stripped from the prompt unless the on-demand policy is active, so an agent is
# never told about a tool its configuration would refuse.
_DELEGATE_TOOL_LINE = (
    "  delegate(path, query)           Ask sub-agents a question about a whole file.\n"
)

_EAGER_TAIL = """
CONDENSED OUTPUT
Large tool results do not reach you verbatim. A separate sub-agent reads the raw
text with your current task in mind and returns only the relevant parts, with line
references like L42-L58.

Because a condensed extract is a summary, it is NOT safe to copy into edit_file's
old_text — the exact spacing and punctuation may differ. When an extract points you
at a range, call read_lines(path, start_line, end_line) to get the literal text
first, then edit. read_lines is never condensed and costs no extra calls.
"""

_ONDEMAND_TAIL = """
EXACT OUTPUT, AND WHEN TO DELEGATE
Tool results reach you verbatim, exactly as produced. Very large results are cut
off at a fixed size with a [TRUNCATED] note; narrow the request to see the rest.
Reading, searching and running commands cost no extra model calls, so explore
freely with them.

You also have one tool that DOES cost extra model calls:

  delegate(path, query)           Hand a whole file to sub-agents with a specific
                                  question. They read it and return a distilled
                                  answer. You never see the raw text.

Use delegate when you need to UNDERSTAND something too large to read — "which of
these rules apply to discounts", "summarise how errors are handled across this
file". Do NOT use it for anything a search or a line range would answer exactly:
locating a symbol, checking a constant, or getting text you intend to edit. Those
are cheaper, exact, and immediate.

For editing, always get the literal text with read_lines first. A delegated answer
is a summary and will not match character-for-character.
"""

_OFF_TAIL = """
RAW OUTPUT
Tool results reach you verbatim, exactly as produced. Very large results are cut
off at a fixed size, and the cut is marked with a [TRUNCATED] note telling you how
much you did not see. If you hit one, read a narrower target (a specific file, a
line range via read_lines, or a more precise search) to get the rest.
"""

_TAILS = {
    DELEGATION_EAGER: _EAGER_TAIL,
    DELEGATION_ONDEMAND: _ONDEMAND_TAIL,
    DELEGATION_OFF: _OFF_TAIL,
}


def build_system_prompt(settings: Settings) -> str:
    """Assemble the system prompt for whichever delegation policy is running.

    Each variant is told the truth about how ITS tools behave. Describing
    condensed output to an agent that receives exact text (or vice versa) would
    make the benchmark measure prompt accuracy instead of architecture.
    """
    tail = _TAILS.get(settings.delegation, _OFF_TAIL)
    prompt = SYSTEM_PROMPT
    if not settings.can_delegate_on_demand:
        # Never advertise a tool this configuration would refuse.
        prompt = prompt.replace(_DELEGATE_TOOL_LINE, "")
    return prompt + tail


def _observation_message(step: int, tool: str, observation: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": f"[result of step {step}: {tool}]\n{observation}",
    }


@dataclass
class RunResult:
    """What one agent run produced.

    `run()` used to return a bare exit code, which is all the CLI needs. The
    benchmark harness needs more than that — specifically how the run ENDED,
    because "finished in 4 steps" and "burned all 30 steps and gave up" are very
    different outcomes that would otherwise both just be "the agent ran".
    """

    exit_code: int  # 0 = done() was called, 1 = error, 2 = hit the step cap
    status: str  # "done" | "error" | "max_steps" | "context_overflow"
    steps: int  # root plan-act-observe turns actually used
    summary: str = ""  # the agent's own account of what it did

    @property
    def called_done(self) -> bool:
        """True if the agent believed it finished.

        Deliberately NOT the same as task success — the harness decides that by
        running the tests. An agent can call done() on broken code, and knowing
        how often it does is one of the more interesting things to measure.
        """
        return self.status == "done"


def run(*, task: str, workspace: tools.Workspace, settings: Settings) -> RunResult:
    """Run the agent to completion.

    Returns a RunResult; callers that only care about the process exit status
    should use `.exit_code`.
    """
    trace.banner(task, str(workspace.root), settings.root_model, settings.max_steps)
    system_prompt = build_system_prompt(settings)

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"Project directory: {workspace.root}\n\n"
                f"TASK:\n{task}\n\n"
                f"Begin. Choose your first tool."
            ),
        }
    ]

    for step in range(1, settings.max_steps + 1):
        metrics.record_step()

        # ---------------- PLAN ----------------
        try:
            action = llm.complete_json(
                system=system_prompt,
                messages=messages,
                schema=ACTION_SCHEMA,
                model=settings.root_model,
                max_tokens=ROOT_MAX_TOKENS,
                effort=settings.root_effort,
            )
        except llm.ContextOverflowError as exc:
            # Checked before the generic LLMError below, since it is a subclass.
            # Reported separately because for a non-compressing agent this is the
            # expected way to fail, and averaging it into "error" would hide the
            # single most informative thing the baseline can tell us.
            trace.aborted(f"context window exceeded on step {step}: {exc}")
            metrics.record_error(f"step {step}: context overflow: {exc}")
            return RunResult(
                exit_code=1, status="context_overflow", steps=step, summary=str(exc)
            )
        except llm.LLMError as exc:
            trace.aborted(f"model error on step {step}: {exc}")
            metrics.record_error(f"step {step}: {exc}")
            return RunResult(exit_code=1, status="error", steps=step, summary=str(exc))

        tool = action.get("tool", "")
        thought = action.get("thought", "")
        trace.step(step, settings.max_steps, tool, thought)

        # The assistant's own decision goes back into the history verbatim, so
        # the model can see what it already tried.
        messages.append({"role": "assistant", "content": json.dumps(action)})

        # ---------------- ACT ----------------
        if tool == "done":
            summary = action.get("summary") or "(no summary given)"
            trace.done(summary, step)
            return RunResult(exit_code=0, status="done", steps=step, summary=summary)

        trace.tool_args(tools.describe_args(tool, action))

        # `goal` is what makes the RLM sub-agents relevant rather than generic:
        # they are told the overall task AND what the root agent is doing now.
        goal = f"{task}\n\nThe main agent's immediate reason for this tool call: {thought}"
        observation = tools.call(tool, workspace, action, goal, settings)

        # ---------------- OBSERVE ----------------
        # Measured here, at the moment text actually enters the root context.
        # This is the number the RLM exists to hold down, so it is worth
        # recording even though it is not one of the headline CSV columns.
        metrics.record_observation(len(observation))
        trace.observation(observation)
        messages.append(_observation_message(step, tool, observation))

    reason = f"reached the {settings.max_steps}-step limit without calling done()"
    trace.aborted(reason)
    return RunResult(
        exit_code=2, status="max_steps", steps=settings.max_steps, summary=reason
    )
