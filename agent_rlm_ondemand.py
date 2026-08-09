"""Agent under test #3: recursive delegation, but ON DEMAND.

This is the arm that follows the RLM paper's actual design, and it exists because
`agent_rlm` (eager) diverges from it in two ways that matter for a coding agent:

  1. WHEN delegation happens. In the paper the model calls `llm_query()` itself,
     after exploring with free deterministic code. Eager compression fires on
     every large read whether or not comprehension was needed, so counting or
     locating something costs sub-agent calls that a grep would have answered
     exactly, for nothing.

  2. WHAT comes back. The paper's REPL returns exact substrings
     (`context[1000:2000]`); eager compression returns a prose summary. That is a
     poor fit here because `edit_file` matches `old_text` character-for-character,
     so a summary cannot be edited from — the agent has to read again anyway.

Under this policy every tool is exact and free, and `delegate(path, query)` is
the one tool that spends sub-agent calls, only when the agent asks for it.

Everything else — loop, model, step budget, prompts up to the delegation section
— is shared with the other two arms, so the three differ in exactly one setting.
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout

from bench.interface import AgentOutcome
from rlm_agent import agent, metrics, tools
from rlm_agent.config import MAX_STEPS as CONFIG_MAX_STEPS
from rlm_agent.config import DELEGATION_ONDEMAND, ROOT_MODEL, Settings

# Identical budgets to the other arms — same env vars, same config.py defaults.
MAX_STEPS = int(os.environ.get("BENCH_MAX_STEPS", str(CONFIG_MAX_STEPS)))
MODEL = os.environ.get("BENCH_MODEL", ROOT_MODEL)


def build_settings() -> Settings:
    return Settings(
        root_model=MODEL,
        sub_model=MODEL,
        max_steps=MAX_STEPS,
        delegation=DELEGATION_ONDEMAND,  # <-- the entire difference from the other arms
    )


def run_agent(working_dir: str, instruction: str) -> AgentOutcome:
    """Run the on-demand RLM agent once against `working_dir`."""
    settings = build_settings()
    workspace = tools.Workspace(working_dir)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        result = agent.run(task=instruction, workspace=workspace, settings=settings)

    if os.environ.get("BENCH_VERBOSE"):
        sys.stderr.write(buffer.getvalue())

    counters = metrics.COUNTERS
    return AgentOutcome(
        status=result.status,
        root_steps=result.steps,
        # The number to watch. Unlike the eager arm, sub-calls here are not a
        # function of file size — they are a function of how often the agent
        # judged that it needed comprehension rather than retrieval. If this
        # equals root_steps, the agent never delegated at all, which is itself a
        # finding about whether coding tasks want recursive summarisation.
        total_llm_calls=counters.total_llm_calls,
        total_tokens=counters.total_tokens,
        detail=result.summary if result.status != "done" else "",
    )
