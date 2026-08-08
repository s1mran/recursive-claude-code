"""Agent under test #1: the RLM agent (recursive context compression ON).

This is a thin adapter. All the real work lives in `rlm_agent/`; this file only
translates between that package and the benchmark's `run_agent` contract.

Copy this file to add your own agent — the only requirement is a module-level
`run_agent(working_dir, instruction) -> AgentOutcome`.
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout

from bench.interface import AgentOutcome
from rlm_agent import agent, metrics, tools
from rlm_agent.config import Settings

# Read from the environment so a benchmark sweep can vary them without editing
# code (e.g. `BENCH_MAX_STEPS=15 python -m bench ...`). Both agents read the same
# variables, so they always run under identical budgets.
MAX_STEPS = int(os.environ.get("BENCH_MAX_STEPS", "30"))
MODEL = os.environ.get("BENCH_MODEL", "claude-opus-5")


def build_settings() -> Settings:
    """The RLM configuration. The `use_rlm=True` line is the only difference
    from `agent_baseline`; everything else is deliberately identical."""
    return Settings(
        root_model=MODEL,
        sub_model=MODEL,  # SAME model for root and sub-agents, so the comparison
        # is about architecture and not about model quality.
        max_steps=MAX_STEPS,
        use_rlm=True,
    )


def run_agent(working_dir: str, instruction: str) -> AgentOutcome:
    """Run the RLM agent once against `working_dir`."""
    settings = build_settings()
    workspace = tools.Workspace(working_dir)

    # The agent's TRACE is chatty and would drown the benchmark's own progress
    # output, so it is captured. On failure we surface the tail of it as
    # `detail`, which is usually enough to see what went wrong without having to
    # re-run by hand.
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        result = agent.run(task=instruction, workspace=workspace, settings=settings)

    if os.environ.get("BENCH_VERBOSE"):
        sys.stderr.write(buffer.getvalue())

    counters = metrics.COUNTERS
    return AgentOutcome(
        status=result.status,
        # From the RunResult, because a failed model call consumes a step
        # without producing a successful root LLM call.
        root_steps=result.steps,
        # From the metered choke point in llm.py: root calls PLUS every
        # recursive sub-agent call. This is the number that goes up when the
        # RLM is doing its job.
        total_llm_calls=counters.total_llm_calls,
        total_tokens=counters.total_tokens,
        detail=result.summary if result.status != "done" else "",
    )
