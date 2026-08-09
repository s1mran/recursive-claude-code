"""Agent under test #2: the baseline agent (recursive context compression OFF).

This is the control group. It shares the loop, the tools, the model, the step
budget and (almost) the prompt with `agent_rlm`. One thing differs: when a tool
produces a large result, the baseline pastes it into its own context RAW instead
of sending it to sub-agents for compression.

That single-variable design is on purpose. If the two agents differed in loop
structure or model as well, a win for either one would be uninterpretable — you
would not know which change caused it.

The prompt difference is not a second variable: each agent is told the truth
about how its own tools behave (condensed vs. raw), because lying to the
baseline would measure prompt accuracy rather than architecture. See
`rlm_agent/agent.py::build_system_prompt`.
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout

from bench.interface import AgentOutcome
from rlm_agent import agent, metrics, tools
from rlm_agent.config import MAX_STEPS as CONFIG_MAX_STEPS
from rlm_agent.config import BASELINE_CHAR_LIMIT, DELEGATION_OFF, ROOT_MODEL, Settings

# Identical budgets to agent_rlm — same env vars, same config.py defaults, so a
# model or step-cap change applies to both agents at once and cannot skew the
# comparison by being applied to only one of them.
MAX_STEPS = int(os.environ.get("BENCH_MAX_STEPS", str(CONFIG_MAX_STEPS)))
MODEL = os.environ.get("BENCH_MODEL", ROOT_MODEL)

# The truncation ceiling for raw tool output, in characters. The default is
# derived from the model's real 1M-token context window (see config.py), which
# works out to ~600,000 chars -- so a few-thousand-line file arrives COMPLETELY
# UNTRUNCATED and this agent is a genuine "paste it all in" control.
#
# Do not lower this to make the contrast look better. A cap well below the real
# window measures blindfolding rather than context cost, and would hand the RLM
# an advantage it did not earn. Sweeping it deliberately is fair game if you want
# to separate "compression helps" from "a bigger budget helps".
RAW_CHAR_LIMIT = int(os.environ.get("BENCH_BASELINE_CHARS", str(BASELINE_CHAR_LIMIT)))


def build_settings() -> Settings:
    return Settings(
        root_model=MODEL,
        sub_model=MODEL,
        max_steps=MAX_STEPS,
        delegation=DELEGATION_OFF,  # <-- the entire difference from the RLM arms
        baseline_char_limit=RAW_CHAR_LIMIT,
    )


def run_agent(working_dir: str, instruction: str) -> AgentOutcome:
    """Run the baseline agent once against `working_dir`."""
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
        # For this agent `total_llm_calls` should equal the number of root calls,
        # because nothing else ever talks to the model. If you see sub-calls here,
        # the RLM did not actually get switched off.
        total_llm_calls=counters.total_llm_calls,
        total_tokens=counters.total_tokens,
        detail=result.summary if result.status != "done" else "",
    )
