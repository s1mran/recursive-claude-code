"""Counters for one agent run: LLM calls, tokens, and steps.

WHY THIS EXISTS
---------------
The benchmark harness needs to compare two agents on cost, not just speed and
correctness. "Cost" for an LLM agent is really two numbers that pull in
opposite directions:

    total_llm_calls  -- how many times we hit the API (latency, rate limits)
    total_tokens     -- how much text we paid to process (money)

The RLM trades one for the other: it spends EXTRA calls (sub-agents) to keep the
root agent's context SMALL. You cannot see that trade-off unless you measure
both separately, which is what this module is for.

HOW IT WORKS
------------
Every API request in this project funnels through `llm._create()`, so there is
exactly one place to instrument. That single choke point is what makes these
numbers trustworthy: a sub-agent call cannot be forgotten here, because there is
no other way to reach the API.

A module-level singleton is normally a smell, but it is the right shape here:
one process = one agent run = one set of counters. The harness runs each agent
in its own subprocess (see bench/child.py), so there is no risk of two runs
sharing a counter.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Counters:
    """Everything we tally during a single agent run."""

    # --- LLM calls, split by who made them -------------------------------
    # root_llm_calls: the plan-act-observe loop deciding its next tool.
    # sub_llm_calls:  RLM sub-agents compressing a big tool result.
    # The split is the whole point: `agent_baseline` should show sub=0.
    root_llm_calls: int = 0
    sub_llm_calls: int = 0

    # --- Tokens, as reported by the API (never estimated locally) --------
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    # --- Loop progress ---------------------------------------------------
    # root_steps is the number of plan-act-observe turns the root agent used.
    # A step is not the same as a root LLM call if a call fails, so we count
    # it in agent.py rather than inferring it here.
    root_steps: int = 0

    # --- Context pressure (the thing the RLM is actually optimising) -----
    # The largest observation ever handed back to the root agent, in chars.
    # For agent_rlm this stays near direct_char_limit; for agent_baseline it
    # grows with whatever file the agent happened to read.
    max_observation_chars: int = 0
    total_observation_chars: int = 0

    # --- Sub-agent call sizes, for the writeup ---------------------------
    rlm_compressions: int = 0  # how many times compress() actually ran an LLM

    errors: list[str] = field(default_factory=list)

    @property
    def total_llm_calls(self) -> int:
        return self.root_llm_calls + self.sub_llm_calls

    @property
    def total_tokens(self) -> int:
        """Every token the API charged us for, cache included.

        Cache reads are billed at a discount rather than free, so leaving them
        out would understate a long conversation. We want the honest total.
        """
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )

    def to_dict(self) -> dict:
        """Flat dict for JSON. The two properties are added explicitly because
        `asdict()` only walks real fields, not computed ones."""
        data = asdict(self)
        data["total_llm_calls"] = self.total_llm_calls
        data["total_tokens"] = self.total_tokens
        return data


# The one counter set for this process.
COUNTERS = Counters()

# `run_command` can spawn threads in theory, and the SDK retries in the
# background, so the increments are guarded. Cheap insurance against a
# torn read producing a nonsense token total.
_LOCK = threading.Lock()


def reset() -> None:
    """Start a fresh run. Called by the harness child before invoking an agent."""
    global COUNTERS
    with _LOCK:
        COUNTERS = Counters()


def record_llm_call(*, kind: str, usage: object) -> None:
    """Log one API response. Called from `llm._create()` and nowhere else.

    `kind` is "root" or "sub". `usage` is the SDK's usage object; we read it
    defensively with getattr because a mocked/fake client (used by the offline
    tests) may not supply every field.
    """
    with _LOCK:
        if kind == "sub":
            COUNTERS.sub_llm_calls += 1
        else:
            COUNTERS.root_llm_calls += 1

        for attr in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ):
            value = getattr(usage, attr, None) or 0
            setattr(COUNTERS, attr, getattr(COUNTERS, attr) + int(value))


def record_step() -> None:
    with _LOCK:
        COUNTERS.root_steps += 1


def record_observation(chars: int) -> None:
    """Log how much text one tool result added to the root agent's context."""
    with _LOCK:
        COUNTERS.total_observation_chars += chars
        COUNTERS.max_observation_chars = max(COUNTERS.max_observation_chars, chars)


def record_compression() -> None:
    with _LOCK:
        COUNTERS.rlm_compressions += 1


def record_error(message: str) -> None:
    with _LOCK:
        # Bounded: a pathological run should not produce a giant JSON file.
        if len(COUNTERS.errors) < 20:
            COUNTERS.errors.append(message[:500])


def dump(path: str | Path) -> None:
    """Write the counters to JSON so the parent process can read them.

    The harness runs agents in a subprocess, so this file is the only channel
    the numbers travel through.
    """
    with _LOCK:
        payload = COUNTERS.to_dict()
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
