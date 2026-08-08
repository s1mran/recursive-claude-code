"""One agent run, in its own process.

    python -m bench.child --agent agent_rlm --working-dir DIR \
        --instruction-file FILE --result-file FILE

WHY A SUBPROCESS
----------------
Three reasons, all of which make the numbers more trustworthy:

  1. Timeouts actually work. Python cannot reliably interrupt arbitrary blocking
     code in-process; killing a process is dependable. The agent's own
     `run_command` children die too, because the parent kills the whole process
     group.
  2. A crash cannot take the harness down. A segfault or a runaway allocation
     costs one run instead of the entire benchmark.
  3. The metrics counters start genuinely clean. `rlm_agent.metrics` uses a
     module-level singleton, so a fresh process is the strongest possible reset —
     no chance of run 3 inheriting run 2's token count.

The result travels back as a JSON file rather than on stdout, because the agent
prints its own trace to stdout and mixing the two would mean parsing prose.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import traceback
from pathlib import Path

from bench.agents import load_agent
from bench.interface import STATUS_CRASHED, STATUS_TIMEOUT, AgentOutcome

# Filled in as soon as we know it, so the SIGTERM handler can flush partial
# metrics even if the agent never returns.
_RESULT_FILE: Path | None = None


def _write(path: Path, outcome: AgentOutcome) -> None:
    path.write_text(json.dumps(outcome.to_dict(), indent=2), encoding="utf-8")


def _partial_outcome(status: str, detail: str) -> AgentOutcome:
    """Best-effort metrics for a run that did not finish normally.

    A timed-out run still consumed real calls and tokens, and throwing that away
    would understate the cost of whichever agent times out more often. So we read
    whatever the counters got to before the interruption.
    """
    try:
        from rlm_agent import metrics

        counters = metrics.COUNTERS
        return AgentOutcome(
            status=status,
            root_steps=counters.root_steps,
            total_llm_calls=counters.total_llm_calls,
            total_tokens=counters.total_tokens,
            detail=detail,
        )
    except Exception:  # noqa: BLE001 - never let reporting hide the real failure
        return AgentOutcome(status=status, detail=detail)


def _on_sigterm(signum, frame):  # noqa: ANN001, ARG001
    """Flush what we know, then exit.

    The parent sends SIGTERM before SIGKILL specifically to give this handler a
    moment to run, so a timeout still reports the tokens it burned.
    """
    if _RESULT_FILE is not None:
        _write(_RESULT_FILE, _partial_outcome(STATUS_TIMEOUT, "killed by harness timeout"))
    sys.exit(124)  # conventional shell exit code for "timed out"


def main(argv: list[str] | None = None) -> int:
    global _RESULT_FILE

    parser = argparse.ArgumentParser(prog="bench.child")
    parser.add_argument("--agent", required=True, help="importable agent module name")
    parser.add_argument("--working-dir", required=True)
    parser.add_argument("--instruction-file", required=True)
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args(argv)

    _RESULT_FILE = Path(args.result_file)
    signal.signal(signal.SIGTERM, _on_sigterm)

    instruction = Path(args.instruction_file).read_text(encoding="utf-8")

    # Reset before the agent starts so the counters describe this run only.
    # Wrapped because a third-party agent need not depend on rlm_agent at all.
    try:
        from rlm_agent import metrics

        metrics.reset()
    except ImportError:
        pass

    try:
        module = load_agent(args.agent)
        outcome = module.run_agent(args.working_dir, instruction)
        if not isinstance(outcome, AgentOutcome):
            # A plain dict is accepted too, so an agent can avoid importing our
            # dataclass if it prefers.
            outcome = AgentOutcome.from_dict(dict(outcome))
    except BaseException as exc:  # noqa: BLE001 - a crash is a data point, not a bug
        detail = f"{type(exc).__name__}: {exc}"
        traceback.print_exc(file=sys.stderr)
        _write(_RESULT_FILE, _partial_outcome(STATUS_CRASHED, detail))
        return 1

    _write(_RESULT_FILE, outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
