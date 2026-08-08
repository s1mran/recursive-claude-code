"""The project's own test suite. `pytest` from the repo root runs this.

WHY THESE SHELL OUT
-------------------
Each check below is an existing standalone script, and each one monkey-patches
global state to do its job: `selftest.py` swaps `llm.complete`,
`bench_selftest.py` swaps `llm.get_client`, and all of them reset the
module-level counters in `rlm_agent.metrics`. Importing and calling them in one
pytest session would let that patching leak between tests, and a leaked fake
client is the kind of bug that makes a green suite meaningless.

A subprocess per check is the same isolation argument `bench/child.py` makes, for
the same reason. It costs a second and buys certainty.

WHAT IS NOT HERE
----------------
`tasks/*/tests/` are benchmark FIXTURES, not tests of this project. They are
written to run against a working directory where an agent has already done the
work, so against the repo root they fail by design -- correctly, since nothing
has solved them. `pyproject.toml` keeps them out of root collection; the harness
runs them itself with an explicit path. To check them by hand, point the oracle
at them:

    python -m bench --agents agent_oracle --repeats 1
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# (script, what it proves). Kept as data so adding a check is one line.
OFFLINE_SCRIPTS = [
    ("selftest.py", "sandbox escapes, the six tools, and RLM recursion depth"),
    ("bench_selftest.py", "root-vs-sub call metering, token totals, harness invariants"),
    ("mechanism_report.py", "the context/call measurement runs on the real tasks"),
]


def _run(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.parametrize(
    "script,proves", OFFLINE_SCRIPTS, ids=[s for s, _ in OFFLINE_SCRIPTS]
)
def test_offline_script(script: str, proves: str):
    """Each offline script exits 0."""
    result = _run([script])
    assert result.returncode == 0, (
        f"{script} failed (it proves: {proves})\n"
        f"--- stdout tail ---\n{result.stdout[-2000:]}\n"
        f"--- stderr tail ---\n{result.stderr[-2000:]}"
    )


def test_bench_dry_run_validates_tasks_and_agents():
    """Every task directory is well-formed and every default agent imports."""
    result = _run(["-m", "bench", "--dry-run"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "tasks and agents are valid" in result.stdout


def test_oracle_hits_the_ceiling_and_noop_hits_the_floor(tmp_path):
    """The benchmark's calibration check, end to end.

    `agent_oracle` must pass every task (so the tasks are solvable at all) and
    `agent_noop` must pass none (so no task can be passed without doing the
    work). If either end drifts, every real measurement built on these tasks is
    suspect -- which is why this is a test and not a note in the README.
    """
    csv_path = tmp_path / "calibration.csv"
    result = _run(
        [
            "-m", "bench",
            "--agents", "agent_oracle", "agent_noop",
            "--repeats", "1",
            "--out", str(csv_path),
        ],
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert csv_path.exists(), "the benchmark did not write a CSV"

    import csv as csv_module

    rows = list(csv_module.DictReader(csv_path.open()))
    assert rows, "the CSV has no data rows"

    oracle = [r for r in rows if r["agent"] == "agent_oracle"]
    noop = [r for r in rows if r["agent"] == "agent_noop"]
    assert len(oracle) == len(noop) > 0

    oracle_failures = [r["task"] for r in oracle if r["task_success"] != "1"]
    assert not oracle_failures, (
        f"agent_oracle should solve every task but failed: {oracle_failures}. "
        f"Those tasks are not solvable as written."
    )

    noop_passes = [r["task"] for r in noop if r["task_success"] != "0"]
    assert not noop_passes, (
        f"agent_noop should solve nothing but passed: {noop_passes}. "
        f"Those tasks pass without the work being done."
    )


def test_the_two_benchmarked_agents_differ_in_exactly_one_setting():
    """Parity guard for the controlled experiment.

    The comparison is only valid if `agent_rlm` and `agent_baseline` differ in
    one variable. This asserts that mechanically, so a well-meaning edit to one
    adapter cannot quietly break the control without turning a test red.
    """
    import dataclasses

    sys.path.insert(0, str(PROJECT_ROOT))
    import agent_baseline
    import agent_rlm

    rlm_settings = agent_rlm.build_settings()
    base_settings = agent_baseline.build_settings()

    differing = [
        field.name
        for field in dataclasses.fields(rlm_settings)
        if getattr(rlm_settings, field.name) != getattr(base_settings, field.name)
    ]
    assert differing == ["use_rlm"], (
        f"expected the two agents to differ only in use_rlm, but these differ: "
        f"{differing}. The comparison is no longer controlled."
    )


def test_both_agents_share_the_same_loop_and_tools():
    """The other half of parity: same code, not just same configuration."""
    sys.path.insert(0, str(PROJECT_ROOT))
    import agent_baseline
    import agent_rlm

    assert agent_rlm.agent.run is agent_baseline.agent.run, "the agents use different loops"
    assert agent_rlm.tools.TOOLS is agent_baseline.tools.TOOLS, "the agents use different tools"
    assert agent_rlm.MODEL == agent_baseline.MODEL, "the agents use different models"
    assert agent_rlm.MAX_STEPS == agent_baseline.MAX_STEPS, "the agents have different step caps"


def test_context_overflow_is_classified_separately_from_other_400s():
    """A too-long prompt must not be reported as a generic error.

    This is the baseline's characteristic failure, so misclassifying it would
    hide the most informative result the control group can produce.
    """
    sys.path.insert(0, str(PROJECT_ROOT))
    import httpx

    import anthropic
    from rlm_agent import llm

    def make_400(message: str) -> anthropic.BadRequestError:
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx.Response(
            400,
            request=request,
            json={"type": "error", "error": {"type": "invalid_request_error", "message": message}},
        )
        return anthropic.BadRequestError(message, response=response, body=None)

    overflow = [
        "prompt is too long: 1050000 tokens > 1000000 maximum",
        "input length and max_tokens exceed context window",
    ]
    not_overflow = [
        "messages: roles must alternate between user and assistant",
        "model: invalid model id",
    ]

    for message in overflow:
        assert llm._is_context_overflow(make_400(message)), f"should be overflow: {message}"
    for message in not_overflow:
        assert not llm._is_context_overflow(make_400(message)), f"should NOT be overflow: {message}"
