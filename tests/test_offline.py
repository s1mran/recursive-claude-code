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


def _benchmark_arms():
    sys.path.insert(0, str(PROJECT_ROOT))
    import agent_baseline
    import agent_rlm
    import agent_rlm_ondemand

    return [agent_rlm, agent_rlm_ondemand, agent_baseline]


def test_every_pair_of_arms_differs_in_exactly_one_setting():
    """Parity guard for the controlled experiment.

    The comparison is only valid if the arms differ in one variable. Checked over
    every PAIR rather than against a single reference, so no arm can drift
    independently -- a well-meaning edit to any adapter turns this red.
    """
    import dataclasses
    from itertools import combinations

    arms = _benchmark_arms()
    for first, second in combinations(arms, 2):
        a, b = first.build_settings(), second.build_settings()
        differing = [
            field.name
            for field in dataclasses.fields(a)
            if getattr(a, field.name) != getattr(b, field.name)
        ]
        assert differing == ["delegation"], (
            f"{first.__name__} vs {second.__name__} should differ only in "
            f"delegation, but these differ: {differing}. "
            f"The comparison is no longer controlled."
        )


def test_the_three_arms_use_three_distinct_policies():
    """Two arms sharing a policy would be the same agent benchmarked twice."""
    policies = sorted(arm.build_settings().delegation for arm in _benchmark_arms())
    assert policies == ["eager", "off", "ondemand"], policies


def test_all_arms_share_the_same_loop_and_tools():
    """The other half of parity: same code, not just same configuration."""
    arms = _benchmark_arms()
    reference = arms[0]
    for arm in arms[1:]:
        assert arm.agent.run is reference.agent.run, f"{arm.__name__} uses a different loop"
        assert arm.tools.TOOLS is reference.tools.TOOLS, f"{arm.__name__} uses different tools"
        assert arm.MODEL == reference.MODEL, f"{arm.__name__} uses a different model"
        assert arm.MAX_STEPS == reference.MAX_STEPS, f"{arm.__name__} has a different step cap"


def test_delegate_tool_is_offered_only_under_the_ondemand_policy():
    """An agent must never be told about a tool its configuration would refuse."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from rlm_agent import agent as agent_mod
    from rlm_agent import tools as tools_mod
    from rlm_agent.config import Settings

    for policy, expected in (("eager", False), ("ondemand", True), ("off", False)):
        settings = Settings(delegation=policy)
        prompt = agent_mod.build_system_prompt(settings)
        assert ("delegate(path, query)" in prompt) is expected, (
            f"{policy}: delegate advertised={not expected}, expected {expected}"
        )
        assert ("delegate" in tools_mod.available_tools(settings)) is expected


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


def test_fake_llm_mode_runs_the_whole_pipeline_without_errors(tmp_path):
    """End-to-end smoke test of every arm, with the network removed.

    RLM_FAKE_LLM=1 swaps in a scripted client and changes nothing else, so this
    exercises the real loop, the real tool dispatch, the real recursion, the real
    subprocess isolation and the real pytest scoring. A crash here is a crash in
    production code.

    The assertion is on `agent_status`, NOT on `task_success`: the fake follows a
    fixed script and cannot solve anything, so 0% pass is the expected outcome.
    What must hold is that nothing errored, timed out or crashed on the way.
    """
    import csv as csv_module
    import os

    csv_path = tmp_path / "fake.csv"
    env = dict(os.environ)
    env["RLM_FAKE_LLM"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "bench", "--repeats", "1", "--out", str(csv_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]

    rows = list(csv_module.DictReader(csv_path.open()))
    assert rows, "no runs were recorded"

    broken = [
        f"{r['task']}/{r['agent']}: {r['agent_status']} — {r['detail'][:120]}"
        for r in rows
        if r["agent_status"] != "done"
    ]
    assert not broken, "runs that did not complete cleanly:\n  " + "\n  ".join(broken)

    # Every arm must have actually taken steps; a zero-step run means the loop
    # exited before dispatching a single tool, which would make the "no errors"
    # result meaningless.
    for row in rows:
        assert int(row["root_steps"]) > 1, f"{row['agent']} took {row['root_steps']} step(s)"


def test_delegate_spawns_sub_agents_only_when_the_material_warrants_it():
    """`delegate` must do real work on a big file and stay free on a small one."""
    import io
    from contextlib import redirect_stdout

    sys.path.insert(0, str(PROJECT_ROOT))
    from rlm_agent import metrics, tools
    from rlm_agent.config import Settings

    ondemand = Settings(delegation="ondemand")
    big = tools.Workspace(PROJECT_ROOT / "tasks" / "03_large_context" / "start")

    import os

    os.environ["RLM_FAKE_LLM"] = "1"
    try:
        from rlm_agent import llm

        llm._client = None  # force the fake to be picked up
        metrics.reset()
        with redirect_stdout(io.StringIO()):
            out = tools.call(
                "delegate", big, {"path": "pricing.py", "query": "which rules cap discounts?"},
                "goal", ondemand,
            )
        assert not out.startswith("ERROR"), out[:300]
        assert metrics.COUNTERS.sub_llm_calls > 0, "delegate made no sub-agent calls on an 83k file"

        # And it must be refused where it is not offered, rather than silently working.
        for policy in ("eager", "off"):
            with redirect_stdout(io.StringIO()):
                refused = tools.call(
                    "delegate", big, {"path": "pricing.py", "query": "x"},
                    "goal", Settings(delegation=policy),
                )
            assert refused.startswith("ERROR"), f"{policy} should refuse delegate, got: {refused[:200]}"
    finally:
        os.environ.pop("RLM_FAKE_LLM", None)
        from rlm_agent import llm

        llm._client = None


def test_concurrent_section_compression_preserves_order():
    """Sections are compressed in parallel but must merge top-to-bottom.

    The whole value of a condensed extract is that its `L42-L58` references still
    read in order. Concurrency that shuffled the sections would scramble those
    silently — the output would look plausible and cite the wrong places. So this
    asserts both determinism across repeated runs and ascending section order.
    """
    import io
    import os
    import re
    from contextlib import redirect_stdout

    sys.path.insert(0, str(PROJECT_ROOT))
    from rlm_agent import llm, rlm
    from rlm_agent.config import Settings

    big = (PROJECT_ROOT / "tasks" / "03_large_context" / "start" / "pricing.py").read_text()
    numbered = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(big.splitlines(), 1))

    def by_content(**kwargs):
        # Derived from the chunk itself, so any variation in the final output can
        # only come from ordering — never from the stub.
        body = kwargs["user"].split("--- BEGIN", 1)[1]
        match = re.search(r"^\s*(\d+)\s", body, re.M)
        return f"[extract starting at line {match.group(1) if match else '?'}]"

    os.environ["RLM_FAKE_LLM"] = "1"
    original = llm.complete
    llm.complete = by_content
    try:
        outputs = []
        for _ in range(5):
            with redirect_stdout(io.StringIO()):
                outputs.append(
                    rlm.compress(
                        text=numbered, goal="g", label="x",
                        settings=Settings(delegation="eager"),
                    )
                )
        assert len(set(outputs)) == 1, "concurrent compression is not deterministic"

        starts = [int(m) for m in re.findall(r"starting at line (\d+)", outputs[0])]
        assert len(starts) > 1, "the fixture did not split into multiple sections"
        assert starts == sorted(starts), f"sections merged out of order: {starts}"
    finally:
        llm.complete = original
        os.environ.pop("RLM_FAKE_LLM", None)


def test_balanced_splitting_is_lossless_and_adds_no_calls():
    """Sections must divide evenly without changing content or section count.

    Balance is a latency optimisation: sections run in parallel, so the slowest
    one is the critical path, and a greedy 24k/24k/2k split waits on a full-size
    section while a tiny one idles. The two things that must NOT change are the
    bytes (accuracy) and the number of sections (cost) -- an extra section is an
    extra API call, which would make this a trade rather than a free win.
    """
    sys.path.insert(0, str(PROJECT_ROOT))
    from rlm_agent.config import Settings
    from rlm_agent.rlm import _split_into_sections

    settings = Settings()
    big = (PROJECT_ROOT / "tasks" / "03_large_context" / "start" / "pricing.py").read_text()
    numbered = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(big.splitlines(), 1))

    for text in (numbered, numbered[:50_000], numbered[:30_000], numbered * 2):
        limit = settings.leaf_char_limit
        sections = _split_into_sections(text, limit)

        # Lossless: concatenating the sections must reproduce the input exactly.
        assert "".join(sections) == text, "splitting altered or dropped content"

        # No ceiling violation.
        assert all(len(s) <= limit for s in sections), "a section exceeded the leaf limit"

        # No extra calls: never more sections than the minimum the ceiling forces.
        minimum = max(1, -(-len(text) // limit))
        assert len(sections) <= minimum, (
            f"{len(sections)} sections where {minimum} suffice — that is an extra API call"
        )

        # Actually balanced: the largest section should not dwarf the mean. A
        # greedy pack fails this (a 2k remainder next to a 24k section).
        if len(sections) > 1:
            mean = len(text) / len(sections)
            assert max(len(s) for s in sections) <= mean * 1.35, (
                f"sections are unbalanced: sizes={[len(s) for s in sections]}"
            )


def test_parallel_and_sequential_compression_agree_exactly():
    """Concurrency must be an optimisation, never a behaviour change.

    Same input through both paths must yield the same bytes and the same number
    of sub-agent calls. If concurrency changed either, it would be buying latency
    with accuracy or with cost, which is the whole thing it must not do.
    """
    import io
    import os
    import threading
    from contextlib import redirect_stdout

    sys.path.insert(0, str(PROJECT_ROOT))
    from rlm_agent import llm, rlm
    from rlm_agent.config import Settings

    big = (PROJECT_ROOT / "tasks" / "03_large_context" / "start" / "pricing.py").read_text()
    numbered = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(big.splitlines(), 1))

    os.environ["RLM_FAKE_LLM"] = "1"
    original = llm.complete
    try:
        results = {}
        for parallel in (1, 8):
            calls = []
            lock = threading.Lock()

            def stub(**kwargs):
                # Reply derived from the input, so any divergence between the two
                # runs can only come from ordering or from a missed section.
                with lock:
                    calls.append(len(kwargs["user"]))
                return f"[extract of {len(kwargs['user'])} chars]"

            llm.complete = stub
            with redirect_stdout(io.StringIO()):
                out = rlm.compress(
                    text=numbered, goal="g", label="f",
                    settings=Settings(delegation="eager", max_parallel_sections=parallel),
                )
            results[parallel] = (out, len(calls))

        assert results[1][0] == results[8][0], "parallel and sequential produced different output"
        assert results[1][1] == results[8][1], (
            f"call counts differ: sequential={results[1][1]} parallel={results[8][1]}"
        )
    finally:
        llm.complete = original
        os.environ.pop("RLM_FAKE_LLM", None)
