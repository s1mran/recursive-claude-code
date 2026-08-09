"""Offline checks for the benchmark harness itself. No API key, no spending.

    python bench_selftest.py

The harness produces the numbers you will draw conclusions from, so those numbers
need their own tests. This file substitutes a FAKE Anthropic client for the real
one and then asserts the things that would silently corrupt a comparison if they
broke:

  1. root vs sub LLM calls are counted separately and correctly
  2. tokens are summed from the API's usage field, cache included
  3. the `off` policy really does make zero sub-agent calls
  4. the RLM agent keeps its largest observation small; the baseline does not

Point 4 is the mechanism the whole project is about, so it is worth asserting
rather than assuming.

The fake is installed at `llm.get_client`, deliberately NOT at `llm._create`.
Patching `_create` would bypass the very instrumentation we are trying to test.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

from rlm_agent import agent, llm, metrics, tools
from rlm_agent.config import DELEGATION_EAGER, DELEGATION_OFF, Settings

PROJECT_ROOT = Path(__file__).resolve().parent
LARGE_FILE = PROJECT_ROOT / "tasks" / "03_large_context" / "start" / "pricing.py"

# Token counts per fake response. Arbitrary but distinct, so a mis-summed total is
# obvious rather than coincidentally right.
FAKE_INPUT_TOKENS = 100
FAKE_OUTPUT_TOKENS = 10
FAKE_CACHE_READ_TOKENS = 5


@dataclass
class FakeUsage:
    input_tokens: int = FAKE_INPUT_TOKENS
    output_tokens: int = FAKE_OUTPUT_TOKENS
    cache_read_input_tokens: int = FAKE_CACHE_READ_TOKENS
    cache_creation_input_tokens: int = 0


@dataclass
class FakeBlock:
    text: str
    type: str = "text"


@dataclass
class FakeResponse:
    content: list
    usage: FakeUsage
    stop_reason: str = "end_turn"
    stop_details: object = None


class FakeMessages:
    """Stands in for `client.messages`, scripting the root agent's decisions."""

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.root_calls = 0
        self.sub_calls = 0

    def create(self, **kwargs):
        # This is exactly how llm.py distinguishes the two call sites: only
        # complete_json() passes a `format` inside output_config.
        output_config = kwargs.get("output_config") or {}
        is_root = "format" in output_config

        if is_root:
            self.root_calls += 1
            action = self.script.pop(0) if self.script else _done_action()
            body = json.dumps(action)
        else:
            self.sub_calls += 1
            # A realistic sub-agent result: much smaller than its input.
            body = "[condensed extract: 3 relevant lines, L1-L3]"

        return FakeResponse(content=[FakeBlock(text=body)], usage=FakeUsage())


class FakeClient:
    def __init__(self, script: list[dict]):
        self.messages = FakeMessages(script)


def _action(**overrides) -> dict:
    """A full ACTION_SCHEMA object; the schema requires every field present."""
    action = {
        "thought": "test",
        "tool": "done",
        "path": "",
        "query": "",
        "start_line": 0,
        "end_line": 0,
        "content": "",
        "old_text": "",
        "new_text": "",
        "command": "",
        "summary": "",
    }
    action.update(overrides)
    return action


def _done_action() -> dict:
    return _action(tool="done", summary="finished")


def check(name: str, condition: bool, detail: str = "") -> None:
    """Report one assertion.

    `detail` is shown only on failure. It usually reads as an explanation of what
    went wrong ("the off policy is not taking effect"), so printing it next to a
    PASS would state the opposite of the result.
    """
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}")
    if not condition:
        if detail:
            print(f"         -> {detail}")
        raise SystemExit(1)


def run_scripted(*, delegation: str, script: list[dict], workspace_root: Path):
    """Run the real agent loop against the fake client, and return the counters."""
    metrics.reset()
    fake = FakeClient(script)

    original_get_client = llm.get_client
    llm.get_client = lambda: fake  # type: ignore[assignment]
    # The client is also cached inside llm; clear it so our fake is definitely used.
    llm._client = fake  # type: ignore[attr-defined]
    try:
        # Defaults on purpose: the thresholds under test must be the ones that
        # actually ship, or the selftest validates a configuration nobody runs.
        settings = Settings(max_steps=10, delegation=delegation)
        # The agent's TRACE is captured: it prints a 60,000-char observation in the
        # baseline case, which would bury the check results.
        with redirect_stdout(io.StringIO()):
            result = agent.run(
                task="test task",
                workspace=tools.Workspace(workspace_root),
                settings=settings,
            )
    finally:
        llm.get_client = original_get_client  # type: ignore[assignment]
        llm._client = None  # type: ignore[attr-defined]

    return result, fake.messages, metrics.COUNTERS


def main() -> None:
    if not LARGE_FILE.is_file():
        raise SystemExit(
            f"missing {LARGE_FILE}. Run:\n"
            f"  python tasks/03_large_context/generate_start.py"
        )

    root = Path(tempfile.mkdtemp(prefix="bench-selftest-"))
    try:
        shutil.copy(LARGE_FILE, root / "pricing.py")
        big_chars = (root / "pricing.py").stat().st_size

        # A two-step script: read the big file, then finish. One read is enough to
        # trigger the RLM, and keeping the script short keeps the arithmetic easy
        # to check by hand.
        script = [_action(tool="read_file", path="pricing.py"), _done_action()]

        print(f"\nFixture: pricing.py ({big_chars:,} chars)")

        print("\n1. Metering the eager RLM agent (delegation=eager)")
        result, fake, counters = run_scripted(delegation=DELEGATION_EAGER, script=list(script), workspace_root=root)

        check("the loop finished by calling done()", result.status == "done", result.status)
        check("root steps were counted", counters.root_steps == 2, f"{counters.root_steps}")
        check(
            "root LLM calls match the fake's own tally",
            counters.root_llm_calls == fake.root_calls == 2,
            f"counters={counters.root_llm_calls} fake={fake.root_calls}",
        )
        check(
            "sub-agent calls happened and were counted separately",
            counters.sub_llm_calls == fake.sub_calls > 0,
            f"counters={counters.sub_llm_calls} fake={fake.sub_calls}",
        )
        rlm_calls = counters.total_llm_calls
        rlm_tokens = counters.total_tokens
        rlm_max_obs = counters.max_observation_chars

        per_call = FAKE_INPUT_TOKENS + FAKE_OUTPUT_TOKENS + FAKE_CACHE_READ_TOKENS
        check(
            "tokens are summed across every call, cache included",
            rlm_tokens == rlm_calls * per_call,
            f"{rlm_tokens} != {rlm_calls} calls x {per_call}",
        )
        print(
            f"         rlm: {counters.root_llm_calls} root + {counters.sub_llm_calls} sub "
            f"= {rlm_calls} calls, {rlm_tokens:,} tokens, "
            f"largest observation {rlm_max_obs:,} chars"
        )

        print("\n2. Metering the baseline agent (delegation=off)")
        result, fake, counters = run_scripted(delegation=DELEGATION_OFF, script=list(script), workspace_root=root)

        check("the loop finished by calling done()", result.status == "done", result.status)
        check(
            "the baseline makes ZERO sub-agent calls",
            counters.sub_llm_calls == 0,
            f"{counters.sub_llm_calls} sub-calls — the off policy is not taking effect",
        )
        check(
            "so its total calls equal its root calls",
            counters.total_llm_calls == counters.root_llm_calls == 2,
            f"total={counters.total_llm_calls} root={counters.root_llm_calls}",
        )
        # The fairness property: the control group must receive the WHOLE file.
        # A ceiling low enough to cut a 2,000-line file would measure
        # blindfolding rather than context cost, and would flatter the RLM.
        check(
            "the whole file reached the baseline untruncated (a fair control)",
            counters.max_observation_chars > big_chars,
            f"largest observation was {counters.max_observation_chars:,} chars but the "
            f"file alone is {big_chars:,} — the baseline was truncated",
        )
        base_calls = counters.total_llm_calls
        base_tokens = counters.total_tokens
        base_max_obs = counters.max_observation_chars
        print(
            f"         baseline: {base_calls} calls, {base_tokens:,} tokens, "
            f"largest observation {base_max_obs:,} chars"
        )

        print("\n3. The trade-off the benchmark exists to measure")
        check(
            "the RLM agent makes MORE LLM calls than the baseline",
            rlm_calls > base_calls,
            f"rlm={rlm_calls} baseline={base_calls}",
        )
        check(
            "but keeps FAR less text in the root context",
            rlm_max_obs * 4 < base_max_obs,
            f"rlm={rlm_max_obs:,} chars vs baseline={base_max_obs:,} chars",
        )
        ratio = base_max_obs / max(rlm_max_obs, 1)
        print(
            f"         extra calls: +{rlm_calls - base_calls}  |  "
            f"root context: {ratio:.0f}x smaller"
        )
        print(
            "\n         That is the whole thesis in two numbers. Whether the trade is\n"
            "         WORTH it is what the real benchmark measures on real tasks."
        )

        print("\n4. Harness invariants")
        metrics.reset()
        check(
            "reset() clears the counters between runs",
            metrics.COUNTERS.total_llm_calls == 0 and metrics.COUNTERS.root_steps == 0,
            "counters survived a reset",
        )

        from bench.interface import UNKNOWN, AgentOutcome
        from bench.runner import RunRecord

        record = RunRecord(
            task="t", agent="a", run_number=1, task_success=False,
            tests_passed=0, tests_total=0, time_sec=1.0,
            root_steps=UNKNOWN, total_llm_calls=UNKNOWN, total_tokens=UNKNOWN,
        )
        row = record.as_csv_row()
        check(
            "UNKNOWN metrics become blank CSV cells, never -1",
            row["root_steps"] == "" and row["total_tokens"] == "",
            f"got {row['root_steps']!r} / {row['total_tokens']!r}",
        )
        check(
            "an agent may return a plain dict instead of AgentOutcome",
            AgentOutcome.from_dict({"status": "done", "root_steps": 3}).root_steps == 3,
        )

        print("\nAll checks passed.\n")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
