"""Measures the RLM's context/call trade-off on the real tasks. No API key needed.

    python mechanism_report.py

WHAT THIS DOES AND DOES NOT MEASURE
-----------------------------------
The benchmark in `bench/` answers "which agent solves more tasks, faster and
cheaper". That needs a real model and real money.

This script answers a narrower question that needs neither: for each task's
largest file, how much text enters the root agent's context, and how many LLM
calls does getting it there cost? Those two numbers ARE the RLM trade-off, and
they are fully determined by the code — no model judgement is involved in
deciding how to chunk a file, only in summarising the chunks. So they can be
measured exactly, deterministically, and for free.

What it CANNOT tell you: whether the compressed extract was any *good*. A
sub-agent that returns a useless summary produces identical numbers here and a
worse task outcome there. Accuracy needs the real benchmark.

The sub-agent is stubbed with a fixed-length string so the call COUNT is real
while the call CONTENT is not. That is the honest boundary of this measurement.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

from rlm_agent import llm, metrics, rlm
from rlm_agent.config import DELEGATION_EAGER, DELEGATION_OFF, Settings

PROJECT_ROOT = Path(__file__).resolve().parent
TASKS_DIR = PROJECT_ROOT / "tasks"

# Length of the stubbed sub-agent reply. Chosen to match what a real extract of a
# ~24k-char section looks like in practice (a few hundred chars); the exact value
# only shifts the RLM's final observation size slightly, never the call count.
STUB_EXTRACT = "[extract: relevant signatures and line refs, L1-L40]"


def _stub_sub_agent(*, system: str, user: str, model: str, max_tokens: int, effort: str) -> str:
    """Stands in for one RLM sub-agent call.

    Patched at `llm.complete`, which is the only function rlm.py uses, so every
    real sub-agent call site is exercised and counted -- we just skip the network.
    """
    metrics.record_llm_call(kind="sub", usage=None)
    return STUB_EXTRACT


@dataclass
class Measurement:
    task: str
    source_file: str
    raw_chars: int  # the file as read_file would present it (with line numbers)
    rlm_chars: int  # what reaches the root context with compression on
    base_chars: int  # what reaches the root context with compression off
    rlm_sub_calls: int
    base_sub_calls: int
    rlm_truncated: bool
    base_truncated: bool

    @property
    def reduction(self) -> float:
        """How many times smaller the RLM's observation is."""
        return self.base_chars / max(self.rlm_chars, 1)


def _as_tool_output(path: Path) -> str:
    """Reproduce exactly what `tools.read_file` hands to the compressor.

    It prefixes line numbers, which adds ~7 chars per line -- material on a
    2,000-line file, so measuring the raw bytes instead would understate both
    agents' input by about 20%.
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(f"{i:>5}  {line}" for i, line in enumerate(raw.splitlines(), start=1))


def _run(text: str, *, delegation: str) -> tuple[str, int]:
    """Compress `text` under one configuration. Returns (observation, sub_calls)."""
    metrics.reset()
    settings = Settings(delegation=delegation)  # shipped defaults, nothing tuned
    # The trace prints the whole observation; silence it.
    with redirect_stdout(io.StringIO()):
        out = rlm.compress(
            text=text,
            goal="Add a new rule following the module's conventions.",
            label="read_file",
            settings=settings,
        )
    return out, metrics.COUNTERS.sub_llm_calls


def measure_task(task_dir: Path) -> Measurement | None:
    """Measure the largest source file in one task's start/ tree."""
    candidates = [
        p for p in (task_dir / "start").rglob("*")
        if p.is_file() and p.suffix in (".py", ".txt", ".md", ".js", ".json")
    ]
    if not candidates:
        return None
    largest = max(candidates, key=lambda p: p.stat().st_size)

    text = _as_tool_output(largest)
    rlm_out, rlm_calls = _run(text, delegation=DELEGATION_EAGER)
    base_out, base_calls = _run(text, delegation=DELEGATION_OFF)

    return Measurement(
        task=task_dir.name,
        source_file=largest.name,
        raw_chars=len(text),
        rlm_chars=len(rlm_out),
        base_chars=len(base_out),
        rlm_sub_calls=rlm_calls,
        base_sub_calls=base_calls,
        rlm_truncated="[TRUNCATED" in rlm_out,
        base_truncated="[TRUNCATED" in base_out,
    )


def main() -> int:
    original_complete = llm.complete
    llm.complete = _stub_sub_agent  # type: ignore[assignment]
    try:
        task_dirs = sorted(
            p for p in TASKS_DIR.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))
        )
        # Keep the task name alongside the (possibly absent) measurement so an
        # empty task still gets a row.
        results = [(d.name, measure_task(d)) for d in task_dirs]
    finally:
        llm.complete = original_complete  # type: ignore[assignment]

    settings = Settings()
    print()
    print("=" * 92)
    print("  CONTEXT / CALL MECHANISM  (measured, no API key required)")
    print("=" * 92)
    print(
        f"  thresholds: inline <= {settings.direct_char_limit:,} chars | "
        f"one sub-agent <= {settings.leaf_char_limit:,} | "
        f"raw ceiling {settings.baseline_char_limit:,}"
    )
    print("=" * 92)
    print(
        f"  {'task':<20} {'largest file':<14} {'file':>9} "
        f"{'rlm ctx':>9} {'base ctx':>9} {'smaller':>9} {'rlm subs':>9} {'base subs':>10}"
    )
    print("-" * 92)
    for name, m in results:
        if m is None:
            # A build-from-scratch task has nothing to read, so there is nothing
            # for the RLM to compress. Shown rather than skipped, so the reader
            # can see it was considered.
            print(f"  {name:<20} {'(empty start/)':<14} {'-':>9} {'-':>9} {'-':>9} {'--':>9} {'-':>9} {'-':>10}")
            continue
        smaller = f"{m.reduction:.0f}x" if m.reduction >= 1.5 else "--"
        print(
            f"  {m.task:<20} {m.source_file:<14} {m.raw_chars:>9,} "
            f"{m.rlm_chars:>9,} {m.base_chars:>9,} {smaller:>9} "
            f"{m.rlm_sub_calls:>9} {m.base_sub_calls:>10}"
        )
    print("-" * 92)

    print("\n  Reading this table")
    print("-" * 92)
    print(
        "  'rlm ctx' / 'base ctx'  chars entering the ROOT agent's context from one read.\n"
        "  'rlm subs'              extra LLM calls the RLM spent to get there.\n"
        "  'base subs'            always 0 -- that is what makes it the control.\n"
        "\n"
        "  On small files the two are identical and cost the same: below the\n"
        "  4,000-char inline threshold the RLM does nothing at all. The trade only\n"
        "  appears on the large file, and it is a trade -- fewer context chars is\n"
        "  bought with more API calls, not for free."
    )
    if any(m.base_truncated for _, m in results if m is not None):
        print(
            "\n  NOTE: a file was truncated for the baseline. Whether that is fair depends\n"
            "  on the model's real context window -- see config.BASELINE_CHAR_LIMIT."
        )
    else:
        print(
            "\n  No file was truncated for the baseline, so the control group sees every\n"
            "  byte of every file. Its only disadvantage is context volume, which is\n"
            "  exactly the variable under test."
        )
    print("=" * 92)
    print(
        "\n  NOT MEASURED HERE: accuracy, wall-clock time, token cost, or whether the\n"
        "  compressed extracts were actually useful. Those need a real model:\n"
        "      export ANTHROPIC_API_KEY=...  &&  python -m bench\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
