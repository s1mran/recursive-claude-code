"""Writing the CSV and printing the summary tables.

Two deliberate statistical choices here, both worth understanding before you read
any conclusions off these tables:

MEDIAN, NOT MEAN, for time and cost
    Agent runs have a long right tail — one run retries a failed edit five times
    and takes 4x as long as its siblings. With N=5 a single outlier moves the
    mean more than it moves the truth. The median ignores it. (Pass rate is still
    a mean, because it is a proportion: the average of 0s and 1s IS the rate.)

TIES, NOT WINNERS, for small gaps
    With ~15 tasks and 5 repeats there are only 75 runs per agent, so a few
    percent difference is noise. Any gap under TIE_THRESHOLD is printed as a tie
    rather than a win, because the alternative — a confident arrow next to a
    meaningless difference — is the single easiest way to fool yourself with a
    benchmark this size.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

from bench.interface import UNKNOWN
from bench.runner import CSV_COLUMNS, RunRecord

# Relative gaps below this are reported as ties. 15% is a judgement call, chosen
# to be comfortably larger than the run-to-run spread we expect at N=5.
TIE_THRESHOLD = 0.15

# For pass rate, which is already a percentage, the tie band is in percentage
# points. At N=5 across ~15 tasks, one task flipping is worth ~7pp on its own.
PASS_RATE_TIE_POINTS = 10.0


def write_csv(records: list[RunRecord], path: Path) -> None:
    """One row per run. This file is the raw data; everything else is derived."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.as_csv_row())


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _median(values: list[int | float]) -> float | None:
    """Median of the known values, or None if nothing is known.

    UNKNOWN (-1) entries are dropped rather than treated as zero — see
    bench/interface.py for why the sentinel exists.
    """
    known = [v for v in values if v != UNKNOWN]
    return statistics.median(known) if known else None


@dataclass
class Aggregate:
    """Summary statistics for one bucket of runs (a task+agent, or an agent)."""

    label: str
    runs: int
    pass_rate: float  # percent, 0-100
    median_time: float | None
    median_root_steps: float | None
    median_llm_calls: float | None
    median_tokens: float | None
    # Runs that ended in something other than a clean `done`. Worth showing:
    # a great pass rate built on timeouts means the timeout is doing the work.
    non_done: int = 0


def summarise(label: str, records: list[RunRecord]) -> Aggregate:
    if not records:
        return Aggregate(label, 0, 0.0, None, None, None, None)
    successes = sum(1 for r in records if r.task_success)
    return Aggregate(
        label=label,
        runs=len(records),
        pass_rate=100.0 * successes / len(records),
        median_time=_median([r.time_sec for r in records]),
        median_root_steps=_median([r.root_steps for r in records]),
        median_llm_calls=_median([r.total_llm_calls for r in records]),
        median_tokens=_median([r.total_tokens for r in records]),
        non_done=sum(1 for r in records if r.agent_status != "done"),
    )


def _by(records: list[RunRecord], key) -> dict:
    buckets: dict = {}
    for record in records:
        buckets.setdefault(key(record), []).append(record)
    return buckets


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _num(value: float | None, width: int, decimals: int = 1) -> str:
    if value is None:
        return "?".rjust(width)
    if decimals == 0:
        return f"{value:,.0f}".rjust(width)
    return f"{value:,.{decimals}f}".rjust(width)


def _rule(char: str = "-", width: int = 96) -> str:
    return char * width


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------


def print_per_task_table(records: list[RunRecord], agent_names: list[str]) -> None:
    """Per task, per agent. This is where you look to see WHICH tasks differ."""
    print()
    print(_rule("="))
    print("  PER-TASK SUMMARY")
    print(_rule("="))
    header = (
        f"  {'task':<22} {'agent':<16} {'pass%':>6} {'time_s':>8} "
        f"{'steps':>7} {'calls':>7} {'tokens':>10}"
    )
    print(header)
    print(_rule())

    for task_name, task_records in _by(records, lambda r: r.task).items():
        for agent_name in agent_names:
            subset = [r for r in task_records if r.agent == agent_name]
            if not subset:
                continue
            agg = summarise(agent_name, subset)
            print(
                f"  {task_name:<22} {agent_name:<16} "
                f"{agg.pass_rate:>5.0f}% {_num(agg.median_time, 8)} "
                f"{_num(agg.median_root_steps, 7, 0)} {_num(agg.median_llm_calls, 7, 0)} "
                f"{_num(agg.median_tokens, 10, 0)}"
            )
        print(_rule())


def print_overall_table(records: list[RunRecord], agent_names: list[str]) -> list[Aggregate]:
    """One row per agent, across every task."""
    print()
    print(_rule("="))
    print("  OVERALL SUMMARY  (medians across all tasks and runs)")
    print(_rule("="))
    print(
        f"  {'agent':<16} {'runs':>5} {'pass%':>6} {'time_s':>8} "
        f"{'steps':>7} {'calls':>7} {'tokens':>10} {'not-done':>9}"
    )
    print(_rule())

    aggregates: list[Aggregate] = []
    for agent_name in agent_names:
        subset = [r for r in records if r.agent == agent_name]
        agg = summarise(agent_name, subset)
        aggregates.append(agg)
        print(
            f"  {agent_name:<16} {agg.runs:>5} {agg.pass_rate:>5.0f}% "
            f"{_num(agg.median_time, 8)} {_num(agg.median_root_steps, 7, 0)} "
            f"{_num(agg.median_llm_calls, 7, 0)} {_num(agg.median_tokens, 10, 0)} "
            f"{agg.non_done:>9}"
        )
    print(_rule())
    return aggregates


def _compare_lower_is_better(name: str, a_label: str, a: float | None,
                             b_label: str, b: float | None) -> str:
    """One line of the head-to-head, for a metric where less is better."""
    if a is None or b is None:
        return f"  {name:<24} not comparable (one agent did not report it)"
    if a == 0 and b == 0:
        return f"  {name:<24} both zero"

    larger, smaller = max(a, b), min(a, b)
    if smaller == 0:
        return f"  {name:<24} {a_label} {a:,.0f} vs {b_label} {b:,.0f}"

    ratio = larger / smaller
    gap = (larger - smaller) / larger  # fraction of the larger value

    if gap < TIE_THRESHOLD:
        verdict = f"TIE (within {TIE_THRESHOLD:.0%})"
    else:
        winner = a_label if a < b else b_label
        verdict = f"{winner} lower by {ratio:.2f}x"
    return f"  {name:<24} {a_label} {a:>10,.1f}   {b_label} {b:>10,.1f}   -> {verdict}"


def print_head_to_head(aggregates: list[Aggregate], n_tasks: int, repeats: int) -> None:
    """The direct comparison, plus the caveat that keeps it honest."""
    if len(aggregates) != 2:
        # The head-to-head format only makes sense for a pair. With one or three+
        # agents the overall table above is already the right view.
        return

    first, second = aggregates
    a_label, b_label = first.label, second.label

    print()
    print(_rule("="))
    print(f"  HEAD TO HEAD:  {a_label}  vs  {b_label}")
    print(_rule("="))

    # Accuracy first — a cost win means nothing if the agent does not do the task.
    delta = first.pass_rate - second.pass_rate
    if abs(delta) < PASS_RATE_TIE_POINTS:
        verdict = f"TIE (within {PASS_RATE_TIE_POINTS:.0f} points)"
    else:
        winner = a_label if delta > 0 else b_label
        verdict = f"{winner} higher by {abs(delta):.0f} points"
    print(
        f"  {'pass rate':<24} {a_label} {first.pass_rate:>9.0f}%   "
        f"{b_label} {second.pass_rate:>9.0f}%   -> {verdict}"
    )

    print(_compare_lower_is_better("wall-clock time (s)", a_label, first.median_time,
                                   b_label, second.median_time))
    print(_compare_lower_is_better("root steps", a_label, first.median_root_steps,
                                   b_label, second.median_root_steps))
    print(_compare_lower_is_better("total LLM calls", a_label, first.median_llm_calls,
                                   b_label, second.median_llm_calls))
    print(_compare_lower_is_better("total tokens", a_label, first.median_tokens,
                                   b_label, second.median_tokens))

    print(_rule())
    print("  How to read this")
    print(_rule())
    print(
        "  The RLM trade is visible in two columns at once. Expect the RLM agent to\n"
        "  show MORE total_llm_calls (it spends sub-agent calls to compress tool\n"
        "  output) while holding root_steps and total_tokens down (the root agent\n"
        "  never sees the raw text). If it loses on all three at once, the\n"
        "  compression is not paying for itself on these tasks."
    )
    n_runs = first.runs
    print(
        f"\n  Sample size: {n_tasks} task(s) x {repeats} run(s) = {n_runs} runs per agent.\n"
        f"  These numbers are DIRECTIONAL, not definitive. Gaps under "
        f"{TIE_THRESHOLD:.0%} (or {PASS_RATE_TIE_POINTS:.0f} points of pass rate) are\n"
        f"  reported as ties on purpose — at this sample size they are noise. To turn a\n"
        f"  tie into a real result, add tasks rather than repeats: task variety, not\n"
        f"  more samples of the same task, is what makes the comparison generalise."
    )
    print(_rule("="))


def print_failures(records: list[RunRecord], limit: int = 12) -> None:
    """Show what actually went wrong, so a bad number is debuggable."""
    failures = [r for r in records if not r.task_success]
    if not failures:
        return
    print()
    print(_rule("="))
    print(f"  FAILURES ({len(failures)} of {len(records)} runs)")
    print(_rule("="))
    for record in failures[:limit]:
        print(
            f"  {record.task:<22} {record.agent:<16} run {record.run_number} "
            f"[{record.agent_status}] tests {record.tests_passed}/{record.tests_total}"
        )
        if record.detail:
            print(f"      {record.detail[:160]}")
    if len(failures) > limit:
        print(f"  ... and {len(failures) - limit} more (see the CSV)")
    print(_rule("="))
