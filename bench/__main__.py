"""Command-line entry point for the benchmark.

    python -m bench                          # all tasks, both agents, N=5
    python -m bench --repeats 3              # fewer runs while iterating
    python -m bench --tasks 01_reverse_string
    python -m bench --agents agent_rlm       # one agent only
    python -m bench --dry-run                # validate setup, spend nothing

Results go to `results/runs.csv` by default.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from bench import report
from bench.agents import AgentError, validate_agents
from bench.runner import DEFAULT_TIMEOUT_SECONDS, RunnerConfig, run_benchmark
from bench.tasks import TaskError, discover_tasks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Three delegation policies, one variable between them. Listing all three by
# default is deliberate: comparing eager against off alone cannot tell you
# whether the RLM's cost is inherent to delegation or an artefact of doing it
# automatically -- which is exactly the question the on-demand arm answers.
# Narrow with --agents when you want a cheaper run.
DEFAULT_AGENTS = ["agent_rlm", "agent_rlm_ondemand", "agent_baseline"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench",
        description="Compare agentic coding agents on speed, accuracy and cost.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m bench --dry-run\n"
            "  python -m bench --repeats 3 --tasks 01_reverse_string 02_flask_login\n"
            "  BENCH_VERBOSE=1 python -m bench --repeats 1 --keep-workdirs\n"
        ),
    )
    parser.add_argument(
        "--repeats", "-n", type=int, default=5,
        help="runs per (task, agent) pair (default: 5)",
    )
    parser.add_argument(
        "--tasks", nargs="+", metavar="NAME",
        help="only these task directories (default: all of them)",
    )
    parser.add_argument(
        "--agents", nargs="+", metavar="MODULE", default=DEFAULT_AGENTS,
        help=f"agent modules to benchmark (default: {' '.join(DEFAULT_AGENTS)})",
    )
    parser.add_argument(
        "--tasks-dir", default=str(PROJECT_ROOT / "tasks"),
        help="where the task folders live (default: ./tasks)",
    )
    parser.add_argument(
        "--out", default=str(PROJECT_ROOT / "results" / "runs.csv"),
        help="CSV path (default: ./results/runs.csv)",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS,
        help=f"per-run wall-clock limit in seconds (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--keep-workdirs", action="store_true",
        help="do not delete each run's temp directory (for debugging one failure)",
    )
    parser.add_argument(
        "--timestamp", action="store_true",
        help="append a timestamp to the CSV name so runs do not overwrite each other",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate tasks and agents, print the plan, then exit without calling the API",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Validate everything BEFORE spending money. A typo'd task name or a broken
    # agent import should cost a second, not an hour.
    try:
        tasks = discover_tasks(Path(args.tasks_dir), only=args.tasks)
    except TaskError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        validate_agents(args.agents)
    except AgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.repeats < 1:
        print("error: --repeats must be at least 1", file=sys.stderr)
        return 1

    total_runs = len(tasks) * len(args.agents) * args.repeats
    approx_tests = sum(task.test_count_hint() for task in tasks)

    print()
    print("=" * 96)
    print("  AGENT BENCHMARK")
    print("=" * 96)
    print(f"  tasks    {len(tasks)}  ({', '.join(t.name for t in tasks)})")
    print(f"  agents   {', '.join(args.agents)}")
    print(f"  repeats  {args.repeats}   ->  {total_runs} agent runs, ~{approx_tests} tests per pass")
    print(f"  timeout  {args.timeout}s per run")
    print("=" * 96)

    if args.dry_run:
        print("\n  --dry-run: tasks and agents are valid. Nothing was executed.\n")
        return 0

    out_path = Path(args.out)
    if args.timestamp:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = out_path.with_name(f"{out_path.stem}-{stamp}{out_path.suffix}")

    config = RunnerConfig(
        repeats=args.repeats,
        timeout_seconds=args.timeout,
        keep_workdirs=args.keep_workdirs,
        on_progress=print,
    )

    records = run_benchmark(tasks=tasks, agent_names=args.agents, config=config)

    # Write the CSV before printing tables: if formatting a summary somehow
    # explodes, the expensive raw data is already safely on disk.
    report.write_csv(records, out_path)

    report.print_per_task_table(records, args.agents)
    aggregates = report.print_overall_table(records, args.agents)
    report.print_failures(records)
    report.print_head_to_head(aggregates, n_tasks=len(tasks), repeats=args.repeats)

    print(f"\n  Per-run results written to: {out_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
