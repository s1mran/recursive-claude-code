"""The benchmark loop: for each task, for each agent, N times.

    for task in tasks:
        for agent in agents:
            for run in 1..N:
                1. fresh copy of task/start  -> working_dir
                2. run the agent in a subprocess, with a timeout
                3. copy task/tests in, run pytest, score it
                4. append one RunRecord

Nothing here talks to the model directly; that all happens inside the agent
subprocess. This module's job is isolation and bookkeeping.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from bench import testrunner
from bench.interface import UNKNOWN, AgentOutcome, STATUS_CRASHED, STATUS_TIMEOUT
from bench.tasks import Task

# How long one agent gets before it is killed. Generous by default: a
# large-context task with recursive sub-agents legitimately takes minutes, and a
# timeout that fires on slow-but-working runs would quietly bias the comparison
# toward whichever agent makes fewer API calls.
DEFAULT_TIMEOUT_SECONDS = 900

# Grace period between SIGTERM and SIGKILL, so the child can flush its counters.
KILL_GRACE_SECONDS = 5


@dataclass
class RunRecord:
    """One row of the results CSV."""

    task: str
    agent: str
    run_number: int
    task_success: bool
    tests_passed: int
    tests_total: int
    time_sec: float
    root_steps: int
    total_llm_calls: int
    total_tokens: int
    # Not in the requested column set, but kept because they are what you read
    # when a number looks wrong.
    agent_status: str = ""
    detail: str = ""

    def as_csv_row(self) -> dict:
        """Flatten for csv.DictWriter.

        UNKNOWN becomes an empty cell rather than -1: a spreadsheet averaging a
        column of -1s produces a confidently wrong answer, whereas a blank is
        skipped by every tool that matters.
        """

        def num(value: int) -> object:
            return "" if value == UNKNOWN else value

        return {
            "task": self.task,
            "agent": self.agent,
            "run_number": self.run_number,
            "task_success": int(self.task_success),
            "tests_passed": self.tests_passed,
            "tests_total": self.tests_total,
            "time_sec": round(self.time_sec, 2),
            "root_steps": num(self.root_steps),
            "total_llm_calls": num(self.total_llm_calls),
            "total_tokens": num(self.total_tokens),
            "agent_status": self.agent_status,
            "detail": self.detail[:300],
        }


CSV_COLUMNS = [
    "task",
    "agent",
    "run_number",
    "task_success",
    "tests_passed",
    "tests_total",
    "time_sec",
    "root_steps",
    "total_llm_calls",
    "total_tokens",
    "agent_status",
    "detail",
]


@dataclass
class RunnerConfig:
    repeats: int = 5
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    keep_workdirs: bool = False
    on_progress: object = None  # optional callable(str) for live output


def _fresh_working_dir(task: Task) -> Path:
    """Copy `start/` into a brand-new temp directory.

    A fresh directory per run is the single most important isolation rule in the
    harness. Reusing one would let run 1's finished code make run 2 look
    instant, and the two agents would contaminate each other outright.
    """
    working_dir = Path(tempfile.mkdtemp(prefix=f"bench-{task.name}-"))
    # dirs_exist_ok because mkdtemp already created the destination.
    shutil.copytree(task.start_dir, working_dir, dirs_exist_ok=True)
    return working_dir


def _run_agent_subprocess(
    *, agent_name: str, working_dir: Path, instruction: str, timeout: int
) -> tuple[AgentOutcome, float]:
    """Run one agent under a wall-clock timeout. Returns (outcome, seconds)."""
    scratch = Path(tempfile.mkdtemp(prefix="bench-io-"))
    instruction_file = scratch / "instruction.txt"
    result_file = scratch / "result.json"
    instruction_file.write_text(instruction, encoding="utf-8")

    command = [
        sys.executable,
        "-m",
        "bench.child",
        "--agent",
        agent_name,
        "--working-dir",
        str(working_dir),
        "--instruction-file",
        str(instruction_file),
        "--result-file",
        str(result_file),
    ]

    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parent.parent,  # project root, so imports work
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # New session => the child is a process-group leader, so killpg below
            # reaches any shell commands the agent itself spawned. Without this a
            # timed-out agent can leave a `pytest` or a dev server running.
            start_new_session=True,
        )
    except OSError as exc:
        shutil.rmtree(scratch, ignore_errors=True)
        return AgentOutcome(status=STATUS_CRASHED, detail=f"could not start: {exc}"), 0.0

    timed_out = False
    stderr = ""
    try:
        _, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        # SIGTERM first: the child has a handler that flushes its counters, so a
        # timed-out run still reports the tokens it actually spent.
        _kill_group(proc, signal.SIGTERM)
        try:
            _, stderr = proc.communicate(timeout=KILL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            _kill_group(proc, signal.SIGKILL)
            try:
                _, stderr = proc.communicate(timeout=KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                stderr = "child did not die after SIGKILL"
    elapsed = time.monotonic() - started

    try:
        if result_file.exists():
            import json

            outcome = AgentOutcome.from_dict(json.loads(result_file.read_text()))
            if timed_out:
                # The child's own handler may have written "timeout" already;
                # make sure it says so either way.
                outcome.status = STATUS_TIMEOUT
                outcome.detail = outcome.detail or f"exceeded {timeout}s"
        else:
            tail = " | ".join((stderr or "").strip().splitlines()[-4:])
            status = STATUS_TIMEOUT if timed_out else STATUS_CRASHED
            outcome = AgentOutcome(
                status=status,
                detail=(f"exceeded {timeout}s. " if timed_out else "") + tail,
            )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    return outcome, elapsed


def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    """Signal the child's whole process group, tolerating an already-dead child."""
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except (ProcessLookupError, PermissionError):
        pass


def run_one(
    *, task: Task, agent_name: str, run_number: int, config: RunnerConfig
) -> RunRecord:
    """Execute a single (task, agent, run) triple end to end."""
    working_dir = _fresh_working_dir(task)
    try:
        outcome, elapsed = _run_agent_subprocess(
            agent_name=agent_name,
            working_dir=working_dir,
            instruction=task.instruction,
            timeout=config.timeout_seconds,
        )

        # The tests run even when the agent crashed or timed out. Partial credit
        # is real information: an agent that timed out after writing correct code
        # is a different failure from one that timed out having written nothing.
        report = testrunner.run_tests(working_dir=working_dir, tests_dir=task.tests_dir)

        return RunRecord(
            task=task.name,
            agent=agent_name,
            run_number=run_number,
            task_success=report.success,
            tests_passed=report.passed,
            tests_total=report.total,
            time_sec=elapsed,
            root_steps=outcome.root_steps,
            total_llm_calls=outcome.total_llm_calls,
            total_tokens=outcome.total_tokens,
            agent_status=outcome.status,
            detail=outcome.detail or report.detail,
        )
    finally:
        if config.keep_workdirs:
            print(f"    kept working dir: {working_dir}")
        else:
            shutil.rmtree(working_dir, ignore_errors=True)


def run_benchmark(
    *, tasks: list[Task], agent_names: list[str], config: RunnerConfig
) -> list[RunRecord]:
    """Run the full matrix and return every record.

    Ordering is task -> agent -> repeat. Running both agents on a task before
    moving on means that if you stop the benchmark early, or an API outage hits
    halfway through, you have complete paired data for the tasks that finished
    rather than every run of one agent and none of the other.
    """
    records: list[RunRecord] = []
    log = config.on_progress if callable(config.on_progress) else (lambda _msg: None)

    total_runs = len(tasks) * len(agent_names) * config.repeats
    done = 0

    for task in tasks:
        log(f"\n=== task: {task.name} ===")
        for agent_name in agent_names:
            for run_number in range(1, config.repeats + 1):
                done += 1
                log(f"  [{done}/{total_runs}] {agent_name} run {run_number}/{config.repeats} ...")
                record = run_one(
                    task=task, agent_name=agent_name, run_number=run_number, config=config
                )
                records.append(record)

                verdict = "PASS" if record.task_success else "FAIL"
                extra = "" if record.agent_status == "done" else f" ({record.agent_status})"
                log(
                    f"      {verdict}{extra}  tests {record.tests_passed}/{record.tests_total}"
                    f"  {record.time_sec:.1f}s"
                    f"  steps={_fmt(record.root_steps)}"
                    f"  calls={_fmt(record.total_llm_calls)}"
                    f"  tokens={_fmt(record.total_tokens)}"
                )
    return records


def _fmt(value: int) -> str:
    return "?" if value == UNKNOWN else f"{value:,}"
