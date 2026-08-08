"""Scoring a finished working directory by running the task's pytest suite.

WHY THE TESTS ARRIVE LATE
-------------------------
The tests are copied into the working directory only AFTER the agent has stopped.
If they were present during the run, an agent could read them and write code
shaped to the assertions, or edit the assertions outright. Either would score
well without solving the task. Copying late means every agent is judged on the
instruction alone.

WHY JUNIT XML
-------------
We need exact pass/fail counts, and scraping pytest's terminal summary is
fragile — the wording has changed across releases. `--junitxml` is built into
pytest core (no plugin to install) and gives a stable, machine-readable count.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

# A test suite should be quick. If it hangs, something the agent wrote is
# blocking (a `while True`, an `input()`, a server that never returns), and that
# is a failed task rather than a reason to stall the whole benchmark.
PYTEST_TIMEOUT_SECONDS = 180


@dataclass
class TestReport:
    """The outcome of one pytest run."""

    passed: int
    total: int
    success: bool  # every test passed AND at least one test ran
    detail: str = ""

    @property
    def summary(self) -> str:
        return f"{self.passed}/{self.total}"


def _parse_junit(xml_path: Path) -> TestReport:
    """Turn pytest's junit XML into pass/total counts.

    The XML reports totals plus the number that went wrong, so passed is derived
    by subtraction. Skipped tests are excluded from the denominator: a skipped
    test asserts nothing, so counting it as a pass would inflate the score and
    counting it as a failure would punish an agent for something it did not do.
    """
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        return TestReport(0, 0, False, f"could not parse junit xml: {exc}")

    # pytest writes <testsuites><testsuite .../></testsuites>; older layouts put
    # <testsuite> at the root. Handle both.
    suites = root.findall("testsuite") or ([root] if root.tag == "testsuite" else [])

    tests = errors = failures = skipped = 0
    for suite in suites:
        tests += int(suite.get("tests", 0))
        errors += int(suite.get("errors", 0))
        failures += int(suite.get("failures", 0))
        skipped += int(suite.get("skipped", 0))

    total = tests - skipped
    passed = total - failures - errors
    passed = max(0, passed)
    return TestReport(
        passed=passed,
        total=total,
        # `total > 0` guards the sneakiest false positive in a harness like this:
        # a collection error yields 0 tests and 0 failures, which would otherwise
        # read as a perfect score.
        success=(total > 0 and passed == total),
        detail="" if total > 0 else "no tests ran (collection error?)",
    )


def run_tests(*, working_dir: Path, tests_dir: Path) -> TestReport:
    """Copy the task's tests into `working_dir` and run them.

    Returns a TestReport. A crash, a timeout, or a collection error all come back
    as `success=False` rather than raising, because from the benchmark's point of
    view they are simply a task that was not completed.
    """
    destination = working_dir / "tests"
    if destination.exists():
        # The agent created its own `tests/`. The task's suite is authoritative,
        # so it wins — but the agent's tests are kept alongside under a different
        # name, since deleting the agent's work would hide what it actually did.
        shutil.move(str(destination), str(working_dir / "_agent_tests"))
    shutil.copytree(tests_dir, destination)

    xml_dir = Path(tempfile.mkdtemp(prefix="bench-junit-"))
    xml_path = xml_dir / "report.xml"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(destination),
                "-q",
                # Keep the agent's workspace clean and avoid one run's cache
                # influencing the next.
                "-p",
                "no:cacheprovider",
                f"--junitxml={xml_path}",
            ],
            cwd=working_dir,
            capture_output=True,
            text=True,
            timeout=PYTEST_TIMEOUT_SECONDS,
            # cwd is not automatically importable under `python -m pytest`, so
            # the tests could not `import app` without this.
            env=_test_env(working_dir),
        )
    except subprocess.TimeoutExpired:
        return TestReport(0, 0, False, f"pytest timed out after {PYTEST_TIMEOUT_SECONDS}s")
    finally:
        pass

    try:
        if not xml_path.exists():
            # pytest died before writing a report — usually an import error in
            # the agent's code. Its stderr is the most useful thing we have.
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
            return TestReport(0, 0, False, "pytest produced no report: " + " | ".join(tail))
        report = _parse_junit(xml_path)
        if not report.success and not report.detail:
            tail = (proc.stdout or "").strip().splitlines()[-3:]
            report = TestReport(report.passed, report.total, report.success, " | ".join(tail))
        return report
    finally:
        shutil.rmtree(xml_dir, ignore_errors=True)


def _test_env(working_dir: Path) -> dict:
    import os

    env = dict(os.environ)
    # Put the working directory first so `import app` finds the agent's file.
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(working_dir) + (os.pathsep + existing if existing else "")
    # Tests must never reach the network or spend money.
    env.pop("ANTHROPIC_API_KEY", None)
    return env
