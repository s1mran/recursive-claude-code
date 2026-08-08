"""Finding and validating benchmark tasks.

A task is a directory under `tasks/`:

    tasks/02_flask_login/
      start/            the codebase the agent begins from (may be empty)
      instruction.txt   the plain-English task, exactly as the agent sees it
      tests/            a pytest suite that decides whether the task was done

`start/` may be empty for build-from-scratch tasks, but it must EXIST — an
absent `start/` is far more likely to be a mistake than a deliberate choice, and
silently treating it as empty would turn a typo into a run of mysterious zeros.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class TaskError(Exception):
    """A task directory is malformed."""


@dataclass(frozen=True)
class Task:
    """One benchmark task, already validated."""

    name: str  # directory name, used as the CSV key
    root: Path
    instruction: str

    @property
    def start_dir(self) -> Path:
        return self.root / "start"

    @property
    def tests_dir(self) -> Path:
        return self.root / "tests"

    def test_count_hint(self) -> int:
        """Rough count of test functions, for the pre-flight summary only.

        A cheap `def test_` grep rather than a real pytest collection: this is
        used to print "3 tasks, ~17 tests" before a run, and paying pytest
        startup for every task just to make that line exact is not worth it. The
        authoritative count comes from the junit XML after each run.
        """
        total = 0
        for path in sorted(self.tests_dir.rglob("test_*.py")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            total += text.count("def test_")
        return total


def load_task(directory: Path) -> Task:
    """Validate one task directory and read its instruction."""
    if not directory.is_dir():
        raise TaskError(f"{directory} is not a directory")

    instruction_file = directory / "instruction.txt"
    if not instruction_file.is_file():
        raise TaskError(f"{directory.name}: missing instruction.txt")
    instruction = instruction_file.read_text(encoding="utf-8").strip()
    if not instruction:
        raise TaskError(f"{directory.name}: instruction.txt is empty")

    if not (directory / "start").is_dir():
        raise TaskError(
            f"{directory.name}: missing start/ directory "
            f"(create it empty for a build-from-scratch task)"
        )

    tests_dir = directory / "tests"
    if not tests_dir.is_dir():
        raise TaskError(f"{directory.name}: missing tests/ directory")
    if not any(tests_dir.rglob("test_*.py")):
        raise TaskError(f"{directory.name}: tests/ contains no test_*.py files")

    return Task(name=directory.name, root=directory, instruction=instruction)


def discover_tasks(tasks_root: Path, only: list[str] | None = None) -> list[Task]:
    """Load every task under `tasks_root`, sorted by name.

    Sorting by directory name is why the examples are numbered `01_`, `02_`, ...
    — it keeps the CSV and the summary table in a stable, predictable order
    across runs, so two result files can be diffed directly.
    """
    if not tasks_root.is_dir():
        raise TaskError(f"no tasks directory at {tasks_root}")

    candidates = sorted(
        p for p in tasks_root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))
    )
    if not candidates:
        raise TaskError(f"{tasks_root} contains no task directories")

    if only:
        wanted = set(only)
        known = {p.name for p in candidates}
        unknown = wanted - known
        if unknown:
            raise TaskError(
                f"unknown task(s): {', '.join(sorted(unknown))}. "
                f"Available: {', '.join(sorted(known))}"
            )
        candidates = [p for p in candidates if p.name in wanted]

    # Validate all of them up front and report every problem at once, rather
    # than dying on the first bad task an hour into a paid benchmark run.
    tasks: list[Task] = []
    problems: list[str] = []
    for directory in candidates:
        try:
            tasks.append(load_task(directory))
        except TaskError as exc:
            problems.append(str(exc))
    if problems:
        raise TaskError("invalid task(s):\n  - " + "\n  - ".join(problems))
    return tasks
