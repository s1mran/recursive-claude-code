"""The tools the root agent can invoke, plus the sandbox that keeps them honest.

Every tool returns a plain string — the "observation" that gets appended to the
root agent's conversation. Two of them (`read_file`, `search_code`) and one
bonus (`run_command`) route their output through the RLM compressor first, so
a 5,000-line file never lands in the root context verbatim.

SAFETY: every path is resolved and checked against the project root before any
filesystem call happens. A path that escapes the root (via `..`, an absolute
path, or a symlink) is rejected, not clamped.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from . import rlm, trace
from .config import (
    BINARY_EXTENSIONS,
    COMMAND_TIMEOUT_SECONDS,
    IGNORED_DIRS,
    MAX_FILE_BYTES,
    Settings,
)


class ToolError(Exception):
    """A tool failed in a way the agent can see and recover from."""


# ---------------------------------------------------------------------------
# The sandbox
# ---------------------------------------------------------------------------


class Workspace:
    """A project directory the agent is allowed to touch — and nothing else."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ToolError(f"project directory does not exist: {self.root}")

    def resolve(self, relative: str, *, must_exist: bool = False) -> Path:
        """Turn an agent-supplied path into a real path inside the sandbox.

        `.resolve()` follows symlinks, so a symlink pointing outside the project
        is caught here too, not just literal `../..` traversal.
        """
        if relative in ("", ".", "./"):
            candidate = self.root
        else:
            candidate = (self.root / relative).expanduser()

        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise ToolError(f"cannot resolve path {relative!r}: {exc}") from exc

        if resolved != self.root and self.root not in resolved.parents:
            raise ToolError(
                f"refusing to touch {relative!r}: it resolves outside the project "
                f"directory ({self.root})"
            )
        if must_exist and not resolved.exists():
            raise ToolError(f"no such file or directory: {relative}")
        return resolved

    def rel(self, path: Path) -> str:
        """Display paths relative to the root so the agent never sees absolutes."""
        try:
            return str(path.relative_to(self.root)) or "."
        except ValueError:  # pragma: no cover - resolve() already guarantees this
            return str(path)


def _is_probably_binary(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            return b"\0" in fh.read(4096)
    except OSError:
        return False


def _walk(workspace: Workspace, start: Path):
    """Yield every text-ish file under `start`, skipping ignored directories."""
    for dirpath, dirnames, filenames in os.walk(start):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if not _is_probably_binary(path):
                yield path


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def list_dir(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Show the contents of one directory (not recursive — the agent can drill in)."""
    target = workspace.resolve(args.get("path") or ".", must_exist=True)
    if target.is_file():
        return f"{workspace.rel(target)} is a file ({target.stat().st_size:,} bytes)"

    entries = []
    for child in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name)):
        if child.name in IGNORED_DIRS:
            continue
        if child.is_dir():
            entries.append(f"{child.name}/")
        else:
            entries.append(f"{child.name}  ({child.stat().st_size:,} bytes)")

    if not entries:
        return f"{workspace.rel(target)}/ is empty"
    return f"{workspace.rel(target)}/ contains {len(entries)} entries:\n" + "\n".join(entries)


def read_file(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Read a file — through the RLM, so large files never flood the root context."""
    path = workspace.resolve(args.get("path", ""), must_exist=True)
    if path.is_dir():
        raise ToolError(f"{workspace.rel(path)} is a directory; use list_dir")
    if _is_probably_binary(path):
        raise ToolError(f"{workspace.rel(path)} looks like a binary file; refusing to read it")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ToolError(f"{workspace.rel(path)} is {size:,} bytes, over the {MAX_FILE_BYTES:,} limit")

    raw = path.read_text(encoding="utf-8", errors="replace")
    # Line numbers let sub-agents cite exact ranges (`L42-L58`) in their
    # extracts, which is what makes a compressed read still actionable.
    numbered = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(raw.splitlines(), start=1))
    body = numbered or "(empty file)"

    header = f"{workspace.rel(path)} ({len(raw.splitlines())} lines, {size:,} bytes)\n"
    # >>> RLM entry point #1 <<<
    return header + rlm.compress(
        text=body,
        goal=goal,
        label=f"read_file {workspace.rel(path)}",
        settings=settings,
    )


def read_lines(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Return an EXACT slice of a file. No sub-agent, no summary, no LLM call.

    This is the `context[1000:2000]` of the reference implementation, and it
    exists because a coding agent has a requirement a summariser cannot meet:
    `edit_file` matches `old_text` character-for-character. A condensed extract
    that says "L42-L58 defines the handler" is useless for that -- the agent
    needs the 17 literal lines. So it asks for them, exactly, for free.

    The slice is bounded, which is what makes it safe to be exact: a request for
    10,000 lines is clamped rather than allowed to flood the context.
    """
    path = workspace.resolve(args.get("path", ""), must_exist=True)
    if path.is_dir():
        raise ToolError(f"{workspace.rel(path)} is a directory; use list_dir")
    if _is_probably_binary(path):
        raise ToolError(f"{workspace.rel(path)} looks like a binary file")

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)

    # 1-based and inclusive, matching the `L42-L58` convention the sub-agents
    # emit and the way every editor numbers lines.
    try:
        start = int(args.get("start_line") or 1)
        end = int(args.get("end_line") or total)
    except (TypeError, ValueError):
        raise ToolError("start_line and end_line must be integers") from None

    if start < 1:
        start = 1
    if end > total:
        end = total
    if start > end:
        raise ToolError(f"start_line ({start}) is after end_line ({end})")
    if start > total:
        raise ToolError(f"{workspace.rel(path)} has only {total} lines; start_line {start} is past the end")

    selected = lines[start - 1 : end]
    body = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(selected, start=start))

    note = ""
    if len(body) > settings.exact_output_char_limit:
        body = body[: settings.exact_output_char_limit]
        note = (
            f"\n[TRUNCATED at {settings.exact_output_char_limit:,} chars. "
            f"Request a narrower line range to see the rest.]"
        )

    header = (
        f"{workspace.rel(path)} lines {start}-{end} of {total} "
        f"(exact text, not condensed)\n"
    )
    return header + body + note


def search_code(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """grep-style search across the project — also RLM-wrapped.

    Searching a large repo for a common word can produce thousands of hits.
    Those hits are exactly the kind of bulky, mostly-irrelevant text that the
    RLM exists to keep out of the root context.
    """
    query = (args.get("query") or "").strip()
    if not query:
        raise ToolError("search_code needs a non-empty query")

    try:
        pattern = re.compile(query, re.IGNORECASE)
    except re.error:
        # Not a valid regex? Treat it as a literal string — the agent probably
        # meant a plain substring search.
        pattern = re.compile(re.escape(query), re.IGNORECASE)

    start = workspace.resolve(args.get("path") or ".", must_exist=True)
    hits: list[str] = []
    files_with_hits = 0

    for path in _walk(workspace, start if start.is_dir() else start.parent):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        matched = False
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                matched = True
                hits.append(f"{workspace.rel(path)}:{lineno}: {line.strip()[:300]}")
        if matched:
            files_with_hits += 1

    if not hits:
        return f"No matches for {query!r} under {workspace.rel(start)}/"

    header = f"{len(hits)} match(es) for {query!r} across {files_with_hits} file(s):\n"
    # >>> RLM entry point #2 <<<
    return header + rlm.compress(
        text="\n".join(hits),
        goal=goal,
        label=f"search_code {query!r}",
        settings=settings,
    )


def write_file(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Create or overwrite a file. Parent directories are created as needed."""
    rel = args.get("path", "")
    if not rel:
        raise ToolError("write_file needs a path")
    path = workspace.resolve(rel)
    if path.is_dir():
        raise ToolError(f"{rel} is a directory")

    content = args.get("content", "")
    existed = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

    verb = "Overwrote" if existed else "Created"
    return f"{verb} {workspace.rel(path)} ({len(content.splitlines())} lines, {len(content):,} bytes)"


def edit_file(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Replace one exact snippet with another.

    `old_text` must appear EXACTLY ONCE. Zero matches means the agent's mental
    model of the file is stale; multiple matches means the edit is ambiguous.
    Both are errors the agent can see and correct by re-reading the file — much
    safer than silently editing the wrong occurrence.
    """
    path = workspace.resolve(args.get("path", ""), must_exist=True)
    if path.is_dir():
        raise ToolError(f"{workspace.rel(path)} is a directory")

    old_text = args.get("old_text", "")
    new_text = args.get("new_text", "")
    if not old_text:
        raise ToolError("edit_file needs old_text (use write_file to create a whole file)")

    content = path.read_text(encoding="utf-8", errors="replace")
    count = content.count(old_text)
    if count == 0:
        raise ToolError(
            f"old_text was not found in {workspace.rel(path)}. Re-read the file and "
            f"copy the exact text (including indentation) you want to replace."
        )
    if count > 1:
        raise ToolError(
            f"old_text appears {count} times in {workspace.rel(path)}; it must be unique. "
            f"Include more surrounding context to disambiguate."
        )

    path.write_text(content.replace(old_text, new_text), encoding="utf-8")
    return (
        f"Edited {workspace.rel(path)}: replaced {len(old_text.splitlines())} line(s) "
        f"with {len(new_text.splitlines())} line(s)"
    )


def run_command(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Run a shell command with the project directory as cwd.

    The command runs as the current user with no further sandboxing, which is
    why `--no-commands` exists. The RLM wraps the output because build and test
    logs are often enormous and mostly noise.
    """
    if not settings.allow_commands:
        raise ToolError("shell commands are disabled (--no-commands)")
    command = (args.get("command") or "").strip()
    if not command:
        raise ToolError("run_command needs a command")

    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=workspace.root,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(f"command timed out after {COMMAND_TIMEOUT_SECONDS}s: {command}") from None

    output = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
    output = output.strip() or "(no output)"
    header = f"$ {command}\nexit code: {proc.returncode}\n"
    # >>> RLM entry point #3 (bonus): build/test logs get compressed too <<<
    return header + rlm.compress(
        text=output,
        goal=goal,
        label=f"run_command {command[:40]!r}",
        settings=settings,
    )


def delegate(workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Hand a file to sub-agents with a specific question. The agent's own choice.

    This is `llm_query(query, sub_context)` from the reference implementation.
    Everything else in this module is exact and free; this is the one tool that
    deliberately spends sub-agent calls, and the agent only reaches for it when
    it wants comprehension rather than retrieval -- "which rules touch discounts"
    rather than "give me lines 40-60".
    """
    if not settings.can_delegate_on_demand:
        raise ToolError(
            "delegate is not available in this configuration; read the file "
            "directly with read_file or read_lines"
        )
    question = (args.get("query") or "").strip()
    if not question:
        raise ToolError("delegate needs a query: the specific question to answer")

    path = workspace.resolve(args.get("path", ""), must_exist=True)
    if path.is_dir():
        raise ToolError(f"{workspace.rel(path)} is a directory; delegate works on one file")
    if _is_probably_binary(path):
        raise ToolError(f"{workspace.rel(path)} looks like a binary file")

    raw = path.read_text(encoding="utf-8", errors="replace")
    numbered = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(raw.splitlines(), start=1))

    header = f"Sub-agent answer for {workspace.rel(path)} — question: {question}\n"
    return header + rlm.delegate(
        text=numbered or "(empty file)",
        question=question,
        label=f"delegate {workspace.rel(path)}",
        settings=settings,
    )


# Dispatch table used by agent.py. `done` is handled by the loop itself, since
# it controls termination rather than producing an observation.
TOOLS = {
    "list_dir": list_dir,
    "read_file": read_file,
    "read_lines": read_lines,
    "search_code": search_code,
    "write_file": write_file,
    "edit_file": edit_file,
    "run_command": run_command,
    "delegate": delegate,
}


def available_tools(settings: Settings) -> list[str]:
    """Which tools this configuration exposes to the agent.

    `delegate` only exists under the on-demand policy. Advertising a tool that
    would always error is worse than not advertising it: the agent burns a step
    discovering the refusal.
    """
    names = [name for name in TOOLS if name != "delegate"]
    if settings.can_delegate_on_demand:
        names.append("delegate")
    return names


def describe_args(tool: str, args: dict) -> str:
    """A one-line, log-friendly rendering of the arguments for the TRACE."""
    if tool in ("list_dir", "read_file"):
        return args.get("path", "")
    if tool == "search_code":
        return repr(args.get("query", ""))
    if tool == "write_file":
        return f"{args.get('path', '')} ({len(args.get('content', '')):,} chars)"
    if tool == "edit_file":
        first = (args.get("old_text", "").splitlines() or [""])[0]
        return f"{args.get('path', '')}  replacing: {first[:60]!r}"
    if tool == "run_command":
        return args.get("command", "")
    return ""


def call(tool: str, workspace: Workspace, args: dict, goal: str, settings: Settings) -> str:
    """Execute a tool, converting failures into observations the agent can read."""
    fn = TOOLS.get(tool)
    if fn is None:
        return f"ERROR: unknown tool {tool!r}. Valid tools: {', '.join(sorted(TOOLS))}, done"
    try:
        return fn(workspace, args, goal, settings)
    except ToolError as exc:
        trace.error(str(exc))
        return f"ERROR: {exc}"
    except Exception as exc:  # noqa: BLE001 - a crash here should not kill the run
        trace.error(f"{type(exc).__name__}: {exc}")
        return f"ERROR: {type(exc).__name__}: {exc}"
