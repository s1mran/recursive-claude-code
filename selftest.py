"""Offline self-test: exercises the sandbox, the tools, and the RLM recursion
without spending a single API call.

It works by monkey-patching `llm.complete` with a fake sub-agent that just
reports what it was given. That is enough to prove the recursion structure is
right — how many sub-agents get spawned, at what depth, and that the result
flows back up.

    python selftest.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from rlm_agent import llm, rlm, tools
from rlm_agent.config import Settings

CALLS: list[tuple[str, int]] = []  # (label-ish, chars given to the sub-agent)


def fake_complete(*, system: str, user: str, model: str, max_tokens: int, effort: str) -> str:
    """Stand-in for a real sub-agent call."""
    body = user.split("--- BEGIN", 1)[1]
    CALLS.append(("merge" if "extracts" in body[:20].lower() else "extract", len(user)))
    return f"[extract of {len(user)} chars]"


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  -- {detail}" if detail and not condition else ""))
    if not condition:
        raise SystemExit(1)


def main() -> None:
    llm.complete = fake_complete  # type: ignore[assignment]
    root = Path(tempfile.mkdtemp(prefix="rlm-selftest-"))
    try:
        settings = Settings(direct_char_limit=200, leaf_char_limit=1_000, max_rlm_depth=2)
        ws = tools.Workspace(root)

        print("\n1. Sandbox")
        (root / "app.py").write_text("print('hi')\n")
        (root / "pkg").mkdir()
        (root / "pkg" / "util.py").write_text("def helper():\n    return 42\n")

        check("resolves an in-project path", ws.resolve("pkg/util.py").exists())
        for escape in ("../evil.txt", "/etc/passwd", "pkg/../../outside"):
            try:
                ws.resolve(escape)
                check(f"rejects {escape}", False, "no error raised")
            except tools.ToolError:
                check(f"rejects {escape}", True)

        print("\n2. Tools")
        out = tools.call("list_dir", ws, {"path": "."}, "goal", settings)
        check("list_dir sees both entries", "app.py" in out and "pkg/" in out, out)

        out = tools.call("write_file", ws, {"path": "new/deep.txt", "content": "x\ny\n"}, "g", settings)
        check("write_file creates nested dirs", (root / "new" / "deep.txt").exists(), out)

        out = tools.call("edit_file", ws, {"path": "app.py", "old_text": "hi", "new_text": "bye"}, "g", settings)
        check("edit_file replaces a unique match", (root / "app.py").read_text() == "print('bye')\n", out)

        out = tools.call("edit_file", ws, {"path": "app.py", "old_text": "nope", "new_text": "x"}, "g", settings)
        check("edit_file reports a missing match", out.startswith("ERROR:"), out)

        (root / "dup.py").write_text("a = 1\na = 1\n")
        out = tools.call("edit_file", ws, {"path": "dup.py", "old_text": "a = 1", "new_text": "a = 2"}, "g", settings)
        check("edit_file refuses an ambiguous match", "appears 2 times" in out, out)

        out = tools.call("search_code", ws, {"query": "helper"}, "g", settings)
        check("search_code finds the definition", "pkg/util.py:1" in out, out)

        out = tools.call("run_command", ws, {"command": "echo hello-from-shell"}, "g", settings)
        check("run_command captures stdout", "hello-from-shell" in out, out)

        out = tools.call("run_command", ws, {"command": "x"}, "g", Settings(allow_commands=False))
        check("--no-commands blocks the shell", out.startswith("ERROR:"), out)

        print("\n3. RLM recursion (fake sub-agent)")

        CALLS.clear()
        small = "line\n" * 10  # 50 chars, under direct_char_limit
        got = rlm.compress(text=small, goal="g", label="small", settings=settings)
        check("small input is passed through untouched", got == small and not CALLS,
              f"{len(CALLS)} sub-agent call(s)")

        CALLS.clear()
        medium = "x" * 500  # over direct (200), under leaf (1000)
        rlm.compress(text=medium, goal="g", label="medium", settings=settings)
        check("medium input costs exactly one sub-agent", len(CALLS) == 1, f"{len(CALLS)} calls")

        CALLS.clear()
        large = "line of source code here\n" * 200  # 25 chars x 200 = 5,000 chars
        rlm.compress(text=large, goal="g", label="large", settings=settings)
        # 5,000 chars / 1,000-char leaf limit = 5 sections, one sub-agent each,
        # plus 1 more sub-agent to merge the 5 extracts back together.
        check("large input splits and then merges", len(CALLS) == 6, f"{len(CALLS)} calls")

        CALLS.clear()
        huge = "z" * 200_000
        got = rlm.compress(text=huge, goal="g", label="huge", settings=settings)
        check("huge input stays bounded by max depth", len(CALLS) < 300 and len(got) < 5_000,
              f"{len(CALLS)} calls, {len(got)} chars out")

        print("\n4. read_file goes through the RLM")
        CALLS.clear()
        (root / "big.py").write_text("# a comment line that is fairly long indeed\n" * 100)
        out = tools.call("read_file", ws, {"path": "big.py"}, "g", settings)
        check("a big file triggers sub-agents", len(CALLS) > 0 and "[extract of" in out,
              f"{len(CALLS)} calls")
        check("the observation is far smaller than the file",
              len(out) < (root / "big.py").stat().st_size / 4, f"{len(out)} chars")

        print("\nAll checks passed.\n")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
