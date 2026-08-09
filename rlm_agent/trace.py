"""The TRACE: a live, human-readable log of what the agent is doing.

Everything the agent does is printed through this module, so a single place
controls formatting. Recursive sub-agent calls are indented by their depth and
tagged with `RLM`, which makes the recursion visible at a glance.
"""

import os
import sys
import threading

# Colour is nice but must not corrupt piped output, so we auto-disable it.
_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


DIM = lambda s: _c("2", s)          # noqa: E731
BOLD = lambda s: _c("1", s)         # noqa: E731
CYAN = lambda s: _c("36", s)        # noqa: E731
GREEN = lambda s: _c("32", s)       # noqa: E731
YELLOW = lambda s: _c("33", s)      # noqa: E731
RED = lambda s: _c("31", s)         # noqa: E731
MAGENTA = lambda s: _c("35", s)     # noqa: E731


# Sub-agent sections run on several threads now, and two threads printing at once
# can interleave inside a single line. One lock keeps each trace line intact.
_PRINT_LOCK = threading.Lock()


def _emit(text: str) -> None:
    with _PRINT_LOCK:
        print(text, flush=True)


def banner(task: str, project_dir: str, model: str, max_steps: int) -> None:
    _emit("")
    _emit(BOLD("=" * 78))
    _emit(BOLD("  RLM CODING AGENT"))
    _emit(BOLD("=" * 78))
    _emit(f"  {DIM('project ')}{project_dir}")
    _emit(f"  {DIM('task    ')}{task}")
    _emit(f"  {DIM('model   ')}{model}   {DIM('max steps')} {max_steps}")
    _emit(BOLD("=" * 78))


def step(n: int, total: int, tool: str, thought: str) -> None:
    """One turn of the plan-act-observe loop."""
    _emit("")
    _emit(f"{BOLD(f'[step {n}/{total}]')} {CYAN(tool)}")
    if thought:
        _emit(f"  {DIM('why:')} {thought}")


def tool_args(summary: str) -> None:
    if summary:
        _emit(f"  {DIM('args:')} {summary}")


def observation(text: str, limit: int = 400) -> None:
    """Show the head of whatever the tool returned to the root agent."""
    body = text if len(text) <= limit else text[:limit] + f" … (+{len(text) - limit} chars)"
    for line in body.splitlines() or [""]:
        _emit(f"  {DIM('|')} {line}")


def rlm_enter(depth: int, label: str, char_count: int, reason: str) -> None:
    """A recursive sub-agent call is about to happen. This is the RLM marker."""
    pad = "  " * (depth + 1)
    _emit(
        f"{pad}{MAGENTA(f'>> RLM depth={depth}')} {YELLOW(label)} "
        f"{DIM(f'({char_count:,} chars — {reason})')}"
    )


def rlm_inline(depth: int, label: str, char_count: int) -> None:
    """A section that was small enough to skip the sub-agent entirely.

    Worth logging: without it, a pass-through section looks like a section that
    silently went missing from the recursion.
    """
    pad = "  " * (depth + 1)
    _emit(
        f"{pad}{DIM(f'-- RLM depth={depth}')} {YELLOW(label)} "
        f"{DIM(f'({char_count:,} chars — small enough, kept verbatim)')}"
    )


def rlm_split(depth: int, label: str, n_chunks: int) -> None:
    pad = "  " * (depth + 1)
    _emit(f"{pad}{MAGENTA(f'>> RLM depth={depth}')} split {YELLOW(label)} into {n_chunks} sections")


def rlm_exit(depth: int, label: str, in_chars: int, out_chars: int) -> None:
    pad = "  " * (depth + 1)
    ratio = (out_chars / in_chars * 100) if in_chars else 100.0
    _emit(
        f"{pad}{MAGENTA(f'<< RLM depth={depth}')} {YELLOW(label)} "
        f"{DIM(f'{in_chars:,} -> {out_chars:,} chars ({ratio:.0f}% of original)')}"
    )


def info(text: str) -> None:
    _emit(f"  {DIM(text)}")


def warn(text: str) -> None:
    _emit(f"  {YELLOW('warning:')} {text}")


def error(text: str) -> None:
    _emit(f"  {RED('error:')} {text}")


def done(summary: str, steps_used: int) -> None:
    _emit("")
    _emit(GREEN("=" * 78))
    _emit(GREEN(f"  DONE after {steps_used} step(s)"))
    _emit(GREEN("=" * 78))
    _emit(summary)
    _emit("")


def aborted(reason: str) -> None:
    _emit("")
    _emit(RED("=" * 78))
    _emit(RED(f"  STOPPED: {reason}"))
    _emit(RED("=" * 78))
    _emit("")
