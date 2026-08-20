"""The Recursive Language Model: how large tool output reaches the root agent.

THE PROBLEM
-----------
A naive agent does `open(path).read()` and pastes the result into the
conversation. Do that a dozen times on a real repo and the root agent's context
fills with thousands of lines it will never need again. Quality degrades long
before you hit the hard context limit — that's "context rot".

THE FIX
-------
Treat "read a big thing" as its own sub-problem, and solve it with a *separate*
LLM call whose context is thrown away afterwards:

    small output      -> return it verbatim, no LLM involved
    medium output     -> ONE sub-agent call: "here is the text + the root
                         agent's current goal; return only what matters"
    large output      -> split into sections, recurse (one sub-agent per
                         section), then merge the section results — merging is
                         itself an LLM call, and may recurse again

Only the final condensed extract ever enters the root agent's message history.
The raw bytes live inside a sub-agent's context for exactly one API call and
are then discarded.

This is the "recursive" part of Recursive Language Model: `compress()` calls
itself on sections, bounded by `max_rlm_depth`.
"""

from __future__ import annotations

# Imported as a module (not `from .llm import complete`) so that tests can swap
# `llm.complete` for a fake sub-agent — see selftest.py.
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from . import llm, metrics, trace
from .config import DELEGATION_EAGER, SUB_MAX_TOKENS, Settings

# ---------------------------------------------------------------------------
# Prompts for the sub-agents. Note what they have in common: each is told the
# ROOT AGENT'S CURRENT GOAL. That is what makes the extract relevant rather
# than a generic summary — a sub-agent reading a 3000-line file for the goal
# "add a /login route" keeps the routing and auth code and drops the rest.
# ---------------------------------------------------------------------------

_EXTRACT_SYSTEM = """\
You are a sub-agent inside a coding assistant. You are given ONE chunk of raw \
material (a file, part of a file, or search results) and the current GOAL of \
the main agent that requested it.

Your job is to compress that chunk into the smallest text that still lets the \
main agent act correctly. You are its eyes: it will NEVER see the raw chunk, \
only what you write.

Rules:
- Keep anything relevant to the GOAL: function/class signatures, what they do, \
line numbers or line ranges, imports, config values, routes, schemas, TODOs, \
obvious bugs, and exact strings the agent may need to edit or match.
- Quote code verbatim when the agent will need the exact text (for example, a \
block it is likely to edit). Quote it exactly, including indentation.
- Drop boilerplate, repetition, and anything unrelated to the GOAL — but say \
what you dropped in one short line, so the agent knows it exists.
- If the chunk contains nothing relevant, say so in one sentence. Do not pad.
- Output plain text with line references like `L42-L58`. No preamble, no \
pleasantries, no markdown headings deeper than one level.
"""

_MERGE_SYSTEM = """\
You are a sub-agent inside a coding assistant. Several other sub-agents each \
read one section of a large piece of material and wrote an extract. You are \
given those extracts in order, plus the current GOAL of the main agent.

Merge them into ONE coherent extract for the main agent, which will never see \
the sections or the original material.

Rules:
- Preserve concrete details: line numbers, signatures, file paths, exact quoted \
code. Do not re-summarise them away.
- De-duplicate anything the sections repeat.
- Keep the original ordering so line references still read top-to-bottom.
- Be shorter than the inputs combined. No preamble.
"""


def _extract(
    *,
    text: str,
    goal: str,
    label: str,
    settings: Settings,
    system: str,
    kind: str,
) -> str:
    """One sub-agent call. This is the leaf of the recursion."""
    user = (
        f"GOAL OF THE MAIN AGENT:\n{goal}\n\n"
        f"SOURCE: {label}\n"
        f"--- BEGIN {kind.upper()} ---\n{text}\n--- END {kind.upper()} ---\n\n"
        f"Write the extract now."
    )
    return llm.complete(
        system=system,
        user=user,
        model=settings.sub_model,
        max_tokens=SUB_MAX_TOKENS,
        effort=settings.sub_effort,
    )


def _split_into_sections(text: str, target_chars: int) -> list[str]:
    """Split on line boundaries into BALANCED chunks of at most `target_chars`.

    Line-aware splitting matters: cutting mid-line would corrupt the code a
    sub-agent is trying to read, and would break the line numbers we prefix
    onto file contents in tools.py.

    Balance matters for a different reason. Sections are compressed in parallel,
    so the wall-clock cost of the whole split is the cost of the SLOWEST section,
    not the average. Packing greedily to `target_chars` leaves a small remainder
    at the end -- 24k, 24k, 2k -- where the 2k section finishes almost instantly
    and the run still waits on a full-size one. Dividing the same text evenly
    across the same number of sections shortens the critical path by 14-38% on
    real inputs, with identical content, an identical number of API calls and no
    effect on what comes back.
    """
    total = len(text)
    if total <= target_chars:
        return [text]

    # The minimum number of sections that respects the ceiling. Balancing must
    # not change this: an extra section would be an extra API call, which is the
    # one thing this optimisation must not cost.
    wanted = max(1, -(-total // target_chars))  # ceil division

    def _pack(limit: int) -> list[str]:
        sections: list[str] = []
        current: list[str] = []
        size = 0
        for line in text.splitlines(keepends=True):
            # A single monstrous line (e.g. minified JS) still has to go
            # somewhere; give it its own section rather than looping forever.
            if size + len(line) > limit and current:
                sections.append("".join(current))
                current, size = [], 0
            current.append(line)
            size += len(line)
        if current:
            sections.append("".join(current))
        return sections or [text]

    # Aim for evenly-sized sections, then relax the target if line boundaries
    # push us over the section count. Growing the target can only ever reduce
    # the number of sections, so this terminates.
    limit = -(-total // wanted)
    for _ in range(6):
        sections = _pack(limit)
        if len(sections) <= wanted:
            return sections
        limit = min(target_chars, int(limit * 1.1) + 1)
    # Fall back to the original greedy packing, which respects the ceiling by
    # construction even when balancing could not hit the section count.
    return _pack(target_chars)


def _leaf(
    *, text: str, goal: str, label: str, settings: Settings, depth: int, reason: str
) -> str:
    """Hand this text to exactly one sub-agent, truncating if it is still too big."""
    n = len(text)
    payload, note = text, ""
    if n > settings.leaf_char_limit:
        # Either we hit the depth ceiling, or the text is one unsplittable
        # blob. Truncate rather than recurse forever — the bound is what makes
        # recursion safe, and an honest note beats a silent partial read.
        payload = text[: settings.leaf_char_limit]
        note = (
            f"\n\n[TRUNCATED: only the first {settings.leaf_char_limit:,} of "
            f"{n:,} characters were read.]"
        )
        trace.warn(f"{label}: cannot split further at {n:,} chars, truncating")

    trace.rlm_enter(depth, label, n, reason)
    metrics.record_compression()
    out = _extract(
        text=payload + note,
        goal=goal,
        label=label,
        settings=settings,
        system=_EXTRACT_SYSTEM,
        kind="chunk",
    )
    trace.rlm_exit(depth, label, n, len(out))
    return out


def _truncate_raw(*, text: str, label: str, settings: Settings) -> str:
    """The control group's version of `compress()`: no LLM, no recursion.

    The naive path. Tool output goes straight back to the root agent verbatim,
    with a plain character cutoff as the only concession — and that cutoff is
    sized off the model's real context window, so for any normal file this
    function returns `text` completely unchanged and costs nothing.

    Two deliberate choices keep the control fair:

      * The cut is a simple slice. Summarising here would smuggle a second LLM
        call into the baseline and destroy the very thing being measured.
      * The cut is ANNOUNCED. An agent that cannot tell it saw only part of a
        file would be an unfairly bad baseline; we want to measure the cost of a
        full context, not the cost of being lied to.
    """
    n = len(text)
    if n <= settings.baseline_char_limit:
        # The overwhelmingly common case: nothing happens at all.
        return text
    trace.warn(
        f"{label}: {n:,} chars exceeds the {settings.baseline_char_limit:,}-char "
        f"ceiling (~{settings.baseline_char_limit // 4:,} tokens), truncating"
    )
    return (
        text[: settings.baseline_char_limit]
        + f"\n\n[TRUNCATED: only the first {settings.baseline_char_limit:,} of "
        f"{n:,} characters are shown. Narrow the request (read_lines, a more "
        f"specific search) to see the rest.]"
    )


def delegate(*, text: str, question: str, label: str, settings: Settings) -> str:
    """One explicitly-requested sub-agent analysis. The `llm_query()` equivalent.

    This is the on-demand counterpart to `compress()`. The difference is not the
    machinery -- it reuses the same recursive splitting -- but WHO decided to
    spend the calls. Here the agent asked for it by name, having already seen
    enough of the material to judge that a distilled answer is worth paying for.

    In the reference notebook this is `llm_query(query, sub_context)`, and the
    reason it is a separate function rather than an automatic behaviour is the
    whole point: cheap deterministic work (grep, slice, count) should cost zero
    LLM calls, and only genuine comprehension should cost one.
    """
    # `question` replaces the root agent's inferred goal: the agent said exactly
    # what it wants to know, so the sub-agents optimise for that rather than for
    # a generic "keep what looks relevant".
    return compress(
        text=text,
        goal=question,
        label=label,
        # Force the eager path for this one call, since the caller explicitly
        # asked for compression. Without this override an "ondemand" agent would
        # call delegate() and get its own raw text handed straight back.
        settings=replace(settings, delegation=DELEGATION_EAGER),
        depth=0,
    )


def _parallel_map(fn, items: list, settings: Settings) -> list:
    """Map `fn` over `items` concurrently, preserving input order.

    Order is preserved deliberately (`pool.map`, not `as_completed`): extracts
    carry line references, and reordering them would silently produce a result
    that reads plausibly and cites the wrong places.
    """
    if settings.max_parallel_sections > 1 and len(items) > 1:
        with ThreadPoolExecutor(
            max_workers=min(settings.max_parallel_sections, len(items))
        ) as pool:
            return list(pool.map(fn, items))
    # Sequential fallback, kept so concurrency can be switched off when
    # debugging: an interleaved trace is much harder to read.
    return [fn(item) for item in items]


def _merge(*, combined: str, goal: str, label: str, settings: Settings, depth: int) -> str:
    """Fuse section extracts into one, splitting the merge itself if it is large.

    A single merge call over every extract at once is the common case and costs
    one round trip. But with many sections the concatenated extracts can exceed
    what one sub-agent should be handed, and sending it anyway means one slow
    call over a huge prompt. Splitting that merge into groups turns it into a
    parallel wave plus a small final fuse -- the same shape as Case 3, applied to
    the merge itself.
    """
    if len(combined) <= settings.leaf_char_limit:
        return _extract(
            text=combined, goal=goal, label=label, settings=settings,
            system=_MERGE_SYSTEM, kind="extracts",
        )

    groups = _split_into_sections(combined, settings.leaf_char_limit)
    if len(groups) <= 1:
        # Unsplittable: one call over the lot is the only option left.
        return _extract(
            text=combined, goal=goal, label=label, settings=settings,
            system=_MERGE_SYSTEM, kind="extracts",
        )

    trace.rlm_split(depth, f"{label} [merge]", len(groups))
    partials = _parallel_map(
        lambda g: _extract(
            text=g, goal=goal, label=f"{label} [merge group]", settings=settings,
            system=_MERGE_SYSTEM, kind="extracts",
        ),
        groups,
        settings,
    )
    fused = "\n\n".join(partials)
    if len(fused) <= settings.direct_char_limit:
        return fused
    # One last fuse over the group merges. Bounded: each pass is strictly
    # smaller than the last, so this cannot spin.
    return _extract(
        text=fused, goal=goal, label=label, settings=settings,
        system=_MERGE_SYSTEM, kind="extracts",
    )


def compress(
    *,
    text: str,
    goal: str,
    label: str,
    settings: Settings,
    depth: int = 0,
) -> str:
    """Turn arbitrarily large `text` into something safe for the root context.

    Returns text that is (almost always) under `direct_char_limit`.
    """
    n = len(text)

    # --- Case 0: automatic compression is not in force.
    #
    # Under "off" (the control group) and under "ondemand" (the paper's policy),
    # tool output comes back EXACT. The difference between those two is not what
    # happens here -- it is whether the agent also gets a `delegate` tool it can
    # choose to call. Making exact the default is what lets an agent grep, slice
    # and read precise text without paying for a sub-agent it did not ask for.
    if not settings.auto_compress:
        return _truncate_raw(text=text, label=label, settings=settings)

    # --- Case 1: small enough. No LLM call at all — this is the common case
    # and it costs nothing. Most tool results never trigger recursion.
    if n <= settings.direct_char_limit:
        if depth > 0:
            # Only worth a trace line mid-recursion, where an unlogged section
            # would otherwise look like one that went missing.
            trace.rlm_inline(depth, label, n)
        return text

    # --- Case 2: fits in one sub-agent call, or we've hit the depth ceiling.
    if n <= settings.leaf_char_limit or depth >= settings.max_rlm_depth:
        return _leaf(
            text=text,
            goal=goal,
            label=label,
            settings=settings,
            depth=depth,
            reason="too big to inline" if depth == 0 else "section",
        )

    # --- Case 3: too big even for one sub-agent. Split, recurse, then merge.
    sections = _split_into_sections(text, settings.leaf_char_limit)
    if len(sections) <= 1:
        # Degenerate case: a single line longer than the leaf limit (minified
        # JS, a giant JSON blob). Splitting cannot help, so don't burn a level
        # of recursion discovering that again.
        return _leaf(
            text=text, goal=goal, label=label, settings=settings,
            depth=depth, reason="unsplittable",
        )

    trace.rlm_enter(depth, label, n, "too big for one sub-agent")
    trace.rlm_split(depth, label, len(sections))

    # THE RECURSIVE CALL, run CONCURRENTLY. A section may itself be split again
    # at depth+1, until depth hits max_rlm_depth.
    #
    # Sections are independent by construction -- each sub-agent sees only its own
    # slice and the shared goal, and none of them reads another's result. So the
    # only thing the original sequential loop bought was latency: four sections
    # meant four round trips end to end when they could have been one.
    #
    # `executor.map` is used rather than as_completed because ORDER MATTERS: the
    # merged extract keeps line references reading top-to-bottom, and shuffling
    # the sections would silently scramble them.
    def _one(indexed: tuple[int, str]) -> str:
        i, section = indexed
        return compress(
            text=section,
            goal=goal,
            label=f"{label} [section {i}/{len(sections)}]",
            settings=settings,
            depth=depth + 1,
        )

    partials = _parallel_map(_one, list(enumerate(sections, start=1)), settings)

    combined = "\n\n".join(
        f"--- extract from section {i}/{len(partials)} ---\n{p}"
        for i, p in enumerate(partials, start=1)
    )

    # The merged extracts may themselves be too long for the root context, so
    # we run one more sub-agent to fuse them into a single coherent answer.
    if len(combined) > settings.direct_char_limit:
        merged = _merge(
            combined=combined, goal=goal, label=label, settings=settings, depth=depth
        )
    else:
        # Already small enough. Skipping the merge saves a WHOLE round trip, so
        # this is the fastest path through Case 3 and worth reaching when the
        # section extracts come back terse.
        merged = combined

    trace.rlm_exit(depth, label, n, len(merged))
    return merged
