# LinkedIn post draft

Edit freely. Notes on the choices are at the bottom.

---

I built a coding agent that uses recursive summarisation to keep large files out
of its own context — then built a benchmark to find out whether it actually helps.

The most useful result came from the version I expected to win.

I ran three agents on the same task: modify a 2,000-line file. Identical loop,
tools, model, prompts, step budget. One setting differs — when a sub-agent gets
called.

→ Compress every large read automatically: 90,979 tokens, 12 API calls, 57s
→ Let the agent decide when to compress: 157,424 tokens, 5 calls, 24s
→ Never compress: 156,157 tokens, 5 calls, 27s

All three passed every test, three runs each.

Look at the middle row. That agent had a delegation tool, a prompt explaining
exactly when to reach for it — and it has never used it once. Not in those three
runs, not in the three before them in an earlier session. Never.

So it collapsed into the baseline. Same steps, same calls, same tokens.

That's the finding I keep thinking about. The RLM paper delegates on demand: the
model calls a sub-LLM when it decides it needs to *understand* something too large
to read. Sound design. It just has almost nothing to do on a coding task.

Because coding is dominated by retrieval, not comprehension. Find the exact text,
change it. And retrieval is precisely what a lossy summary is worst at — my edit
tool matches character-for-character, so a summary saying "lines 42-58 define the
handler" can't be edited from. The agent has to go read it again anyway.

Given the choice, it skipped straight to reading.

Two other things I didn't expect:

The eager version still cuts token usage 1.7x — 91k vs 156k — but pays 5 extra
API calls and 2x the wall clock for it. And it needs 2 more steps than the others,
which is exactly the summary-then-re-read tax showing up in the data.

The baseline's cost was never the read. 156k tokens across 5 calls is ~31k per
call: expensive because it carries the whole file in history on every subsequent
turn. Accumulation, not retrieval. That's the real thing compression buys.

That 2x used to be 4x. The latency had an embarrassingly simple cause — the
sub-agent calls ran one after another, and the sections they work on are
independent, so sequencing them bought nothing but waiting. I also found the
splitter was packing them unevenly (24k, 24k, 24k, 11k), which matters once
they're parallel: the slowest section is the whole critical path.

Fixing both took the eager arm from 103s to 57s at identical token cost. Same
calls, same bytes back, just less waiting. The constraints worth naming: merge
order has to stay stable so line references still read top-to-bottom, and
in-flight requests need a ceiling so recursion can't fan out into a rate limit.

Caveat I want to be loud about: this is 3 runs on one task, and the environment
is noisier than that. One baseline run took 120s against 27s and 25s for its
siblings — same tokens, same steps, just a slow day on the API. That one run drags
the mean to 57s while the median stays 27s, which is why everything above is a
median. My harness prints "TIE" for gaps under 15% for the same reason.

Nothing here was an accuracy argument. All nine runs scored 13/13. It's entirely
about cost — and which cost you're short of decides the answer.

Code, harness and raw CSVs: github.com/s1mran/recursive-claude-code

---

## Notes on this draft

**The hook is the negative result.** "I gave it the tool and it refused to use it"
is more interesting, and more credible, than any speed claim. Leading with the
thing that didn't work is what makes the rest worth reading.

**What it deliberately does not say.** No "X% faster", no winner. All three arms
passed everything; the data does not support a winner, and claiming one from 3
runs is how you get taken apart in the comments by someone who opens the CSV.

**Why the sample size is stated plainly.** It pre-empts the obvious critique and
makes everything above it more trustworthy, not less.

**Length.** ~420 words — longish for LinkedIn. If you want it shorter, cut the two
"other things I didn't expect" paragraphs; the delegation finding stands alone.
The first two lines carry the hook, since LinkedIn truncates around 200 chars.

**Before posting:** numbers should match `results/runs-20260822-173717.csv`.
