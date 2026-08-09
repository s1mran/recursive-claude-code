# LinkedIn post draft

Edit freely — this is a starting point, not a finished thing. Notes on choices are
at the bottom.

---

I built a coding agent that uses recursive summarisation to keep large files out
of its own context. Then I built a benchmark to find out whether that actually
helps.

The honest answer: it depends on what you're short of.

On a task requiring an agent to modify a 2,000-line file, against an identical
agent with the compression switched off:

→ Tokens: 74,230 vs 155,482. Less than half.
→ Wall clock: 96s vs 29s. More than triple.
→ Accuracy: 13/13 tests both ways. Identical.

Neither one won. It buys tokens with latency, at roughly 2:3.

Three things I didn't expect:

1. On small files it does nothing at all.
Two of my three tasks came out identical to within 0.4% on every metric, because
both files sat under the threshold where compression kicks in. If I'd averaged
across tasks, I'd have been averaging in two ties and reporting a much smaller
effect than the one real datapoint showed. Task selection isn't a detail in
benchmarking — it's most of the result.

2. The baseline's cost was accumulation, not the read.
155k tokens across 5 API calls is ~31k per call. It wasn't expensive to read the
file once; it was expensive to carry it in the conversation history on every
subsequent turn. That's the thing compression is actually buying you.

3. I'd diverged from the paper in a way that mattered.
The RLM paper delegates on demand — the model calls a sub-LLM when it decides it
needs comprehension, after exploring with ordinary code for free. Mine compressed
every large read automatically. So it spent sub-agent calls answering questions a
grep would have answered exactly, for nothing.

Worse, for a coding agent specifically: a summary saying "lines 42-58 define the
handler" is useless when your edit tool requires character-for-character matching.
The agent has to go read it again anyway.

Both are fixed now, and there's a third variant that follows the paper properly.
That comparison hasn't been run yet.

Then I went after the latency, which had an embarrassingly simple cause: the
sub-agent calls were running one after another. Sections of a split file are
independent — no sub-agent reads another's output — so sequencing them bought
nothing but wall-clock.

Making them concurrent cut the compression phase 4x (12.0s to 3.0s on a stubbed
harness), with byte-identical output. Same calls, same tokens, same result, less
waiting. The only real constraints were keeping the merge order stable so line
references still read top-to-bottom, and capping in-flight requests so recursion
couldn't fan out into a rate limit.

One caveat I want to be loud about: the head-to-head above is ONE run per task.
It's an anecdote, not a result. The direction is probably real; the magnitude I
wouldn't defend. My harness prints "TIE" for gaps under 15% specifically to stop
me fooling myself at this sample size.

Code and raw data: github.com/s1mran/recursive-claude-code

---

## Notes on this draft

**What it deliberately does not say.** No "X% faster", no "RLM wins". The data
doesn't support a winner, and a post claiming one from N=1 is the kind of thing
that gets picked apart in the comments by someone who reads the CSV.

**Why the caveat is near the end and not buried.** Stating the sample size
plainly is what makes the rest credible. It also pre-empts the most obvious
critique.

**Why "three things I didn't expect" works.** The findings are more interesting
than the headline number, and the third one — where the implementation diverged
from the paper — is the strongest content in the post. Being specific about what
you got wrong reads as competence, not weakness.

**Length.** ~350 words. LinkedIn truncates around 200 characters, so the first
two lines carry the whole hook. Consider cutting finding 2 if you want it shorter.

**Before posting:** re-read the numbers against
`results/runs-opus5-eager-vs-off.csv` and confirm the repo link resolves.
