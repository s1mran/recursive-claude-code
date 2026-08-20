"""All tunable knobs live here so you can experiment without hunting through code."""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# Sonnet rather than Opus: ~40% of the per-token price ($3/$15 per MTok vs
# $5/$25), and this workload is tool-selection and text extraction rather than
# deep reasoning, so the cheaper tier is a reasonable fit.
#
# Haiku 4.5 is cheaper still ($1/$5) BUT it does not support the `effort`
# parameter at all -- sending one returns a 400. If you want Haiku, you must also
# drop the effort settings below. Sonnet 5 supports the full low..max range.
ROOT_MODEL = "claude-sonnet-5"
# Same model for sub-agents, so the benchmark compares architectures rather than
# model quality.
SUB_MODEL = "claude-sonnet-5"

# Effort controls thinking depth and overall token spend.
ROOT_EFFORT = "medium"  # low | medium | high | xhigh | max
# NOTE: this is a RAISE, not a reduction -- sub-agents previously ran at "low".
# Extraction is a simple job, and every large read costs several sequential
# sub-calls, so this setting is the main lever on the RLM's latency. If the
# 3x wall-clock gap against the baseline matters more than extract quality,
# "low" is the setting to come back to first.
SUB_EFFORT = "medium"

ROOT_MAX_TOKENS = 8_000
SUB_MAX_TOKENS = 4_000

# ---------------------------------------------------------------------------
# The agentic loop
# ---------------------------------------------------------------------------
MAX_STEPS = 30  # hard cap so a confused agent can never loop forever

# ---------------------------------------------------------------------------
# RLM thresholds — these are the numbers that decide "inline vs. delegate"
# ---------------------------------------------------------------------------
# Anything at or below this many characters is handed to the root agent as-is.
# ~4 chars/token, so 4_000 chars is roughly 1_000 tokens: small enough that
# putting it in the root context costs nothing meaningful.
DIRECT_CHAR_LIMIT = 4_000

# The biggest slice of text we're willing to give to ONE sub-agent call.
# Bigger than this and we split the text and spawn one sub-agent per section.
LEAF_CHAR_LIMIT = 24_000

# Sections of one oversized input are independent, so they are compressed
# CONCURRENTLY rather than one after another. This is pure latency: it does not
# change how many API calls are made, how many tokens are spent, or what comes
# back -- only how long you wait for it. Four sections stop being four round
# trips and become roughly one.
#
# Sized to match MAX_CONCURRENT_LLM_CALLS so a split of up to 8 sections clears
# in a single wave rather than two. Beyond that the global ceiling below is what
# binds, and queueing there is preferable to provoking a rate limit.
#
# Set to 1 to go back to sequential, which is worth doing when debugging: a
# concurrent trace interleaves and is much harder to follow.
MAX_PARALLEL_SECTIONS = 8

# A ceiling on API calls in flight across the WHOLE process, independent of the
# per-split fan-out above. Recursion multiplies: depth 0 splitting into 4, each
# splitting into 4 again, is 16 concurrent requests from one tool call. This is
# what stops that becoming a rate-limit error.
MAX_CONCURRENT_LLM_CALLS = 8

# How deep the recursion may go. Depth 0 = the root agent's tool call,
# depth 1 = sub-agents over sections, depth 2 = sub-agents over sub-sections.
# Kept small on purpose: each level multiplies the number of API calls.
MAX_RLM_DEPTH = 2

# ---------------------------------------------------------------------------
# Delegation policy — WHEN a sub-agent gets called
# ---------------------------------------------------------------------------
# This is the variable the benchmark exists to test, and there are three
# defensible answers to it.
#
#   "eager"     Any tool result over DIRECT_CHAR_LIMIT is compressed by
#               sub-agents automatically. The agent has no say. Cheapest on
#               context, most expensive in calls and latency.
#
#   "ondemand"  Tool results come back EXACT (truncated if enormous, never
#               summarised). Delegation is a tool the agent calls when it
#               decides it wants a distilled answer. This is how the RLM paper
#               and the reference notebook work: code/greps are free and exact,
#               and `llm_query()` is spent deliberately.
#
#   "off"       No delegation at all. The control group.
#
# The "eager" policy has a specific failure mode in a CODING agent that is worth
# understanding: `edit_file` requires `old_text` to match character-for-character,
# but a summary is lossy by construction. An agent handed "L42-L58 defines the
# handler" cannot edit from that -- it has to go back and read again. "ondemand"
# fixes this by making exact retrieval the default and delegation the exception.
DELEGATION_EAGER = "eager"
DELEGATION_ONDEMAND = "ondemand"
DELEGATION_OFF = "off"
DELEGATION_MODES = (DELEGATION_EAGER, DELEGATION_ONDEMAND, DELEGATION_OFF)

DEFAULT_DELEGATION = DELEGATION_EAGER

# Largest exact slice `read_lines` will return, and the ceiling for exact
# (uncompressed) search/command output. Sized like the reference REPL's
# max_output_chars: big enough to be useful, small enough that one call cannot
# flood the context.
EXACT_OUTPUT_CHAR_LIMIT = 20_000

# ---------------------------------------------------------------------------
# The benchmark's control group
# ---------------------------------------------------------------------------
# With `use_rlm=False` the agent keeps the same loop, prompt, tools and model,
# but tool output goes into its context RAW instead of being compressed by
# sub-agents. That is the "naive agent" the RLM is meant to beat, and making it
# a flag rather than a second implementation is what keeps the comparison
# honest: exactly one thing differs between the two agents.
#
# The baseline needs a truncation ceiling, but choosing it carelessly rigs the
# experiment. A cap far below the model's real context window does not measure
# "the cost of a full context" — it measures the cost of being blindfolded, and
# it hands the RLM a win it did not earn. So the ceiling is derived from the
# model's ACTUAL context window and set high enough that ordinary files (even a
# few thousand lines) pass through completely untouched. Truncation is a
# last-resort guard against a hard API error, not a feature of the baseline.
#
# claude-opus-5, claude-opus-4-8 and claude-sonnet-5 all have a 1M-token window.
# If you benchmark a smaller model, change this.
MODEL_CONTEXT_TOKENS = 1_000_000

# Rough chars-per-token for code and English prose. Used only to convert the
# token-denominated budget below into the character units the tools deal in. For
# an exact count the API's /v1/messages/count_tokens endpoint is the authority;
# an estimate is fine for a safety ceiling.
CHARS_PER_TOKEN = 4

# What fraction of the window a SINGLE tool result may occupy. The remainder is
# left for the system prompt, the accumulated conversation, and the reply. At
# 15% one enormous read cannot single-handedly exhaust the window, while a
# 2,000-line source file (~17k tokens) is nowhere near the limit and arrives
# verbatim.
BASELINE_RESULT_FRACTION = 0.15

BASELINE_CHAR_LIMIT = int(MODEL_CONTEXT_TOKENS * CHARS_PER_TOKEN * BASELINE_RESULT_FRACTION)
# = 600,000 chars, roughly 150,000 tokens.

# ---------------------------------------------------------------------------
# Tool safety / ergonomics
# ---------------------------------------------------------------------------
COMMAND_TIMEOUT_SECONDS = 120
MAX_FILE_BYTES = 2_000_000  # refuse to read anything absurd (e.g. a binary blob)

# Directories we never walk into when listing or searching.
IGNORED_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "node_modules", ".venv", "venv", "env", "dist", "build",
    ".next", ".idea", ".vscode", ".tox", "target",
}

# Extensions we treat as binary and never read/search as text.
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".pdf", ".zip",
    ".gz", ".tar", ".bz2", ".xz", ".7z", ".exe", ".dll", ".so", ".dylib",
    ".pyc", ".pyo", ".class", ".jar", ".mp3", ".mp4", ".mov", ".avi", ".wav",
    ".woff", ".woff2", ".ttf", ".eot", ".db", ".sqlite", ".sqlite3",
}


@dataclass
class Settings:
    """Runtime settings, assembled by cli.py from command-line flags."""

    root_model: str = ROOT_MODEL
    sub_model: str = SUB_MODEL
    root_effort: str = ROOT_EFFORT
    sub_effort: str = SUB_EFFORT
    max_steps: int = MAX_STEPS
    direct_char_limit: int = DIRECT_CHAR_LIMIT
    leaf_char_limit: int = LEAF_CHAR_LIMIT
    max_rlm_depth: int = MAX_RLM_DEPTH
    allow_commands: bool = True

    # "eager" | "ondemand" | "off" — see the delegation policy notes above.
    max_parallel_sections: int = MAX_PARALLEL_SECTIONS
    delegation: str = DEFAULT_DELEGATION
    baseline_char_limit: int = BASELINE_CHAR_LIMIT
    exact_output_char_limit: int = EXACT_OUTPUT_CHAR_LIMIT

    @property
    def use_rlm(self) -> bool:
        """True when a sub-agent can be called at all, by any route.

        Kept because several call sites only care about "is delegation possible",
        not which policy is in force.
        """
        return self.delegation != DELEGATION_OFF

    @property
    def auto_compress(self) -> bool:
        """True only under the eager policy, where compression is automatic."""
        return self.delegation == DELEGATION_EAGER

    @property
    def can_delegate_on_demand(self) -> bool:
        """True when the agent gets an explicit `delegate` tool."""
        return self.delegation == DELEGATION_ONDEMAND
