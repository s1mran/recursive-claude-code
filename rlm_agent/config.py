"""All tunable knobs live here so you can experiment without hunting through code."""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# The root agent does the reasoning and picks tools, so it gets the strong model.
ROOT_MODEL = "claude-opus-5"
# Sub-agents only summarise/extract from a chunk of text. That is a much simpler
# job, so we run them at low "effort" (fewer thinking tokens, faster, cheaper).
SUB_MODEL = "claude-opus-5"

ROOT_EFFORT = "high"  # low | medium | high | xhigh | max
SUB_EFFORT = "low"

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

# How deep the recursion may go. Depth 0 = the root agent's tool call,
# depth 1 = sub-agents over sections, depth 2 = sub-agents over sub-sections.
# Kept small on purpose: each level multiplies the number of API calls.
MAX_RLM_DEPTH = 2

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

    # False turns this into the benchmark's control group — see BASELINE_CHAR_LIMIT.
    use_rlm: bool = True
    baseline_char_limit: int = BASELINE_CHAR_LIMIT
