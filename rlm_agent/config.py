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
