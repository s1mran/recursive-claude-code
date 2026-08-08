"""The agent plug-in contract.

To benchmark a new agent, create a module that exposes ONE function:

    def run_agent(working_dir: str, instruction: str) -> AgentOutcome

That is the entire interface. The harness promises:

  * `working_dir` is a fresh directory containing a copy of the task's `start/`
    tree. It is yours to read and write. It is deleted after the run.
  * `instruction` is the plain text of the task's `instruction.txt`.
  * The tests are NOT in `working_dir` while you run. They are copied in
    afterwards, so an agent cannot read them, edit them, or make them pass by
    special-casing. You get the instruction only, same as a human would.
  * You will be run inside your own subprocess with a wall-clock timeout. If you
    exceed it you are killed and the run is recorded as a failure.

Your side of the deal is to return an AgentOutcome describing what you spent.
If your agent genuinely cannot measure one of the cost fields, return
`UNKNOWN` (-1) for it rather than guessing — the harness reports unknowns as
blank in the CSV instead of letting a fake zero drag an average down.
"""

from __future__ import annotations

from dataclasses import dataclass

# Sentinel for "this agent cannot report this number". Chosen over None so the
# field stays a plain int, and over 0 so it can never be silently averaged.
UNKNOWN = -1

# The statuses the harness understands. An agent may use its own vocabulary, but
# mapping onto these keeps the summary table readable.
STATUS_DONE = "done"  # the agent believes it finished the task
STATUS_ERROR = "error"  # the agent hit an unrecoverable error
STATUS_MAX_STEPS = "max_steps"  # the agent ran out of its step budget
STATUS_TIMEOUT = "timeout"  # set by the harness, never by the agent
STATUS_CRASHED = "crashed"  # set by the harness when the process died

# The agent filled the model's context window. Reported separately because it is
# the characteristic failure of an agent that pastes raw content into its own
# history, and telling it apart from a generic error is most of the point of
# benchmarking a non-compressing baseline.
STATUS_CONTEXT_OVERFLOW = "context_overflow"


@dataclass
class AgentOutcome:
    """One agent's self-report for one run.

    None of these fields decide whether the task succeeded — that is settled by
    running the task's pytest suite afterwards. An agent claiming `done` on
    broken code is a result, not an error, and the harness records both so you
    can see the gap between them.
    """

    status: str

    # Root-agent reasoning turns: the plan-act-observe loop. This is the "how
    # many decisions did it need" number.
    root_steps: int = UNKNOWN

    # EVERY call to the model, including any the agent made internally to
    # sub-agents, summarisers, critics, retries. For a single-loop agent this
    # equals root_steps; for the RLM agent it is much higher, and the gap
    # between the two columns is the whole story.
    total_llm_calls: int = UNKNOWN

    # Every token the API billed for, prompt + completion + cache.
    total_tokens: int = UNKNOWN

    # Free-text; shown on failures to help you see what went wrong.
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "root_steps": self.root_steps,
            "total_llm_calls": self.total_llm_calls,
            "total_tokens": self.total_tokens,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AgentOutcome:
        return cls(
            status=data.get("status", STATUS_CRASHED),
            root_steps=int(data.get("root_steps", UNKNOWN)),
            total_llm_calls=int(data.get("total_llm_calls", UNKNOWN)),
            total_tokens=int(data.get("total_tokens", UNKNOWN)),
            detail=data.get("detail", ""),
        )
