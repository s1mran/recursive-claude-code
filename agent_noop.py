"""An agent that does nothing. No LLM, no API key.

The other half of the harness's test instrument: it establishes the FLOOR. Every
task should score 0 with this agent, and if one does not, that task's tests pass
without the work being done — a false positive that would make both real agents
look better than they are.

Run it alongside the oracle to check both ends at once:

    python -m bench --agents agent_oracle agent_noop --repeats 1

The oracle should be 100%, the no-op 0%. Anything else means the harness or a
task is miscalibrated, and no result from a real agent should be trusted until
that is fixed.
"""

from __future__ import annotations

from bench.interface import STATUS_DONE, AgentOutcome


def run_agent(working_dir: str, instruction: str) -> AgentOutcome:
    # Deliberately claims `done` while having changed nothing. This also exercises
    # a distinction worth keeping visible: the harness reports task success from
    # the tests, never from the agent's own claim. An agent asserting it finished
    # gets no credit for saying so.
    return AgentOutcome(
        status=STATUS_DONE,
        root_steps=0,
        total_llm_calls=0,
        total_tokens=0,
        detail="agent_noop intentionally does nothing",
    )
