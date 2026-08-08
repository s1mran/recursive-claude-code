"""Loading agent plug-ins by name.

An "agent" is just an importable module exposing `run_agent`. Passing
`--agents agent_rlm agent_baseline` imports those two modules; dropping a third
file next to them and naming it on the command line is the whole extension story.
"""

from __future__ import annotations

import importlib
from types import ModuleType


class AgentError(Exception):
    """An agent module is missing or does not satisfy the contract."""


def load_agent(name: str) -> ModuleType:
    """Import `name` and check it satisfies the contract.

    Validation happens here, in the parent process, before any task runs. The
    alternative — discovering a typo'd agent name inside a subprocess twenty
    minutes into a paid benchmark — is a worse way to find out.
    """
    try:
        module = importlib.import_module(name)
    except ImportError as exc:
        raise AgentError(
            f"cannot import agent {name!r}: {exc}\n"
            f"The agent must be an importable module (a {name}.py file in the "
            f"project root is the simplest option)."
        ) from exc

    runner = getattr(module, "run_agent", None)
    if runner is None or not callable(runner):
        raise AgentError(
            f"agent {name!r} has no callable run_agent(). See bench/interface.py "
            f"for the contract."
        )
    return module


def validate_agents(names: list[str]) -> None:
    """Import every named agent, collecting all problems before reporting."""
    problems: list[str] = []
    for name in names:
        try:
            load_agent(name)
        except AgentError as exc:
            problems.append(str(exc))
    if problems:
        raise AgentError("\n\n".join(problems))
