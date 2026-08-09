"""A deterministic stand-in for the Anthropic API. Set RLM_FAKE_LLM=1 to use it.

    RLM_FAKE_LLM=1 python -m bench
    RLM_FAKE_LLM=1 rlm "anything" -C /tmp/scratch

WHY
---
The agent loop, the tool dispatch, the recursion, the metrics, the subprocess
isolation, the pytest scoring and the CSV writing are all real code that can all
break. Normally exercising them costs an API call per step, which means a typo in
a tool signature is discovered by spending money on it.

This fake removes the network and nothing else. Every other line of the system
runs exactly as it does in production, so a crash here is a real crash.

WHAT IT DOES *NOT* TEST
-----------------------
Whether the agent is any good. The fake follows a fixed script; it will not solve
a task, and benchmark runs under it should report 0% pass. That is the expected
result, not a failure -- the question being asked is "does anything ERROR", not
"does anything succeed". Read the `agent_status` column, not `task_success`.

The script is chosen to touch every tool at least once, including the ones added
most recently, since untouched code is exactly where a signature change hides.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

# Written by the fake so that later steps have a file that definitely exists,
# regardless of what the task's start/ tree contains (it may be empty).
PROBE_FILE = "_fake_llm_probe.txt"
PROBE_BODY = "\n".join(f"line {i} of the fake probe file" for i in range(1, 41))


@dataclass
class _Usage:
    """Shaped like the SDK's usage object so metrics.record_llm_call reads it."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class _Block:
    text: str
    type: str = "text"


@dataclass
class _Response:
    content: list
    usage: _Usage
    stop_reason: str = "end_turn"
    stop_details: object = None


def _action(**overrides) -> dict:
    """A complete ACTION_SCHEMA object.

    Every field is present because the schema marks them all required -- which is
    itself worth exercising, since adding a required field and forgetting to
    supply it is a failure mode this fake is meant to catch.
    """
    action = {
        "thought": "fake model: scripted step",
        "tool": "done",
        "path": "",
        "query": "",
        "start_line": 0,
        "end_line": 0,
        "content": "",
        "old_text": "",
        "new_text": "",
        "command": "",
        "summary": "",
    }
    action.update(overrides)
    return action


def _script(*, can_delegate: bool) -> list[dict]:
    """The fixed tour of every tool.

    Ordering matters: the probe file is written before anything tries to read it,
    so no step depends on what the task happened to ship.
    """
    steps = [
        _action(tool="list_dir", path="."),
        _action(tool="write_file", path=PROBE_FILE, content=PROBE_BODY),
        _action(tool="read_file", path=PROBE_FILE),
        _action(tool="read_lines", path=PROBE_FILE, start_line=5, end_line=12),
        _action(tool="search_code", query="line"),
        _action(tool="run_command", command="echo fake-llm-ok"),
        _action(
            tool="edit_file",
            path=PROBE_FILE,
            old_text="line 1 of the fake probe file",
            new_text="line 1 edited by the fake model",
        ),
    ]
    if can_delegate:
        # Only scripted when the prompt actually advertises it; calling a tool the
        # configuration refuses would log a handled error and muddy the signal.
        steps.append(
            _action(tool="delegate", path=PROBE_FILE, query="what is in this file?")
        )
    steps.append(_action(tool="done", summary="fake model finished its scripted tour"))
    return steps


@dataclass
class _Messages:
    """Stands in for `client.messages`."""

    step: int = 0
    root_calls: int = 0
    sub_calls: int = 0
    script: list = field(default_factory=list)

    def create(self, **kwargs):
        output_config = kwargs.get("output_config") or {}

        # Exactly how llm.py tells the two call sites apart: only complete_json()
        # sends a `format`. Mirroring that here keeps the fake honest about which
        # kind of call it is answering.
        if "format" not in output_config:
            self.sub_calls += 1
            return _Response(
                content=[_Block(text="[fake sub-agent extract: L1-L40 look relevant]")],
                usage=_Usage(),
            )

        self.root_calls += 1
        if not self.script:
            # The system prompt only lists `delegate` under the on-demand policy,
            # so reading it is how the fake discovers which tools it may use --
            # the same signal a real model would act on.
            system = kwargs.get("system") or []
            system_text = " ".join(
                block.get("text", "") for block in system if isinstance(block, dict)
            )
            self.script = _script(can_delegate="delegate(path, query)" in system_text)

        action = self.script[self.step] if self.step < len(self.script) else _action(
            tool="done", summary="fake model out of script"
        )
        self.step += 1
        return _Response(content=[_Block(text=json.dumps(action))], usage=_Usage())


class FakeClient:
    """Duck-types the bits of `anthropic.Anthropic` that this project touches."""

    def __init__(self) -> None:
        self.messages = _Messages()
        # Present so `credentials_available()` reports True and the CLI's preflight
        # check does not refuse to start.
        self.api_key = "fake-key-no-network"
        self.auth_token = None
        self.credentials = None
