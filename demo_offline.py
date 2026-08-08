"""End-to-end demo with a STUBBED model — no API key, no cost.

Everything here is real except the two LLM calls:

    real: the plan-act-observe loop, the sandbox, all six tools, the RLM
          recursion machinery, the TRACE, and the files that get written
    fake: `llm.complete_json` (the root agent's decisions are scripted below)
          and `llm.complete` (sub-agents return a canned extract)

The point is to let you watch the whole system move before you spend anything.
Run the real thing with `python -m rlm_agent <dir> "<task>"` once ANTHROPIC_API_KEY
is set.

    python demo_offline.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from rlm_agent import agent, llm, tools
from rlm_agent.config import Settings

TASK = (
    "Create a Flask app with a /login route that checks credentials against a "
    "hardcoded dict and returns JSON. Add a test and run it."
)

APP_PY = '''\
"""A tiny Flask app with a single /login route."""

from flask import Flask, jsonify, request

app = Flask(__name__)

# Hardcoded for the demo. Never do this in a real application.
USERS = {
    "alice": "wonderland",
    "bob": "builder",
}


@app.post("/login")
def login():
    payload = request.get_json(silent=True) or {}
    username = payload.get("username", "")
    password = payload.get("password", "")

    if username in USERS and USERS[username] == password:
        return jsonify({"status": "ok", "user": username}), 200
    return jsonify({"status": "error", "message": "invalid credentials"}), 401


@app.get("/health")
def health():
    return jsonify({"status": "up"}), 200


if __name__ == "__main__":
    app.run(debug=True)
'''

TEST_PY = '''\
from app import app


def test_login_accepts_valid_credentials():
    client = app.test_client()
    response = client.post("/login", json={"username": "alice", "password": "wonderland"})
    assert response.status_code == 200
    assert response.get_json()["user"] == "alice"


def test_login_rejects_bad_password():
    client = app.test_client()
    response = client.post("/login", json={"username": "alice", "password": "nope"})
    assert response.status_code == 401


def test_login_rejects_unknown_user():
    client = app.test_client()
    response = client.post("/login", json={"username": "mallory", "password": "x"})
    assert response.status_code == 401


def test_carol_was_added():
    client = app.test_client()
    response = client.post("/login", json={"username": "carol", "password": "corvid"})
    assert response.status_code == 200
'''


def action(tool: str, thought: str, **kwargs: str) -> dict:
    """Build one decision object with every schema field present."""
    base = {
        "thought": thought, "tool": tool, "path": "", "query": "",
        "content": "", "old_text": "", "new_text": "", "command": "", "summary": "",
    }
    base.update(kwargs)
    return base


# The scripted "root agent". A real model produces these one at a time, looking
# at the observation from the previous step; here they are fixed so the demo is
# deterministic.
SCRIPT = [
    action("list_dir", "Check whether the project already has anything in it.", path="."),
    action("write_file", "Empty project, so write the Flask app with the /login route first.",
           path="app.py", content=APP_PY),
    action("write_file", "Pin the one dependency the app needs.",
           path="requirements.txt", content="flask>=3.0\n"),
    action("write_file", "Add tests covering the success and both failure paths.",
           path="test_app.py", content=TEST_PY),
    action("search_code", "Confirm where the credential dict is defined before I extend it.",
           query="USERS"),
    action("read_file", "Read app.py back so I have the exact text of the dict to edit.",
           path="app.py"),
    action("edit_file", "Add a third user, matching the indentation exactly.",
           path="app.py",
           old_text='    "bob": "builder",\n',
           new_text='    "bob": "builder",\n    "carol": "corvid",\n'),
    action("run_command", "Run the tests to prove the route actually works.",
           command=f"{sys.executable} -m pytest -q"),
    action("done", "Task complete.",
           summary=(
               "Created app.py with POST /login (checks a hardcoded USERS dict, returns "
               "200 + JSON on success and 401 on bad credentials) plus a GET /health route, "
               "requirements.txt pinning flask>=3.0, and test_app.py with 4 tests. "
               "Added user 'carol' via a targeted edit. All 4 tests pass."
           )),
]


_next_step = iter(SCRIPT)


def fake_complete_json(**kwargs) -> dict:
    """Stand-in for the root agent: hand back the next scripted decision."""
    try:
        return next(_next_step)
    except StopIteration:  # pragma: no cover - the script ends with done()
        raise llm.LLMError("demo script exhausted") from None


def fake_complete(*, system: str, user: str, model: str, max_tokens: int, effort: str) -> str:
    """Stand-in for an RLM sub-agent.

    A real sub-agent reads the chunk and writes a goal-relevant extract. This
    one just shows the first few lines so you can see the shape of what flows
    back up the recursion.
    """
    chunk = user.split("--- BEGIN", 1)[1].split("---", 1)[1]
    head = [ln for ln in chunk.strip().splitlines() if ln.strip()][:6]
    return (
        "[STUB SUB-AGENT — a real one would return a goal-relevant extract here]\n"
        + "\n".join(head)
        + f"\n... condensed from {len(chunk):,} characters"
    )


def main() -> int:
    llm.complete_json = fake_complete_json   # type: ignore[assignment]
    llm.complete = fake_complete             # type: ignore[assignment]

    project = Path(tempfile.mkdtemp(prefix="rlm-demo-"))
    print(f"\nDemo project directory: {project}")
    print("(model calls are stubbed; everything else is real)\n")

    settings = Settings(
        max_steps=15,
        # Deliberately tiny so even this small project triggers the recursion.
        # The real defaults are 4,000 / 24,000.
        direct_char_limit=300,
        leaf_char_limit=700,
    )

    result = agent.run(task=TASK, workspace=tools.Workspace(project), settings=settings)
    exit_code = result.exit_code

    print("Files the agent actually created:\n")
    for path in sorted(project.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and ".pytest_cache" not in path.parts:
            print(f"  {path.relative_to(project)}  ({path.stat().st_size:,} bytes)")
    print(f"\nInspect them at: {project}\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
