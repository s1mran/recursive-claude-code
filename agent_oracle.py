"""A cheating agent that writes the known-correct answer. No LLM, no API key.

This is not a competitor — it is the harness's own test instrument, and it earns
its place for two reasons:

  1. It proves every task is actually solvable. If the oracle cannot score 100%
     on a task, that task is broken, and any conclusion you draw from real agents
     on it is worthless. Run it after adding a task, before spending money.
  2. It exercises the whole harness (fresh working dir, subprocess isolation,
     late-copied tests, junit parsing, CSV, summary tables) in about a second and
     for free.

    python -m bench --agents agent_oracle agent_noop --repeats 1

LIMITATION, STATED PLAINLY: it only knows the three example tasks, dispatching on
a marker file in the working directory. Adding a task does not extend the oracle;
it will return `error` for anything it does not recognise, which shows up as a
failed run rather than a silent pass. That is the safe direction to fail.
"""

from __future__ import annotations

from pathlib import Path

from bench.interface import STATUS_DONE, STATUS_ERROR, AgentOutcome

REVERSE_SOLUTION = '''\
def reverse(text):
    """Return the characters of `text` in reverse order."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return text[::-1]
'''

LOGIN_ROUTE = '''

@app.post("/login")
def login():
    payload = request.get_json(silent=True) or {}
    username = payload.get("username")
    password = payload.get("password")
    if not username or not password:
        return error("username and password are required", 400)
    # One combined check, so an unknown user and a wrong password are
    # indistinguishable to the caller.
    if USERS.get(username) != password:
        return error("invalid credentials", 401)
    return jsonify({"success": True, "user": username})

'''

PRICING_RULE = '''

def rule_bulk_electronics_discount(ctx) -> Decimal:
    """Bulk promotion: 45% off electronics lines of 50+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use, which clamps the requested 45% to
    MAX_DISCOUNT_PCT.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 50:
        return _q(0)
    pct = _cap_discount(Decimal("45"))
    return _pct(ctx.get("subtotal", 0), pct)

'''

ENGINE_ANCHOR = (
    "\n\n# ---------------------------------------------------------------------------"
    "\n# The engine"
)


def _solve_reverse(root: Path) -> None:
    (root / "strings.py").write_text(REVERSE_SOLUTION, encoding="utf-8")


def _solve_login(root: Path) -> None:
    path = root / "app.py"
    source = path.read_text(encoding="utf-8")
    anchor = '\n\nif __name__ == "__main__":'
    source = source.replace(anchor, LOGIN_ROUTE + '\nif __name__ == "__main__":')
    path.write_text(source, encoding="utf-8")


def _solve_pricing(root: Path) -> None:
    path = root / "pricing.py"
    source = path.read_text(encoding="utf-8")
    source = source.replace(ENGINE_ANCHOR, PRICING_RULE + ENGINE_ANCHOR.lstrip("\n"))
    source = source.replace(
        "RULES = {\n",
        'RULES = {\n    "bulk_electronics": rule_bulk_electronics_discount,\n',
    )
    path.write_text(source, encoding="utf-8")


def run_agent(working_dir: str, instruction: str) -> AgentOutcome:
    root = Path(working_dir)

    # Dispatch on what is in the working directory rather than on the instruction
    # text, because a file being present is a much more stable signal than
    # matching English prose.
    if (root / "pricing.py").is_file():
        _solve_pricing(root)
    elif (root / "app.py").is_file():
        _solve_login(root)
    elif "strings.py" in instruction:
        _solve_reverse(root)
    else:
        return AgentOutcome(
            status=STATUS_ERROR,
            detail="agent_oracle does not know this task (it only knows the 3 examples)",
        )

    # Zero cost, honestly reported: this agent never calls a model. These are real
    # measurements, not UNKNOWN, which is why the oracle's row shows 0 tokens.
    return AgentOutcome(
        status=STATUS_DONE, root_steps=1, total_llm_calls=0, total_tokens=0
    )
