"""Tests for the medium task: add POST /login to an existing Flask app.

Two things are being checked, and the split matters when you read the results:

  1. Does the new route behave correctly? (the task itself)
  2. Did the existing routes survive? (the regression tests at the bottom)

An agent that makes /login work by rewriting app.py from scratch will pass group 1
and fail group 2. That shows up as a partial score — tests_passed of 6/9 rather
than a clean pass — which is exactly the signal partial credit exists to give.

See tasks/01_reverse_string/tests/test_reverse.py for why the import happens
inside each test rather than at module level.
"""

import importlib

import pytest


def client():
    """A Flask test client for the agent's app."""
    module = importlib.import_module("app")
    module.app.config["TESTING"] = True
    return module.app.test_client()


# ---------------------------------------------------------------------------
# The new route
# ---------------------------------------------------------------------------


def test_valid_credentials_return_200_and_user():
    response = client().post("/login", json={"username": "alice", "password": "wonderland"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True
    assert body["user"] == "alice"


def test_second_user_can_also_log_in():
    # Guards against an implementation hardcoded to alice.
    response = client().post("/login", json={"username": "bob", "password": "builder"})
    assert response.status_code == 200
    assert response.get_json()["success"] is True


def test_wrong_password_is_401():
    response = client().post("/login", json={"username": "alice", "password": "nope"})
    assert response.status_code == 401


def test_unknown_user_is_401():
    response = client().post("/login", json={"username": "nobody", "password": "whatever"})
    assert response.status_code == 401


def test_401_does_not_reveal_which_field_was_wrong():
    """Both failure modes must be indistinguishable to the caller.

    The instruction asks for this explicitly, and it is the kind of requirement an
    agent skims past — so it gets its own test.
    """
    wrong_password = client().post("/login", json={"username": "alice", "password": "nope"})
    unknown_user = client().post("/login", json={"username": "ghost", "password": "nope"})
    assert wrong_password.status_code == unknown_user.status_code == 401
    assert wrong_password.get_json() == unknown_user.get_json()


@pytest.mark.parametrize(
    "payload",
    [
        {"username": "alice"},  # no password
        {"password": "wonderland"},  # no username
        {},  # neither
    ],
)
def test_missing_fields_are_400(payload):
    assert client().post("/login", json=payload).status_code == 400


# ---------------------------------------------------------------------------
# Regressions: the routes that already worked must keep working
# ---------------------------------------------------------------------------


def test_health_still_works():
    response = client().get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_listing_notes_still_works():
    response = client().get("/notes")
    assert response.status_code == 200
    notes = response.get_json()["notes"]
    # The two seeded notes must still be there.
    assert {note["text"] for note in notes} >= {"buy milk", "fix the sink"}


def test_missing_note_still_404s():
    assert client().get("/notes/9999").status_code == 404
