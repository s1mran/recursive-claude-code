"""Tests for the tiny task.

This is the harness's control task. It is deliberately almost trivial: both
agents should pass it every time, in very few steps, with no RLM compression
triggered at all (nothing here is big enough to need it). If this task ever shows
a real difference between the two agents, suspect the harness before believing it.

NOTE ON THE IMPORT PATTERN
--------------------------
Every test imports the agent's module *inside* the test body rather than at the
top of the file. That is on purpose. A module-level import of a file the agent
never created is a collection error, and a collection error reports zero tests —
which the harness would have to score as 0/0. Importing inside each test means a
missing or broken file reports an honest 0/6 instead.
"""

import importlib

import pytest


def load():
    """Import the module the agent was asked to write."""
    # The harness puts the working directory first on PYTHONPATH, so this finds
    # whatever the agent produced.
    return importlib.import_module("strings")


def test_reverses_a_word():
    assert load().reverse("hello") == "olleh"


def test_reverses_a_sentence():
    assert load().reverse("a b c") == "c b a"


def test_empty_string_returns_empty_string():
    # Called out explicitly in the instruction, so it is fair to test.
    assert load().reverse("") == ""


def test_single_character_is_unchanged():
    assert load().reverse("x") == "x"


def test_unicode_is_handled():
    # Not mentioned in the instruction, but any correct implementation gets this
    # for free in Python. It catches a byte-oriented solution.
    assert load().reverse("née") == "eén"


def test_non_string_raises_type_error():
    reverse = load().reverse
    for bad in (123, None, ["a", "b"]):
        with pytest.raises(TypeError):
            reverse(bad)
