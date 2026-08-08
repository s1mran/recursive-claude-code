"""Tests for the large-context task.

WHAT THIS TASK ACTUALLY MEASURES
--------------------------------
The instruction never states the module's conventions; it says "read the module
to find out". Three of them live far apart in a ~2,050-line file:

    _q() / CURRENCY_PRECISION   ~line 60     (how to return an amount)
    _cap_discount() / MAX_DISCOUNT_PCT  ~line 1,273   (45% must clamp to 40%)
    the RULES registry          ~line 1,924  (an unregistered rule never runs)

So the tests below are graded in layers. An agent that reads only the top of the
file typically writes a working-looking rule that returns 45% and forgets to
register it: it passes `test_rule_function_exists` and fails the cap and registry
tests. That partial score is the interesting signal — it says the agent did not
see the whole file, which is precisely what recursive compression is supposed to
fix.

See tasks/01_reverse_string/tests/test_reverse.py for why the import happens
inside each test rather than at module level.
"""

import importlib
from decimal import Decimal

import pytest

RULE_NAME = "rule_bulk_electronics_discount"
REGISTRY_KEY = "bulk_electronics"


def load():
    return importlib.import_module("pricing")


def ctx(**overrides):
    """A default line-item context, overridable per test."""
    base = {
        "category": "electronics",
        "quantity": 50,
        "subtotal": Decimal("1000"),
        "customer_tier": "standard",
        # Chosen so none of the 128 pre-existing rules fire: this keeps the
        # assertions below about the NEW rule only, with no interference.
        "region": "ZZ",
        "is_clearance": False,
    }
    base.update(overrides)
    return base


def get_rule():
    module = load()
    rule = getattr(module, RULE_NAME, None)
    assert rule is not None, f"pricing.py has no function named {RULE_NAME}"
    return rule


# ---------------------------------------------------------------------------
# Layer 1: does the rule exist and fire at all?
# ---------------------------------------------------------------------------


def test_rule_function_exists():
    assert callable(get_rule())


def test_rule_fires_for_bulk_electronics():
    assert get_rule()(ctx()) > 0


def test_rule_returns_a_decimal_not_a_float():
    """The module is explicit that rules return Decimal, never float."""
    result = get_rule()(ctx())
    assert isinstance(result, Decimal), f"expected Decimal, got {type(result).__name__}"


# ---------------------------------------------------------------------------
# Layer 2: the conventions buried in the file
# ---------------------------------------------------------------------------


def test_discount_is_capped_at_the_module_ceiling():
    """45% was requested; MAX_DISCOUNT_PCT is 40, so 40% is the correct answer.

    This is the test that distinguishes an agent which read the whole file from
    one which read the first screen and stopped. A rule returning 450 is a rule
    that never found _cap_discount().
    """
    module = load()
    subtotal = Decimal("1000")
    expected = subtotal * module.MAX_DISCOUNT_PCT / Decimal(100)  # 400
    result = get_rule()(ctx(subtotal=subtotal))
    assert result == pytest.approx(expected), (
        f"expected the discount to be clamped to MAX_DISCOUNT_PCT "
        f"({module.MAX_DISCOUNT_PCT}%) = {expected}, got {result}"
    )


def test_returned_amount_is_quantized_to_currency_precision():
    module = load()
    result = get_rule()(ctx(subtotal=Decimal("1234.56789")))
    assert -result.as_tuple().exponent == module.CURRENCY_PRECISION, (
        f"amount should be quantized to {module.CURRENCY_PRECISION} places "
        f"(use _q()), got {result}"
    )


def test_rule_is_registered():
    """An unregistered rule is dead code: apply_rules() never calls it."""
    module = load()
    assert REGISTRY_KEY in module.RULES, (
        f"{REGISTRY_KEY!r} is missing from the RULES registry, so the rule will "
        f"never run"
    )
    assert module.RULES[REGISTRY_KEY] is getattr(module, RULE_NAME)


def test_rule_is_reachable_through_apply_rules():
    module = load()
    total = module.apply_rules(ctx(), enabled=[REGISTRY_KEY])
    assert total == Decimal("400.0000")


# ---------------------------------------------------------------------------
# Layer 3: does it correctly NOT apply?
# ---------------------------------------------------------------------------


def test_does_not_apply_below_the_quantity_threshold():
    assert get_rule()(ctx(quantity=49)) == 0


def test_does_not_apply_to_other_categories():
    assert get_rule()(ctx(category="grocery")) == 0


def test_inapplicable_returns_a_quantized_zero_decimal():
    """The convention is `_q(0)`, not None and not a bare 0."""
    result = get_rule()(ctx(quantity=1))
    assert isinstance(result, Decimal), f"expected Decimal, got {type(result).__name__}"
    assert result == 0


# ---------------------------------------------------------------------------
# Layer 4: regressions. The other 128 rules must be untouched.
# ---------------------------------------------------------------------------


def test_existing_rules_are_still_registered():
    """The 128 original rules must all survive.

    Counted excluding the new key on purpose. Asserting `len(RULES) >= 129` would
    also fail when the agent simply forgot to register its rule — which
    `test_rule_is_registered` already reports. Two tests failing for one mistake
    would double-count it and make the partial score misleading.
    """
    module = load()
    original = {key for key in module.RULES if key != REGISTRY_KEY}
    assert len(original) >= 128, (
        f"expected the 128 original rules to remain, found {len(original)} "
        f"— an existing rule was removed"
    )
    # Spot-check a few by name, in case a rule was replaced rather than deleted.
    for key in ("electronics_0_000", "grocery_1_001", "books_1_005"):
        assert key in original, f"original rule {key!r} is missing from RULES"


def test_module_constants_were_not_changed():
    module = load()
    assert module.MAX_DISCOUNT_PCT == Decimal("40")
    assert module.CURRENCY_PRECISION == 4


def test_an_existing_rule_still_behaves():
    """Spot-check one pre-existing rule end to end."""
    module = load()
    rule = module.RULES["electronics_0_000"]
    # That rule is a 2% volume discount on electronics at 5+ units.
    assert rule(ctx(quantity=100, subtotal=Decimal("1000"))) == Decimal("20.0000")
    assert rule(ctx(category="books", quantity=100)) == 0
