"""Generates `start/pricing.py`, the deliberately large file for task 03.

    python tasks/03_large_context/generate_start.py

The generated file is committed, so you do not need to run this. It exists so the
file's size and shape are reproducible and adjustable — bump TARGET_RULES if you
want to test an even longer context.

WHY GENERATE IT
---------------
The point of this task is that the information the agent needs is spread across
~2000 lines. Three conventions it must obey sit far apart on purpose:

    CURRENCY_PRECISION and _q()   near the top   (~line 60)
    the per-rule docstring convention   on every rule, throughout
    MAX_DISCOUNT_PCT and _cap_discount()   buried deep   (~line 1400)
    the RULES registry   at the very bottom   (~line 1950)

An agent that reads only the first screen of the file will miss the discount cap
and produce a plausible, wrong answer. That is the behaviour this task measures,
and it is where recursive compression should earn its keep.
"""

from __future__ import annotations

from pathlib import Path

# Tuned so the finished file lands close to 2,000 lines. Each rule contributes
# roughly 14 lines of body plus one registry line.
TARGET_RULES = 128

HEADER = '''\
"""Pricing rules engine for the Contoso invoicing system.

This module is the single source of truth for how a line item's price is
adjusted. It has grown organically since 2019 and carries a fair amount of
history; the conventions below are load-bearing and are enforced by the test
suite in tests/.

CONVENTIONS FOR RULE AUTHORS
---------------------------
Every rule is a function taking one `ctx` dict and returning a Decimal.

  * Return a Decimal, never a float. Floats do not survive currency arithmetic
    and will fail review. Use `_q()` to build one.
  * Quantize every returned amount with `_q()` so it matches CURRENCY_PRECISION.
  * A rule that does not apply returns `_q(0)`, not None and not 0.
  * Any discount PERCENTAGE must pass through `_cap_discount()` before it is
    used. This is not optional -- see the note on _cap_discount for why.
  * Register the rule in the RULES dict at the bottom of this file. A rule that
    is not registered is dead code and `apply_rules()` will never call it.

THE ctx DICT
------------
  category       str    e.g. "electronics", "grocery", "apparel"
  quantity       int    units ordered
  subtotal       Decimal   line total before adjustments
  customer_tier  str    "standard" | "silver" | "gold"
  region         str    ISO-3166-1 alpha-2
  is_clearance   bool
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------
# Four decimal places, not two: intermediate results are rounded once at the
# very end of invoicing, and truncating to cents here loses money on high-volume
# lines. Changing this has downstream effects on the ledger export.
CURRENCY_PRECISION = 4

_ZERO = Decimal(0)


def _q(value) -> Decimal:
    """Quantize an amount to CURRENCY_PRECISION. Every rule return goes through here.

    Accepts anything Decimal() accepts, so a rule can pass an int or a string
    literal without ceremony. Passing a float works but is discouraged: the
    float's own imprecision is baked in before this function ever sees it.
    """
    return Decimal(value).quantize(
        Decimal(1).scaleb(-CURRENCY_PRECISION), rounding=ROUND_HALF_UP
    )


def _pct(subtotal, percentage) -> Decimal:
    """`percentage` percent of `subtotal`, quantized.

    Convenience wrapper so rules do not each re-derive the /100. Note this does
    NOT apply the discount cap -- callers must do that themselves with
    _cap_discount(), because some percentages are surcharges rather than
    discounts and must not be capped.
    """
    return _q(Decimal(subtotal) * Decimal(percentage) / Decimal(100))
'''

# Dropped in around the two-thirds mark so a partial read misses it.
DISCOUNT_CAP = '''

# ---------------------------------------------------------------------------
# The discount ceiling
# ---------------------------------------------------------------------------
# Finance sets a hard ceiling on how much any single rule may discount a line.
# In 2021 a promotional rule stacked to 85% off and shipped to production for
# nine days before anyone noticed; the postmortem action item was this cap plus
# the convention that every discount percentage passes through it.
#
# It is expressed as a percentage, so compare it against percentages, not
# against currency amounts.
MAX_DISCOUNT_PCT = Decimal("40")


def _cap_discount(percentage) -> Decimal:
    """Clamp a discount percentage to MAX_DISCOUNT_PCT.

    Returns the percentage unchanged when it is already within the ceiling. A
    rule asking for more than the ceiling is not an error -- marketing writes
    those deliberately and expects them to be clamped, not rejected.
    """
    pct = Decimal(percentage)
    if pct < 0:
        return _ZERO
    return pct if pct <= MAX_DISCOUNT_PCT else MAX_DISCOUNT_PCT
'''

APPLY = '''

# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


def apply_rules(ctx, enabled=None) -> Decimal:
    """Total adjustment for one line item: the sum of every applicable rule.

    `enabled` optionally restricts which registry keys are consulted; the default
    of None means "all of them". Rules are applied in registry order, and every
    one is called even if an earlier rule already returned zero -- rules are
    independent by design and must not depend on each other's results.
    """
    keys = RULES.keys() if enabled is None else [k for k in RULES if k in set(enabled)]
    total = _ZERO
    for key in keys:
        total += RULES[key](ctx)
    return _q(total)


def explain(ctx) -> dict:
    """Per-rule breakdown, for the invoice audit trail and for debugging."""
    return {key: rule(ctx) for key, rule in RULES.items()}
'''

# The rule bodies are drawn from these shapes so the file reads like real code
# rather than 96 copies of one function.
CATEGORIES = ["electronics", "grocery", "apparel", "furniture", "toys", "books"]
TIERS = ["standard", "silver", "gold"]
REGIONS = ["US", "GB", "DE", "FR", "JP", "AU", "CA", "BR"]


def _rule_source(index: int) -> tuple[str, str]:
    """Return (registry_key, source) for one generated rule."""
    category = CATEGORIES[index % len(CATEGORIES)]
    tier = TIERS[index % len(TIERS)]
    region = REGIONS[index % len(REGIONS)]
    threshold = 5 + (index % 12) * 5
    percentage = 2 + (index % 9)
    shape = index % 4

    key = f"{category}_{shape}_{index:03d}"
    name = f"rule_{key}"

    if shape == 0:
        body = f'''
def {name}(ctx) -> Decimal:
    """Volume discount of {percentage}% on {category} lines of {threshold}+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "{category}":
        return _q(0)
    if int(ctx.get("quantity", 0)) < {threshold}:
        return _q(0)
    pct = _cap_discount(Decimal("{percentage}"))
    return _pct(ctx.get("subtotal", 0), pct)
'''
    elif shape == 1:
        body = f'''
def {name}(ctx) -> Decimal:
    """Loyalty discount of {percentage}% for {tier}-tier customers on {category}.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "{tier}":
        return _q(0)
    if ctx.get("category") != "{category}":
        return _q(0)
    pct = _cap_discount(Decimal("{percentage}"))
    return _pct(ctx.get("subtotal", 0), pct)
'''
    elif shape == 2:
        body = f'''
def {name}(ctx) -> Decimal:
    """Regional adjustment of {percentage}% for {region} on {category} lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "{region}":
        return _q(0)
    if ctx.get("category") != "{category}":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("{percentage}"))
    return _pct(ctx.get("subtotal", 0), pct)
'''
    else:
        body = f'''
def {name}(ctx) -> Decimal:
    """Clearance discount of {percentage}% on {category} once {threshold}+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "{category}":
        return _q(0)
    if int(ctx.get("quantity", 0)) < {threshold}:
        return _q(0)
    pct = _cap_discount(Decimal("{percentage}"))
    return _pct(ctx.get("subtotal", 0), pct)
'''
    return key, body


def build() -> str:
    parts: list[str] = [HEADER]
    keys: list[str] = []

    # Rules are emitted in two blocks with the discount cap between them, so the
    # cap sits deep in the file rather than near the top.
    split_at = TARGET_RULES * 2 // 3

    parts.append("\n\n# ---------------------------------------------------------------------------")
    parts.append("\n# Rules: volume, loyalty, regional, clearance")
    parts.append("\n# ---------------------------------------------------------------------------\n")

    for index in range(TARGET_RULES):
        if index == split_at:
            parts.append(DISCOUNT_CAP)
            parts.append("\n\n# --- more rules ------------------------------------------------------------\n")
        key, source = _rule_source(index)
        keys.append(key)
        parts.append(source)

    parts.append(APPLY)

    # The registry goes last, so an agent must reach the end of the file to learn
    # that registration is even required.
    parts.append("\n\n# ---------------------------------------------------------------------------")
    parts.append("\n# The registry")
    parts.append("\n# ---------------------------------------------------------------------------")
    parts.append("\n# apply_rules() iterates this dict. A rule missing from here never runs.")
    parts.append("\nRULES = {\n")
    for key in keys:
        parts.append(f'    "{key}": rule_{key},\n')
    parts.append("}\n")

    return "".join(parts)


def main() -> None:
    destination = Path(__file__).resolve().parent / "start" / "pricing.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = build()
    destination.write_text(source, encoding="utf-8")
    lines = source.count("\n")
    print(f"wrote {destination} ({lines:,} lines, {len(source):,} chars)")


if __name__ == "__main__":
    main()
