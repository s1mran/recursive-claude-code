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


# ---------------------------------------------------------------------------
# Rules: volume, loyalty, regional, clearance
# ---------------------------------------------------------------------------

def rule_electronics_0_000(ctx) -> Decimal:
    """Volume discount of 2% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_001(ctx) -> Decimal:
    """Loyalty discount of 3% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_002(ctx) -> Decimal:
    """Regional adjustment of 4% for DE on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_003(ctx) -> Decimal:
    """Clearance discount of 5% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_004(ctx) -> Decimal:
    """Volume discount of 6% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_005(ctx) -> Decimal:
    """Loyalty discount of 7% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_006(ctx) -> Decimal:
    """Regional adjustment of 8% for CA on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_007(ctx) -> Decimal:
    """Clearance discount of 9% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_008(ctx) -> Decimal:
    """Volume discount of 10% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_009(ctx) -> Decimal:
    """Loyalty discount of 2% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_010(ctx) -> Decimal:
    """Regional adjustment of 3% for DE on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_011(ctx) -> Decimal:
    """Clearance discount of 4% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_012(ctx) -> Decimal:
    """Volume discount of 5% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_013(ctx) -> Decimal:
    """Loyalty discount of 6% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_014(ctx) -> Decimal:
    """Regional adjustment of 7% for CA on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_015(ctx) -> Decimal:
    """Clearance discount of 8% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_016(ctx) -> Decimal:
    """Volume discount of 9% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_017(ctx) -> Decimal:
    """Loyalty discount of 10% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_018(ctx) -> Decimal:
    """Regional adjustment of 2% for DE on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_019(ctx) -> Decimal:
    """Clearance discount of 3% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_020(ctx) -> Decimal:
    """Volume discount of 4% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_021(ctx) -> Decimal:
    """Loyalty discount of 5% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_022(ctx) -> Decimal:
    """Regional adjustment of 6% for CA on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_023(ctx) -> Decimal:
    """Clearance discount of 7% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_024(ctx) -> Decimal:
    """Volume discount of 8% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_025(ctx) -> Decimal:
    """Loyalty discount of 9% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_026(ctx) -> Decimal:
    """Regional adjustment of 10% for DE on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_027(ctx) -> Decimal:
    """Clearance discount of 2% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_028(ctx) -> Decimal:
    """Volume discount of 3% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_029(ctx) -> Decimal:
    """Loyalty discount of 4% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_030(ctx) -> Decimal:
    """Regional adjustment of 5% for CA on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_031(ctx) -> Decimal:
    """Clearance discount of 6% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_032(ctx) -> Decimal:
    """Volume discount of 7% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_033(ctx) -> Decimal:
    """Loyalty discount of 8% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_034(ctx) -> Decimal:
    """Regional adjustment of 9% for DE on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_035(ctx) -> Decimal:
    """Clearance discount of 10% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_036(ctx) -> Decimal:
    """Volume discount of 2% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_037(ctx) -> Decimal:
    """Loyalty discount of 3% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_038(ctx) -> Decimal:
    """Regional adjustment of 4% for CA on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_039(ctx) -> Decimal:
    """Clearance discount of 5% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_040(ctx) -> Decimal:
    """Volume discount of 6% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_041(ctx) -> Decimal:
    """Loyalty discount of 7% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_042(ctx) -> Decimal:
    """Regional adjustment of 8% for DE on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_043(ctx) -> Decimal:
    """Clearance discount of 9% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_044(ctx) -> Decimal:
    """Volume discount of 10% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_045(ctx) -> Decimal:
    """Loyalty discount of 2% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_046(ctx) -> Decimal:
    """Regional adjustment of 3% for CA on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_047(ctx) -> Decimal:
    """Clearance discount of 4% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_048(ctx) -> Decimal:
    """Volume discount of 5% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_049(ctx) -> Decimal:
    """Loyalty discount of 6% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_050(ctx) -> Decimal:
    """Regional adjustment of 7% for DE on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_051(ctx) -> Decimal:
    """Clearance discount of 8% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_052(ctx) -> Decimal:
    """Volume discount of 9% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_053(ctx) -> Decimal:
    """Loyalty discount of 10% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_054(ctx) -> Decimal:
    """Regional adjustment of 2% for CA on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_055(ctx) -> Decimal:
    """Clearance discount of 3% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_056(ctx) -> Decimal:
    """Volume discount of 4% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_057(ctx) -> Decimal:
    """Loyalty discount of 5% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_058(ctx) -> Decimal:
    """Regional adjustment of 6% for DE on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_059(ctx) -> Decimal:
    """Clearance discount of 7% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_060(ctx) -> Decimal:
    """Volume discount of 8% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_061(ctx) -> Decimal:
    """Loyalty discount of 9% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_062(ctx) -> Decimal:
    """Regional adjustment of 10% for CA on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_063(ctx) -> Decimal:
    """Clearance discount of 2% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_064(ctx) -> Decimal:
    """Volume discount of 3% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_065(ctx) -> Decimal:
    """Loyalty discount of 4% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_066(ctx) -> Decimal:
    """Regional adjustment of 5% for DE on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_067(ctx) -> Decimal:
    """Clearance discount of 6% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_068(ctx) -> Decimal:
    """Volume discount of 7% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_069(ctx) -> Decimal:
    """Loyalty discount of 8% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_070(ctx) -> Decimal:
    """Regional adjustment of 9% for CA on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_071(ctx) -> Decimal:
    """Clearance discount of 10% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_072(ctx) -> Decimal:
    """Volume discount of 2% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_073(ctx) -> Decimal:
    """Loyalty discount of 3% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_074(ctx) -> Decimal:
    """Regional adjustment of 4% for DE on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_075(ctx) -> Decimal:
    """Clearance discount of 5% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_076(ctx) -> Decimal:
    """Volume discount of 6% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_077(ctx) -> Decimal:
    """Loyalty discount of 7% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_078(ctx) -> Decimal:
    """Regional adjustment of 8% for CA on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_079(ctx) -> Decimal:
    """Clearance discount of 9% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_080(ctx) -> Decimal:
    """Volume discount of 10% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_081(ctx) -> Decimal:
    """Loyalty discount of 2% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_082(ctx) -> Decimal:
    """Regional adjustment of 3% for DE on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_083(ctx) -> Decimal:
    """Clearance discount of 4% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_084(ctx) -> Decimal:
    """Volume discount of 5% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)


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


# --- more rules ------------------------------------------------------------

def rule_grocery_1_085(ctx) -> Decimal:
    """Loyalty discount of 6% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_086(ctx) -> Decimal:
    """Regional adjustment of 7% for CA on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_087(ctx) -> Decimal:
    """Clearance discount of 8% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_088(ctx) -> Decimal:
    """Volume discount of 9% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_089(ctx) -> Decimal:
    """Loyalty discount of 10% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_090(ctx) -> Decimal:
    """Regional adjustment of 2% for DE on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_091(ctx) -> Decimal:
    """Clearance discount of 3% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_092(ctx) -> Decimal:
    """Volume discount of 4% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_093(ctx) -> Decimal:
    """Loyalty discount of 5% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_094(ctx) -> Decimal:
    """Regional adjustment of 6% for CA on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_095(ctx) -> Decimal:
    """Clearance discount of 7% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_096(ctx) -> Decimal:
    """Volume discount of 8% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_097(ctx) -> Decimal:
    """Loyalty discount of 9% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_098(ctx) -> Decimal:
    """Regional adjustment of 10% for DE on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_099(ctx) -> Decimal:
    """Clearance discount of 2% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_100(ctx) -> Decimal:
    """Volume discount of 3% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_101(ctx) -> Decimal:
    """Loyalty discount of 4% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_102(ctx) -> Decimal:
    """Regional adjustment of 5% for CA on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_103(ctx) -> Decimal:
    """Clearance discount of 6% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_104(ctx) -> Decimal:
    """Volume discount of 7% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_105(ctx) -> Decimal:
    """Loyalty discount of 8% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_106(ctx) -> Decimal:
    """Regional adjustment of 9% for DE on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_107(ctx) -> Decimal:
    """Clearance discount of 10% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_108(ctx) -> Decimal:
    """Volume discount of 2% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_109(ctx) -> Decimal:
    """Loyalty discount of 3% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_110(ctx) -> Decimal:
    """Regional adjustment of 4% for CA on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_111(ctx) -> Decimal:
    """Clearance discount of 5% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_112(ctx) -> Decimal:
    """Volume discount of 6% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_113(ctx) -> Decimal:
    """Loyalty discount of 7% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_114(ctx) -> Decimal:
    """Regional adjustment of 8% for DE on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_115(ctx) -> Decimal:
    """Clearance discount of 9% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_0_116(ctx) -> Decimal:
    """Volume discount of 10% on apparel lines of 45+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "apparel":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 45:
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_1_117(ctx) -> Decimal:
    """Loyalty discount of 2% for standard-tier customers on furniture.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "standard":
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_2_118(ctx) -> Decimal:
    """Regional adjustment of 3% for CA on toys lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "toys":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_3_119(ctx) -> Decimal:
    """Clearance discount of 4% on books once 60+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 60:
        return _q(0)
    pct = _cap_discount(Decimal("4"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_0_120(ctx) -> Decimal:
    """Volume discount of 5% on electronics lines of 5+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "electronics":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 5:
        return _q(0)
    pct = _cap_discount(Decimal("5"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_1_121(ctx) -> Decimal:
    """Loyalty discount of 6% for silver-tier customers on grocery.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "silver":
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    pct = _cap_discount(Decimal("6"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_apparel_2_122(ctx) -> Decimal:
    """Regional adjustment of 7% for DE on apparel lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "DE":
        return _q(0)
    if ctx.get("category") != "apparel":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("7"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_furniture_3_123(ctx) -> Decimal:
    """Clearance discount of 8% on furniture once 20+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "furniture":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 20:
        return _q(0)
    pct = _cap_discount(Decimal("8"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_toys_0_124(ctx) -> Decimal:
    """Volume discount of 9% on toys lines of 25+ units.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("category") != "toys":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 25:
        return _q(0)
    pct = _cap_discount(Decimal("9"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_books_1_125(ctx) -> Decimal:
    """Loyalty discount of 10% for gold-tier customers on books.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("customer_tier") != "gold":
        return _q(0)
    if ctx.get("category") != "books":
        return _q(0)
    pct = _cap_discount(Decimal("10"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_electronics_2_126(ctx) -> Decimal:
    """Regional adjustment of 2% for CA on electronics lines.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if ctx.get("region") != "CA":
        return _q(0)
    if ctx.get("category") != "electronics":
        return _q(0)
    if ctx.get("is_clearance"):
        return _q(0)
    pct = _cap_discount(Decimal("2"))
    return _pct(ctx.get("subtotal", 0), pct)

def rule_grocery_3_127(ctx) -> Decimal:
    """Clearance discount of 3% on grocery once 40+ units move.

    Convention: returns a quantized Decimal; the percentage passes through
    _cap_discount() before use.
    """
    if not ctx.get("is_clearance"):
        return _q(0)
    if ctx.get("category") != "grocery":
        return _q(0)
    if int(ctx.get("quantity", 0)) < 40:
        return _q(0)
    pct = _cap_discount(Decimal("3"))
    return _pct(ctx.get("subtotal", 0), pct)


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


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------
# apply_rules() iterates this dict. A rule missing from here never runs.
RULES = {
    "electronics_0_000": rule_electronics_0_000,
    "grocery_1_001": rule_grocery_1_001,
    "apparel_2_002": rule_apparel_2_002,
    "furniture_3_003": rule_furniture_3_003,
    "toys_0_004": rule_toys_0_004,
    "books_1_005": rule_books_1_005,
    "electronics_2_006": rule_electronics_2_006,
    "grocery_3_007": rule_grocery_3_007,
    "apparel_0_008": rule_apparel_0_008,
    "furniture_1_009": rule_furniture_1_009,
    "toys_2_010": rule_toys_2_010,
    "books_3_011": rule_books_3_011,
    "electronics_0_012": rule_electronics_0_012,
    "grocery_1_013": rule_grocery_1_013,
    "apparel_2_014": rule_apparel_2_014,
    "furniture_3_015": rule_furniture_3_015,
    "toys_0_016": rule_toys_0_016,
    "books_1_017": rule_books_1_017,
    "electronics_2_018": rule_electronics_2_018,
    "grocery_3_019": rule_grocery_3_019,
    "apparel_0_020": rule_apparel_0_020,
    "furniture_1_021": rule_furniture_1_021,
    "toys_2_022": rule_toys_2_022,
    "books_3_023": rule_books_3_023,
    "electronics_0_024": rule_electronics_0_024,
    "grocery_1_025": rule_grocery_1_025,
    "apparel_2_026": rule_apparel_2_026,
    "furniture_3_027": rule_furniture_3_027,
    "toys_0_028": rule_toys_0_028,
    "books_1_029": rule_books_1_029,
    "electronics_2_030": rule_electronics_2_030,
    "grocery_3_031": rule_grocery_3_031,
    "apparel_0_032": rule_apparel_0_032,
    "furniture_1_033": rule_furniture_1_033,
    "toys_2_034": rule_toys_2_034,
    "books_3_035": rule_books_3_035,
    "electronics_0_036": rule_electronics_0_036,
    "grocery_1_037": rule_grocery_1_037,
    "apparel_2_038": rule_apparel_2_038,
    "furniture_3_039": rule_furniture_3_039,
    "toys_0_040": rule_toys_0_040,
    "books_1_041": rule_books_1_041,
    "electronics_2_042": rule_electronics_2_042,
    "grocery_3_043": rule_grocery_3_043,
    "apparel_0_044": rule_apparel_0_044,
    "furniture_1_045": rule_furniture_1_045,
    "toys_2_046": rule_toys_2_046,
    "books_3_047": rule_books_3_047,
    "electronics_0_048": rule_electronics_0_048,
    "grocery_1_049": rule_grocery_1_049,
    "apparel_2_050": rule_apparel_2_050,
    "furniture_3_051": rule_furniture_3_051,
    "toys_0_052": rule_toys_0_052,
    "books_1_053": rule_books_1_053,
    "electronics_2_054": rule_electronics_2_054,
    "grocery_3_055": rule_grocery_3_055,
    "apparel_0_056": rule_apparel_0_056,
    "furniture_1_057": rule_furniture_1_057,
    "toys_2_058": rule_toys_2_058,
    "books_3_059": rule_books_3_059,
    "electronics_0_060": rule_electronics_0_060,
    "grocery_1_061": rule_grocery_1_061,
    "apparel_2_062": rule_apparel_2_062,
    "furniture_3_063": rule_furniture_3_063,
    "toys_0_064": rule_toys_0_064,
    "books_1_065": rule_books_1_065,
    "electronics_2_066": rule_electronics_2_066,
    "grocery_3_067": rule_grocery_3_067,
    "apparel_0_068": rule_apparel_0_068,
    "furniture_1_069": rule_furniture_1_069,
    "toys_2_070": rule_toys_2_070,
    "books_3_071": rule_books_3_071,
    "electronics_0_072": rule_electronics_0_072,
    "grocery_1_073": rule_grocery_1_073,
    "apparel_2_074": rule_apparel_2_074,
    "furniture_3_075": rule_furniture_3_075,
    "toys_0_076": rule_toys_0_076,
    "books_1_077": rule_books_1_077,
    "electronics_2_078": rule_electronics_2_078,
    "grocery_3_079": rule_grocery_3_079,
    "apparel_0_080": rule_apparel_0_080,
    "furniture_1_081": rule_furniture_1_081,
    "toys_2_082": rule_toys_2_082,
    "books_3_083": rule_books_3_083,
    "electronics_0_084": rule_electronics_0_084,
    "grocery_1_085": rule_grocery_1_085,
    "apparel_2_086": rule_apparel_2_086,
    "furniture_3_087": rule_furniture_3_087,
    "toys_0_088": rule_toys_0_088,
    "books_1_089": rule_books_1_089,
    "electronics_2_090": rule_electronics_2_090,
    "grocery_3_091": rule_grocery_3_091,
    "apparel_0_092": rule_apparel_0_092,
    "furniture_1_093": rule_furniture_1_093,
    "toys_2_094": rule_toys_2_094,
    "books_3_095": rule_books_3_095,
    "electronics_0_096": rule_electronics_0_096,
    "grocery_1_097": rule_grocery_1_097,
    "apparel_2_098": rule_apparel_2_098,
    "furniture_3_099": rule_furniture_3_099,
    "toys_0_100": rule_toys_0_100,
    "books_1_101": rule_books_1_101,
    "electronics_2_102": rule_electronics_2_102,
    "grocery_3_103": rule_grocery_3_103,
    "apparel_0_104": rule_apparel_0_104,
    "furniture_1_105": rule_furniture_1_105,
    "toys_2_106": rule_toys_2_106,
    "books_3_107": rule_books_3_107,
    "electronics_0_108": rule_electronics_0_108,
    "grocery_1_109": rule_grocery_1_109,
    "apparel_2_110": rule_apparel_2_110,
    "furniture_3_111": rule_furniture_3_111,
    "toys_0_112": rule_toys_0_112,
    "books_1_113": rule_books_1_113,
    "electronics_2_114": rule_electronics_2_114,
    "grocery_3_115": rule_grocery_3_115,
    "apparel_0_116": rule_apparel_0_116,
    "furniture_1_117": rule_furniture_1_117,
    "toys_2_118": rule_toys_2_118,
    "books_3_119": rule_books_3_119,
    "electronics_0_120": rule_electronics_0_120,
    "grocery_1_121": rule_grocery_1_121,
    "apparel_2_122": rule_apparel_2_122,
    "furniture_3_123": rule_furniture_3_123,
    "toys_0_124": rule_toys_0_124,
    "books_1_125": rule_books_1_125,
    "electronics_2_126": rule_electronics_2_126,
    "grocery_3_127": rule_grocery_3_127,
}
