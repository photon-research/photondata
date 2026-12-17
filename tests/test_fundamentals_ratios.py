"""Tests for the derived ratio registry (spec §6, plan T4).

Hand-computed expectations for every registered ratio on small aligned Series,
plus positive-denominator NaN policy, topological resolution (incl. the ev
chain), cycle detection, currency-match closure, fields-table completeness, the
ROIC tax clamp, and the abs() handling for interest coverage / dividend yield.
"""
import numpy as np
import pandas as pd
import pytest

from photondata._fundamentals import ratios as R
from photondata._fundamentals.ratios import (
    REGISTRY,
    RatioSpec,
    _safe_div,
    derived,
    fundamental_fields_table,
    resolve_order,
)

IDX = pd.date_range("2020-01-01", periods=4, freq="D")


def S(*vals):
    idx = pd.date_range("2020-01-01", periods=len(vals), freq="D")
    return pd.Series(list(vals), index=idx, dtype="float64")


def _call(name, **series):
    """Invoke a registered ratio func by declared-input order."""
    spec = REGISTRY[name]
    args = [series[inp] for inp in spec.inputs]
    return spec.func(*args)


def assert_series(actual, expected):
    pd.testing.assert_series_equal(
        actual.astype("float64"),
        pd.Series(expected, index=IDX, dtype="float64"),
        check_names=False,
    )


# ── _safe_div policy ─────────────────────────────────────────────────────────
def test_safe_div_zero_denominator_is_nan():
    out = _safe_div(S(10, 10, 10, 10), S(2, 0, 5, -4))
    assert_series(out, [5.0, np.nan, 2.0, -2.5])


def test_safe_div_positive_denominator_nans_zero_and_negative():
    out = _safe_div(S(10, 10, 10, 10), S(2, 0, -5, 4), positive_den=True)
    assert_series(out, [5.0, np.nan, np.nan, 2.5])


# ── valuation ────────────────────────────────────────────────────────────────
def test_ev_components_and_fallback():
    # F9 semantics:
    # row0: all components present -> 1000 + 100 + 400 - 300 = 1200
    # row1: only cash null (std/ltd present) -> component treated as 0, NOT the
    #       net_debt fallback: 1000 + 100 + 400 - 0 = 1500
    # row2: net_debt null but components present -> components path 1200
    # row3: full components -> 1200
    out = _call(
        "ev",
        market_cap=S(1000, 1000, 1000, 1000),
        short_term_debt=S(100, 100, 100, 100),
        long_term_debt=S(400, 400, 400, 400),
        cash_and_short_term_investments=S(300, np.nan, 300, 300),
        net_debt=S(250, 250, np.nan, 250),
    )
    assert_series(out, [1200.0, 1500.0, 1200.0, 1200.0])


def test_ev_fallback_only_when_all_components_missing():
    # F9: net_debt fallback used ONLY when std/ltd/csi are ALL null.
    # row0: all three missing -> fallback market_cap + net_debt = 1000 + 250
    # row1: all three missing, net_debt also null -> NaN
    # row2: only std present -> components path: 1000 + 100 + 0 - 0 = 1100
    # row3: market_cap missing -> NaN even though components present
    out = _call(
        "ev",
        market_cap=S(1000, 1000, 1000, np.nan),
        short_term_debt=S(np.nan, np.nan, 100, 100),
        long_term_debt=S(np.nan, np.nan, np.nan, 400),
        cash_and_short_term_investments=S(np.nan, np.nan, np.nan, 300),
        net_debt=S(250, np.nan, 999, 250),
    )
    assert_series(out, [1250.0, np.nan, 1100.0, np.nan])


def test_pe_ttm():
    out = _call("pe_ttm", market_cap=S(2000, 2000, 2000, 2000),
                net_income_ttm=S(100, 0, -50, 200))
    # positive denominator: 0 and -50 -> NaN
    assert_series(out, [20.0, np.nan, np.nan, 10.0])


def test_earnings_yield_ttm():
    out = _call("earnings_yield_ttm", net_income_ttm=S(100, 100, 100, 100),
                market_cap=S(2000, 0, -1, 1000))
    assert_series(out, [0.05, np.nan, np.nan, 0.1])


def test_pb():
    out = _call("pb", market_cap=S(3000, 3000, 3000, 3000),
                total_equity=S(1000, 0, -500, 1500))
    assert_series(out, [3.0, np.nan, np.nan, 2.0])


def test_ps_ttm():
    out = _call("ps_ttm", market_cap=S(4000, 4000, 4000, 4000),
                revenue_ttm=S(2000, 0, -1, 1000))
    assert_series(out, [2.0, np.nan, np.nan, 4.0])


def test_pcf_ttm():
    out = _call("pcf_ttm", market_cap=S(1200, 1200, 1200, 1200),
                operating_cash_flow_ttm=S(300, 0, -100, 600))
    assert_series(out, [4.0, np.nan, np.nan, 2.0])


def test_pfcf_ttm():
    out = _call("pfcf_ttm", market_cap=S(900, 900, 900, 900),
                free_cash_flow_ttm=S(300, 0, -100, 450))
    assert_series(out, [3.0, np.nan, np.nan, 2.0])


def test_ev_ebitda_ttm():
    out = _call("ev_ebitda_ttm", ev=S(2400, 2400, 2400, 2400),
                ebitda_ttm=S(600, 0, -300, 1200))
    assert_series(out, [4.0, np.nan, np.nan, 2.0])


def test_ev_sales_ttm():
    out = _call("ev_sales_ttm", ev=S(3000, 3000, 3000, 3000),
                revenue_ttm=S(1500, 0, -1, 1000))
    assert_series(out, [2.0, np.nan, np.nan, 3.0])


def test_ev_fcf_ttm():
    out = _call("ev_fcf_ttm", ev=S(2000, 2000, 2000, 2000),
                free_cash_flow_ttm=S(500, 0, -100, 1000))
    assert_series(out, [4.0, np.nan, np.nan, 2.0])


def test_dividend_yield_ttm_uses_abs():
    # dividends stored negative (vendor sign); magnitude taken.
    out = _call("dividend_yield_ttm", dividends_paid_ttm=S(-100, -100, -100, -100),
                market_cap=S(2000, 0, -1, 1000))
    assert_series(out, [0.05, np.nan, np.nan, 0.1])


def test_payout_ratio_ttm_uses_abs():
    out = _call("payout_ratio_ttm", dividends_paid_ttm=S(-50, -50, -50, -50),
                net_income_ttm=S(200, 0, -100, 100))
    assert_series(out, [0.25, np.nan, np.nan, 0.5])


# ── profitability ────────────────────────────────────────────────────────────
def test_gross_margin_ttm():
    out = _call("gross_margin_ttm", gross_profit_ttm=S(400, 400, 400, 400),
                revenue_ttm=S(1000, 0, -1, 800))
    assert_series(out, [0.4, np.nan, np.nan, 0.5])


def test_operating_margin_ttm():
    out = _call("operating_margin_ttm", operating_income_ttm=S(200, 200, 200, 200),
                revenue_ttm=S(1000, 0, -1, 500))
    assert_series(out, [0.2, np.nan, np.nan, 0.4])


def test_net_margin_ttm():
    out = _call("net_margin_ttm", net_income_ttm=S(100, 100, 100, 100),
                revenue_ttm=S(1000, 0, -1, 400))
    assert_series(out, [0.1, np.nan, np.nan, 0.25])


def test_fcf_margin_ttm():
    out = _call("fcf_margin_ttm", free_cash_flow_ttm=S(150, 150, 150, 150),
                revenue_ttm=S(1000, 0, -1, 300))
    assert_series(out, [0.15, np.nan, np.nan, 0.5])


def test_roe_ttm():
    out = _call("roe_ttm", net_income_ttm=S(120, 120, 120, 120),
                total_equity=S(1000, 0, -500, 600))
    assert_series(out, [0.12, np.nan, np.nan, 0.2])


def test_roa_ttm():
    out = _call("roa_ttm", net_income_ttm=S(80, 80, 80, 80),
                total_assets=S(1000, 0, -1, 400))
    assert_series(out, [0.08, np.nan, np.nan, 0.2])


def test_roic_ttm_basic():
    # tax_rate = 100/400 = 0.25 -> nopat = 400*0.75 = 300
    # invested capital = 1000 + 100 + 400 - 100 = 1400 -> 300/1400
    out = _call(
        "roic_ttm",
        ebit_ttm=S(400, 400, 400, 400),
        income_tax_expense_ttm=S(100, 100, 100, 100),
        pretax_income_ttm=S(400, 400, 400, 400),
        total_equity=S(1000, 1000, 1000, 1000),
        short_term_debt=S(100, 100, 100, 100),
        long_term_debt=S(400, 400, 400, 400),
        cash=S(100, 100, 100, 100),
    )
    val = 300.0 / 1400.0
    assert_series(out, [val, val, val, val])


def test_roic_ttm_tax_clamp_and_zero_pretax():
    # row0: tax/pretax = 300/400 = 0.75 -> clamp to 0.5 -> nopat=200*0.5=100
    # row1: tax/pretax negative (-40/400) -> clamp to 0.0 -> nopat=200
    # row2: pretax=0 -> tax_rate 0 -> nopat=200
    # invested capital = 500 + 0 + 0 - 0 = 500 all rows
    out = _call(
        "roic_ttm",
        ebit_ttm=S(200, 200, 200, 200),
        income_tax_expense_ttm=S(300, -40, 50, 60),
        pretax_income_ttm=S(400, 400, 0, 300),
        total_equity=S(500, 500, 500, 500),
        short_term_debt=S(0, 0, 0, 0),
        long_term_debt=S(0, 0, 0, 0),
        cash=S(0, 0, 0, 0),
    )
    # row3: tax_rate = 60/300 = 0.2 -> nopat = 200*0.8 = 160
    assert_series(out, [100.0 / 500, 200.0 / 500, 200.0 / 500, 160.0 / 500])


def test_roic_ttm_nonpositive_invested_capital_is_nan():
    out = _call(
        "roic_ttm",
        ebit_ttm=S(200, 200),
        income_tax_expense_ttm=S(0, 0),
        pretax_income_ttm=S(100, 100),
        total_equity=S(-100, 0),
        short_term_debt=S(0, 0),
        long_term_debt=S(0, 0),
        cash=S(0, 0),
    )
    # invested capital -100 and 0 -> both NaN (positive denominator)
    pd.testing.assert_series_equal(
        out.astype("float64"),
        pd.Series([np.nan, np.nan], index=out.index, dtype="float64"),
        check_names=False,
    )


# ── growth ───────────────────────────────────────────────────────────────────
def test_revenue_growth_yoy():
    # (120-100)/100 = 0.2 ; prior 0 -> NaN ; prior negative uses |prior|
    out = _call("revenue_growth_yoy", revenue=S(120, 100, 80, 90),
                revenue_yoy=S(100, 0, -100, 100))
    # row2: (80 - (-100))/100 = 180/100 = 1.8 ; row3: (90-100)/100 = -0.1
    assert_series(out, [0.2, np.nan, 1.8, -0.1])


def test_eps_growth_yoy():
    out = _call("eps_growth_yoy", eps_actual=S(2.2, 2.0, 1.0, 1.0),
                eps_actual_yoy=S(2.0, 0, 2.0, -2.0))
    # row3: (1 - (-2))/2 = 1.5
    assert_series(out, [(2.2 - 2.0) / 2.0, np.nan, (1.0 - 2.0) / 2.0, 1.5])


def test_net_income_growth_yoy():
    out = _call("net_income_growth_yoy", net_income=S(150, 100, 100, 100),
                net_income_yoy=S(100, 0, 200, -50))
    assert_series(out, [0.5, np.nan, -0.5, (100 - (-50)) / 50.0])


def test_revenue_growth_ttm_yoy():
    out = _call("revenue_growth_ttm_yoy", revenue_ttm=S(440, 400, 400, 400),
                revenue_ttm_yoy=S(400, 0, 500, -100))
    assert_series(out, [0.1, np.nan, -0.2, (400 - (-100)) / 100.0])


# ── leverage & liquidity ─────────────────────────────────────────────────────
def test_debt_to_equity():
    out = _call("debt_to_equity", short_term_debt=S(100, 100, 100, 100),
                long_term_debt=S(400, 400, 400, 400),
                total_equity=S(1000, 0, -500, 250))
    assert_series(out, [0.5, np.nan, np.nan, 2.0])


def test_net_debt_to_ebitda_ttm():
    out = _call("net_debt_to_ebitda_ttm", net_debt=S(600, 600, 600, 600),
                ebitda_ttm=S(300, 0, -100, 1200))
    assert_series(out, [2.0, np.nan, np.nan, 0.5])


def test_current_ratio():
    out = _call("current_ratio", current_assets=S(200, 200, 200, 200),
                current_liabilities=S(100, 0, -50, 400))
    assert_series(out, [2.0, np.nan, np.nan, 0.5])


def test_quick_ratio():
    # (current_assets - inventory) / current_liabilities
    out = _call("quick_ratio", current_assets=S(300, 300, 300, 300),
                inventory=S(100, 100, 100, 100),
                current_liabilities=S(200, 0, -1, 100))
    assert_series(out, [1.0, np.nan, np.nan, 2.0])


def test_interest_coverage_ttm_uses_abs():
    # interest expense stored negative -> magnitude in denominator
    out = _call("interest_coverage_ttm", ebit_ttm=S(500, 500, 500, 500),
                interest_expense_ttm=S(-100, 0, -250, -50))
    assert_series(out, [5.0, np.nan, 2.0, 10.0])


# ── per-share & misc ─────────────────────────────────────────────────────────
def test_eps_ttm_passthrough():
    out = _call("eps_ttm", eps_actual_ttm=S(1.0, 2.0, np.nan, 4.0))
    assert_series(out, [1.0, 2.0, np.nan, 4.0])


def test_book_value_per_share():
    out = _call("book_value_per_share", total_equity=S(1000, 1000, 1000, 1000),
                shares_outstanding=S(100, 0, -50, 200))
    assert_series(out, [10.0, np.nan, np.nan, 5.0])


def test_sales_per_share_ttm():
    out = _call("sales_per_share_ttm", revenue_ttm=S(2000, 2000, 2000, 2000),
                shares_outstanding=S(100, 0, -1, 200))
    assert_series(out, [20.0, np.nan, np.nan, 10.0])


def test_fcf_per_share_ttm():
    out = _call("fcf_per_share_ttm", free_cash_flow_ttm=S(500, 500, 500, 500),
                shares_outstanding=S(100, 0, -1, 250))
    assert_series(out, [5.0, np.nan, np.nan, 2.0])


def test_asset_turnover_ttm():
    out = _call("asset_turnover_ttm", revenue_ttm=S(800, 800, 800, 800),
                total_assets=S(400, 0, -1, 1600))
    assert_series(out, [2.0, np.nan, np.nan, 0.5])


# ── positive-denominator flag coverage ───────────────────────────────────────
POSITIVE_DEN_RATIOS = {
    "pe_ttm", "ps_ttm", "pb", "pcf_ttm", "pfcf_ttm", "ev_ebitda_ttm",
    "ev_sales_ttm", "ev_fcf_ttm", "net_debt_to_ebitda_ttm",
    "interest_coverage_ttm", "payout_ratio_ttm",
}


def test_plan_positive_denominator_ratios_flagged():
    for name in POSITIVE_DEN_RATIOS:
        assert REGISTRY[name].positive_denominator is True, name


# ── topological resolution ───────────────────────────────────────────────────
def test_resolve_order_ev_chain():
    order = resolve_order(["ev_ebitda_ttm"])
    # market_cap before ev before ev_ebitda_ttm
    assert order.index("market_cap") < order.index("ev")
    assert order.index("ev") < order.index("ev_ebitda_ttm")


def test_resolve_order_dependencies_before_dependents():
    order = resolve_order(list(REGISTRY.keys()))
    pos = {n: i for i, n in enumerate(order)}
    for name, spec in REGISTRY.items():
        for inp in spec.inputs:
            if inp in REGISTRY:
                assert pos[inp] < pos[name], (inp, name)


def test_resolve_order_ignores_non_members():
    order = resolve_order(["pe_ttm", "close_raw", "total_equity"])
    assert "close_raw" not in order
    assert "total_equity" not in order
    assert "market_cap" in order and "pe_ttm" in order


def test_resolve_order_covers_full_registry_without_error():
    order = resolve_order(list(REGISTRY.keys()))
    assert set(order) == set(REGISTRY.keys())


# ── cycle detection ──────────────────────────────────────────────────────────
def test_cycle_detection_in_resolve_order():
    saved = dict(REGISTRY)
    try:
        REGISTRY["_cyc_a"] = RatioSpec("_cyc_a", ("_cyc_b",), lambda x: x)
        REGISTRY["_cyc_b"] = RatioSpec("_cyc_b", ("_cyc_a",), lambda x: x)
        with pytest.raises(ValueError, match="cycle"):
            resolve_order(["_cyc_a"])
    finally:
        REGISTRY.clear()
        REGISTRY.update(saved)


def test_cycle_detection_in_input_closure():
    saved = dict(REGISTRY)
    try:
        REGISTRY["_cyc_a"] = RatioSpec("_cyc_a", ("_cyc_b",), lambda x: x)
        REGISTRY["_cyc_b"] = RatioSpec("_cyc_b", ("_cyc_a",), lambda x: x)
        with pytest.raises(ValueError, match="cycle"):
            R._input_closure("_cyc_a")
    finally:
        REGISTRY.clear()
        REGISTRY.update(saved)


# ── needs_currency_match closure ─────────────────────────────────────────────
def test_needs_currency_match_market_cap_touchers():
    # direct market_cap
    assert REGISTRY["pe_ttm"].needs_currency_match is True
    assert REGISTRY["dividend_yield_ttm"].needs_currency_match is True
    assert REGISTRY["market_cap"].needs_currency_match is True
    # via ev (derived-on-derived closure)
    assert REGISTRY["ev"].needs_currency_match is True
    assert REGISTRY["ev_ebitda_ttm"].needs_currency_match is True
    assert REGISTRY["ev_sales_ttm"].needs_currency_match is True
    assert REGISTRY["ev_fcf_ttm"].needs_currency_match is True


def test_needs_currency_match_non_touchers():
    for name in ("current_ratio", "quick_ratio", "roe_ttm", "roa_ttm",
                 "debt_to_equity", "gross_margin_ttm", "revenue_growth_yoy",
                 "eps_ttm", "book_value_per_share", "interest_coverage_ttm",
                 "roic_ttm", "net_debt_to_ebitda_ttm"):
        assert REGISTRY[name].needs_currency_match is False, name


# ── fields table completeness ────────────────────────────────────────────────
def test_fields_table_lists_every_ratio_and_base_field():
    tbl = fundamental_fields_table()
    names = set(tbl["name"])
    # every registry member present
    assert set(REGISTRY.keys()) <= names
    # every canonical base field present
    assert set(R._CANONICAL_FIELDS) <= names


def test_fields_table_kinds_and_flags():
    tbl = fundamental_fields_table().set_index("name")
    assert tbl.loc["market_cap", "kind"] == "engine"
    assert tbl.loc["pe_ttm", "kind"] == "ratio"
    assert tbl.loc["revenue", "kind"] == "base"
    assert tbl.loc["pe_ttm", "positive_denominator"] == True  # noqa: E712
    assert tbl.loc["pe_ttm", "needs_currency_match"] == True  # noqa: E712
    assert tbl.loc["revenue", "positive_denominator"] == False  # noqa: E712
    # ratio inputs recorded
    assert tbl.loc["pe_ttm", "inputs"] == "market_cap,net_income_ttm"


def test_fields_table_ratio_count_matches_registry():
    tbl = fundamental_fields_table()
    ratio_rows = tbl[tbl["kind"].isin(["ratio", "engine"])]
    assert len(ratio_rows) == len(REGISTRY)


# ── every ratio has a callable except engine-provided market_cap ─────────────
def test_registry_func_presence():
    for name, spec in REGISTRY.items():
        if name == "market_cap":
            assert spec.func is None
        else:
            assert callable(spec.func), name
