"""Derived ratio registry for the fundamentals subsystem (spec §6).

Pure module: NO import of ``engine.py`` or ``store.py``. Ratio functions take
aligned pandas Series (all sharing one index) and return a Series on that same
index. The engine resolves every declared input name to a Series and feeds them
positionally in ``RatioSpec.inputs`` order.

Frozen interface (see docs/plans/2026-07-28-fundamentals-v1-implementation.md):

    RatioSpec(name, inputs, func, positive_denominator, needs_currency_match)
    REGISTRY: dict[str, RatioSpec]
    def derived(name, inputs, *, positive_denominator=False)
    def resolve_order(names) -> list[str]        # topo over REGISTRY; cycle -> error
    def fundamental_fields_table() -> pd.DataFrame

Input names the ENGINE must provide (this module never fetches them):

- Base statement fields, MRQ resolved (the ``_CANONICAL_FIELDS`` names below,
  which mirror ``photondata._fundamentals.fields.EODHD_FIELD_MAP`` plus
  ``eps_actual``): e.g. ``total_equity``, ``inventory``, ``shares_outstanding``.
- Suffixed derived views of any base field:
  ``<field>_ttm`` (4-quarter consecutive sum), ``<field>_yoy`` (same-quarter
  prior-year value), ``<field>_ttm_yoy`` (prior-year TTM value).
- Ratio-function ``shares_outstanding`` inputs are on the date-D share basis
  (the engine applies the same split factor as for market cap). Direct base-field
  reads retain the vendor snapshot-basis count.
- ``close_raw`` — unadjusted daily close from the bars store.
- ``market_cap`` — computed BY THE ENGINE (needs the splits series to correct
  the share count): ``close_raw(D) × shares_outstanding(MRQ) × split_factor``.
  It is registered here only as an engine-provided input NAME (a ``RatioSpec``
  with ``func=None``), NOT a ratio with a formula, because it cannot be computed
  from aligned Series alone.

``ev`` IS a derived ratio (it has a pure func over already-resolved Series):
``market_cap + short_term_debt + long_term_debt − cash_and_short_term_investments``
with a fallback to ``market_cap + net_debt`` when the debt/cash components are
null. Derived-on-derived (e.g. ``ev`` → ``ev_ebitda_ttm``) is supported by
``resolve_order``.

``needs_currency_match`` is auto-computed True for any ratio whose input closure
(through derived-on-derived edges) touches ``market_cap`` or ``ev``. The engine
uses it to fail closed (NaN) on statement/trading currency mismatch (spec §6).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field as _dc_field
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger("flexdata")

# ── canonical base fields ────────────────────────────────────────────────────
# fields.py is authoritative once merged; we import EODHD_FIELD_MAP from it when
# available and fall back to a local list (spec §5) otherwise. ``eps_actual`` is
# parsed separately from the earnings section in fields.py (not in the map), so
# it is added explicitly.
try:  # pragma: no cover - exercised whichever branch fields.py availability hits
    from photondata._fundamentals.fields import EODHD_FIELD_MAP as _EODHD_FIELD_MAP

    _CANONICAL_FIELDS: tuple[str, ...] = tuple(_EODHD_FIELD_MAP.keys()) + ("eps_actual",)
except Exception:  # fields.py not importable yet: keep spec §5 names locally.
    _CANONICAL_FIELDS = (
        # Income statement (flow)
        "revenue", "cost_of_revenue", "gross_profit", "operating_income",
        "ebitda", "ebit", "net_income", "interest_expense",
        "income_tax_expense", "pretax_income", "rnd_expense",
        # Balance sheet (stock)
        "total_assets", "total_liabilities", "total_equity", "current_assets",
        "current_liabilities", "cash", "cash_and_short_term_investments",
        "short_term_investments", "inventory", "receivables",
        "short_term_debt", "long_term_debt", "net_debt", "shares_outstanding",
        "goodwill", "intangibles",
        # Cash flow (flow)
        "operating_cash_flow", "capex", "free_cash_flow", "dividends_paid",
        "depreciation",
        # Earnings
        "eps_actual",
    )

# Engine-provided input name that is not a base statement field and not a pure
# ratio: market_cap needs splits data, so the engine computes it.
_MARKET_CAP = "market_cap"


# ── registry data model ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class RatioSpec:
    """One registry entry.

    ``func`` is None for engine-provided inputs (only ``market_cap`` in v1);
    all real ratios carry a pure callable over aligned Series.
    ``needs_currency_match`` is filled in by ``_finalize_currency_flags`` after
    the whole registry is built (closure over derived-on-derived edges).
    """

    name: str
    inputs: tuple[str, ...]
    func: Optional[Callable[..., pd.Series]]
    positive_denominator: bool = False
    needs_currency_match: bool = False


REGISTRY: dict[str, RatioSpec] = {}


def derived(name: str, inputs: Sequence[str], *,
            positive_denominator: bool = False):
    """Decorator registering ``func`` as ratio ``name`` with declared ``inputs``.

    ``needs_currency_match`` is left False here and finalized (as a closure over
    market_cap/ev) once every ratio is registered.
    """

    def _register(func: Callable[..., pd.Series]) -> Callable[..., pd.Series]:
        if name in REGISTRY:
            raise ValueError(f"ratio already registered: {name!r}")
        REGISTRY[name] = RatioSpec(
            name=name,
            inputs=tuple(inputs),
            func=func,
            positive_denominator=positive_denominator,
        )
        return func

    return _register


# ── shared numeric helpers ───────────────────────────────────────────────────
def _safe_div(num: pd.Series, den: pd.Series, *,
              positive_den: bool = False) -> pd.Series:
    """Element-wise ``num / den`` with the spec NaN policies.

    - Denominators equal to 0 always give NaN (never ±inf).
    - When ``positive_den`` is True, denominators ``<= 0`` give NaN too
      (spec §6: positive_denominator ratios).
    """
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    if positive_den:
        bad = ~(den > 0)
    else:
        bad = den == 0
    safe_den = den.where(~bad)
    out = num / safe_den
    out = out.where(~bad)
    return out


# ── market_cap: engine-provided input (registered, func=None) ────────────────
# Not a ratio with a formula; the engine supplies the Series by this name.
REGISTRY[_MARKET_CAP] = RatioSpec(
    name=_MARKET_CAP,
    inputs=("close_raw", "shares_outstanding"),  # documentary; engine computes it
    func=None,
    positive_denominator=False,
)


# ── valuation ────────────────────────────────────────────────────────────────
def _total_debt(short_term_debt, long_term_debt):
    """One known leg is enough; two unknown legs do not mean zero debt."""
    return (short_term_debt.fillna(0.0) + long_term_debt.fillna(0.0)).where(
        short_term_debt.notna() | long_term_debt.notna())


@derived("ev",
         inputs=("market_cap", "short_term_debt", "long_term_debt",
                 "cash_and_short_term_investments", "net_debt"))
def ev(market_cap, short_term_debt, long_term_debt,
       cash_and_short_term_investments, net_debt):
    """Enterprise value (spec §6).

    Components path: ``market_cap + short_term_debt + long_term_debt −
    cash_and_short_term_investments``. When ``market_cap`` is present, a missing
    debt leg is treated as 0 only when the other leg is known; both missing
    debt legs leave debt unknown. Missing cash counts as 0. The
    ``market_cap + net_debt`` fallback is used only when ALL THREE components
    (std / ltd / csi) are null — otherwise the components path stands (F9).
    """
    mc = pd.to_numeric(market_cap, errors="coerce")
    std = pd.to_numeric(short_term_debt, errors="coerce")
    ltd = pd.to_numeric(long_term_debt, errors="coerce")
    csi = pd.to_numeric(cash_and_short_term_investments, errors="coerce")
    nd = pd.to_numeric(net_debt, errors="coerce")

    all_components_missing = std.isna() & ltd.isna() & csi.isna()
    components = mc + _total_debt(std, ltd) - csi.fillna(0.0)
    # NaN out rows where market_cap itself is missing (component fills cannot
    # rescue a missing market cap).
    components = components.where(mc.notna())
    fallback = mc + nd
    # Fallback only where ALL components are missing (or the components path is
    # itself NaN, e.g. missing market_cap).
    return components.where(~all_components_missing, fallback)


@derived("pe_ttm", inputs=("market_cap", "net_income_ttm"),
         positive_denominator=True)
def pe_ttm(market_cap, net_income_ttm):
    return _safe_div(market_cap, net_income_ttm, positive_den=True)


@derived("earnings_yield_ttm", inputs=("net_income_ttm", "market_cap"),
         positive_denominator=True)
def earnings_yield_ttm(net_income_ttm, market_cap):
    return _safe_div(net_income_ttm, market_cap, positive_den=True)


@derived("pb", inputs=("market_cap", "total_equity"),
         positive_denominator=True)
def pb(market_cap, total_equity):
    return _safe_div(market_cap, total_equity, positive_den=True)


@derived("ps_ttm", inputs=("market_cap", "revenue_ttm"),
         positive_denominator=True)
def ps_ttm(market_cap, revenue_ttm):
    return _safe_div(market_cap, revenue_ttm, positive_den=True)


@derived("pcf_ttm", inputs=("market_cap", "operating_cash_flow_ttm"),
         positive_denominator=True)
def pcf_ttm(market_cap, operating_cash_flow_ttm):
    return _safe_div(market_cap, operating_cash_flow_ttm, positive_den=True)


@derived("pfcf_ttm", inputs=("market_cap", "free_cash_flow_ttm"),
         positive_denominator=True)
def pfcf_ttm(market_cap, free_cash_flow_ttm):
    return _safe_div(market_cap, free_cash_flow_ttm, positive_den=True)


@derived("ev_ebitda_ttm", inputs=("ev", "ebitda_ttm"),
         positive_denominator=True)
def ev_ebitda_ttm(ev, ebitda_ttm):
    return _safe_div(ev, ebitda_ttm, positive_den=True)


@derived("ev_sales_ttm", inputs=("ev", "revenue_ttm"),
         positive_denominator=True)
def ev_sales_ttm(ev, revenue_ttm):
    return _safe_div(ev, revenue_ttm, positive_den=True)


@derived("ev_fcf_ttm", inputs=("ev", "free_cash_flow_ttm"),
         positive_denominator=True)
def ev_fcf_ttm(ev, free_cash_flow_ttm):
    return _safe_div(ev, free_cash_flow_ttm, positive_den=True)


@derived("dividend_yield_ttm", inputs=("dividends_paid_ttm", "market_cap"),
         positive_denominator=True)
def dividend_yield_ttm(dividends_paid_ttm, market_cap):
    """|dividends_paid|_ttm / market_cap (spec §6). dividends_paid is stored
    with the vendor sign, so magnitude is taken here."""
    num = pd.to_numeric(dividends_paid_ttm, errors="coerce").abs()
    return _safe_div(num, market_cap, positive_den=True)


@derived("payout_ratio_ttm", inputs=("dividends_paid_ttm", "net_income_ttm"),
         positive_denominator=True)
def payout_ratio_ttm(dividends_paid_ttm, net_income_ttm):
    """|dividends_paid|_ttm / net_income_ttm (positive denominator)."""
    num = pd.to_numeric(dividends_paid_ttm, errors="coerce").abs()
    return _safe_div(num, net_income_ttm, positive_den=True)


# ── profitability ────────────────────────────────────────────────────────────
@derived("gross_margin_ttm", inputs=("gross_profit_ttm", "revenue_ttm"),
         positive_denominator=True)
def gross_margin_ttm(gross_profit_ttm, revenue_ttm):
    return _safe_div(gross_profit_ttm, revenue_ttm, positive_den=True)


@derived("operating_margin_ttm", inputs=("operating_income_ttm", "revenue_ttm"),
         positive_denominator=True)
def operating_margin_ttm(operating_income_ttm, revenue_ttm):
    return _safe_div(operating_income_ttm, revenue_ttm, positive_den=True)


@derived("net_margin_ttm", inputs=("net_income_ttm", "revenue_ttm"),
         positive_denominator=True)
def net_margin_ttm(net_income_ttm, revenue_ttm):
    return _safe_div(net_income_ttm, revenue_ttm, positive_den=True)


@derived("fcf_margin_ttm", inputs=("free_cash_flow_ttm", "revenue_ttm"),
         positive_denominator=True)
def fcf_margin_ttm(free_cash_flow_ttm, revenue_ttm):
    return _safe_div(free_cash_flow_ttm, revenue_ttm, positive_den=True)


@derived("roe_ttm", inputs=("net_income_ttm", "total_equity"),
         positive_denominator=True)
def roe_ttm(net_income_ttm, total_equity):
    """net_income_ttm / total_equity (MRQ ending balance, spec §6)."""
    return _safe_div(net_income_ttm, total_equity, positive_den=True)


@derived("roa_ttm", inputs=("net_income_ttm", "total_assets"),
         positive_denominator=True)
def roa_ttm(net_income_ttm, total_assets):
    return _safe_div(net_income_ttm, total_assets, positive_den=True)


@derived("roic_ttm",
         inputs=("ebit_ttm", "income_tax_expense_ttm", "pretax_income_ttm",
                 "total_equity", "short_term_debt", "long_term_debt", "cash"),
         positive_denominator=True)
def roic_ttm(ebit_ttm, income_tax_expense_ttm, pretax_income_ttm,
             total_equity, short_term_debt, long_term_debt, cash):
    """Documented approximation (spec §6):

    ``ebit_ttm × (1 − tax_rate)`` over invested capital
    ``total_equity + short_term_debt + long_term_debt − cash``, where
    ``tax_rate = income_tax_expense_ttm / pretax_income_ttm`` clamped to
    [0, 0.5]. Invested capital is the positive-denominator here.
    """
    ebit = pd.to_numeric(ebit_ttm, errors="coerce")
    tax = pd.to_numeric(income_tax_expense_ttm, errors="coerce")
    pretax = pd.to_numeric(pretax_income_ttm, errors="coerce")
    te = pd.to_numeric(total_equity, errors="coerce")
    std = pd.to_numeric(short_term_debt, errors="coerce")
    ltd = pd.to_numeric(long_term_debt, errors="coerce")
    csh = pd.to_numeric(cash, errors="coerce")
    # tax_rate = tax / pretax; undefined (pretax == 0) -> 0; clamp to [0, 0.5].
    tax_rate = tax / pretax.where(pretax != 0)
    tax_rate = tax_rate.where(pretax != 0, 0.0).clip(lower=0.0, upper=0.5)
    nopat = ebit * (1.0 - tax_rate)
    invested_capital = te + _total_debt(std, ltd) - csh
    return _safe_div(nopat, invested_capital, positive_den=True)


# ── growth ───────────────────────────────────────────────────────────────────
@derived("revenue_growth_yoy", inputs=("revenue", "revenue_yoy"))
def revenue_growth_yoy(revenue, revenue_yoy):
    """(revenue − revenue_prior_year) / |revenue_prior_year| (spec §6).

    Uses the same-quarter prior-year value. Denominator zero -> NaN; magnitude
    keeps the growth sign correct when the base is negative.
    """
    cur = pd.to_numeric(revenue, errors="coerce")
    prior = pd.to_numeric(revenue_yoy, errors="coerce")
    return _safe_div(cur - prior, prior.abs())


@derived("eps_growth_yoy", inputs=("eps_actual", "eps_actual_yoy"))
def eps_growth_yoy(eps_actual, eps_actual_yoy):
    cur = pd.to_numeric(eps_actual, errors="coerce")
    prior = pd.to_numeric(eps_actual_yoy, errors="coerce")
    return _safe_div(cur - prior, prior.abs())


@derived("net_income_growth_yoy", inputs=("net_income", "net_income_yoy"))
def net_income_growth_yoy(net_income, net_income_yoy):
    cur = pd.to_numeric(net_income, errors="coerce")
    prior = pd.to_numeric(net_income_yoy, errors="coerce")
    return _safe_div(cur - prior, prior.abs())


@derived("revenue_growth_ttm_yoy", inputs=("revenue_ttm", "revenue_ttm_yoy"))
def revenue_growth_ttm_yoy(revenue_ttm, revenue_ttm_yoy):
    cur = pd.to_numeric(revenue_ttm, errors="coerce")
    prior = pd.to_numeric(revenue_ttm_yoy, errors="coerce")
    return _safe_div(cur - prior, prior.abs())


# ── leverage & liquidity ─────────────────────────────────────────────────────
@derived("debt_to_equity", inputs=("short_term_debt", "long_term_debt",
                                    "total_equity"),
         positive_denominator=True)
def debt_to_equity(short_term_debt, long_term_debt, total_equity):
    std = pd.to_numeric(short_term_debt, errors="coerce")
    ltd = pd.to_numeric(long_term_debt, errors="coerce")
    return _safe_div(_total_debt(std, ltd), total_equity, positive_den=True)


@derived("net_debt_to_ebitda_ttm", inputs=("net_debt", "ebitda_ttm"),
         positive_denominator=True)
def net_debt_to_ebitda_ttm(net_debt, ebitda_ttm):
    return _safe_div(net_debt, ebitda_ttm, positive_den=True)


@derived("current_ratio", inputs=("current_assets", "current_liabilities"),
         positive_denominator=True)
def current_ratio(current_assets, current_liabilities):
    return _safe_div(current_assets, current_liabilities, positive_den=True)


@derived("quick_ratio", inputs=("current_assets", "inventory",
                                 "current_liabilities"),
         positive_denominator=True)
def quick_ratio(current_assets, inventory, current_liabilities):
    ca = pd.to_numeric(current_assets, errors="coerce")
    inv = pd.to_numeric(inventory, errors="coerce")
    return _safe_div(ca - inv, current_liabilities, positive_den=True)


@derived("interest_coverage_ttm", inputs=("ebit_ttm", "interest_expense_ttm"),
         positive_denominator=True)
def interest_coverage_ttm(ebit_ttm, interest_expense_ttm):
    """ebit_ttm / |interest_expense|_ttm (spec §6). interest_expense is stored
    with vendor sign, so magnitude is taken; positive denominator."""
    den = pd.to_numeric(interest_expense_ttm, errors="coerce").abs()
    return _safe_div(ebit_ttm, den, positive_den=True)


# ── per-share & misc ─────────────────────────────────────────────────────────
@derived("eps_ttm", inputs=("eps_actual_ttm",))
def eps_ttm(eps_actual_ttm):
    """eps_actual 4-quarter sum (the engine supplies the TTM view)."""
    return pd.to_numeric(eps_actual_ttm, errors="coerce")


@derived("book_value_per_share", inputs=("total_equity", "shares_outstanding"),
         positive_denominator=True)
def book_value_per_share(total_equity, shares_outstanding):
    """total_equity / shares_outstanding on the date-D share basis (spec §6)."""
    return _safe_div(total_equity, shares_outstanding, positive_den=True)


@derived("sales_per_share_ttm", inputs=("revenue_ttm", "shares_outstanding"),
         positive_denominator=True)
def sales_per_share_ttm(revenue_ttm, shares_outstanding):
    return _safe_div(revenue_ttm, shares_outstanding, positive_den=True)


@derived("fcf_per_share_ttm", inputs=("free_cash_flow_ttm", "shares_outstanding"),
         positive_denominator=True)
def fcf_per_share_ttm(free_cash_flow_ttm, shares_outstanding):
    return _safe_div(free_cash_flow_ttm, shares_outstanding, positive_den=True)


@derived("asset_turnover_ttm", inputs=("revenue_ttm", "total_assets"),
         positive_denominator=True)
def asset_turnover_ttm(revenue_ttm, total_assets):
    return _safe_div(revenue_ttm, total_assets, positive_den=True)


# ── currency-match closure + cycle detection (at import time) ────────────────
_CURRENCY_TRIGGERS = frozenset({"market_cap", "ev"})


def _input_closure(name: str, _seen: Optional[set] = None) -> set[str]:
    """All input names reachable from ``name`` through derived-on-derived edges.

    Only registry-member inputs are expanded; base fields / engine inputs are
    leaves. Detects cycles (raises ValueError) so a bad registry fails at
    import time.
    """
    if _seen is None:
        _seen = set()
    if name in _seen:
        raise ValueError(f"cycle detected in ratio inputs at {name!r}")
    spec = REGISTRY.get(name)
    if spec is None:
        return set()
    _seen = _seen | {name}
    closure: set[str] = set()
    for inp in spec.inputs:
        closure.add(inp)
        if inp in REGISTRY:
            closure |= _input_closure(inp, _seen)
    return closure


def _finalize_currency_flags() -> None:
    """Set ``needs_currency_match`` True where the input closure touches
    market_cap or ev. Runs once at import; also validates the DAG (cycles ->
    ValueError)."""
    for name, spec in list(REGISTRY.items()):
        closure = _input_closure(name)
        touches = bool(closure & _CURRENCY_TRIGGERS) or name in _CURRENCY_TRIGGERS
        if touches != spec.needs_currency_match:
            REGISTRY[name] = RatioSpec(
                name=spec.name,
                inputs=spec.inputs,
                func=spec.func,
                positive_denominator=spec.positive_denominator,
                needs_currency_match=touches,
            )


_finalize_currency_flags()


# ── topological resolution ───────────────────────────────────────────────────
def resolve_order(names: Iterable[str]) -> list[str]:
    """Return the REGISTRY members among ``names`` (and their registry-member
    dependencies) in dependency-first topological order.

    Covers derived-on-derived (e.g. ``ev`` before ``ev_ebitda_ttm``). Non-member
    names (base fields, ``close_raw``) are ignored. Raises ``ValueError`` on a
    cycle. ``market_cap`` is a member (func=None) and is ordered like any node so
    the engine sees it before dependents such as ``ev``.
    """
    order: list[str] = []
    placed: set[str] = set()
    visiting: set[str] = set()

    def _visit(node: str) -> None:
        if node not in REGISTRY or node in placed:
            return
        if node in visiting:
            raise ValueError(f"cycle detected while resolving ratio {node!r}")
        visiting.add(node)
        for inp in REGISTRY[node].inputs:
            if inp in REGISTRY:
                _visit(inp)
        visiting.discard(node)
        placed.add(node)
        order.append(node)

    for name in names:
        _visit(name)
    return order


# ── discovery table ──────────────────────────────────────────────────────────
def fundamental_fields_table() -> pd.DataFrame:
    """DataFrame listing every canonical base field and every registered ratio.

    Columns: name, kind ('base'|'ratio'|'engine'), inputs (comma-joined),
    positive_denominator, needs_currency_match. Base fields have empty inputs
    and False flags; ``market_cap`` (engine-provided) is kind 'engine'.
    """
    rows: list[dict] = []
    for name in _CANONICAL_FIELDS:
        rows.append({
            "name": name,
            "kind": "base",
            "inputs": "",
            "positive_denominator": False,
            "needs_currency_match": False,
        })
    for name, spec in REGISTRY.items():
        kind = "engine" if spec.func is None else "ratio"
        rows.append({
            "name": spec.name,
            "kind": kind,
            "inputs": ",".join(spec.inputs),
            "positive_denominator": spec.positive_denominator,
            "needs_currency_match": spec.needs_currency_match,
        })
    df = pd.DataFrame(
        rows,
        columns=["name", "kind", "inputs", "positive_denominator",
                 "needs_currency_match"],
    )
    return df.reset_index(drop=True)
