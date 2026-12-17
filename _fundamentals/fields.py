"""EODHD payload -> canonical statements/profile/splits parsing.

Frozen interface (see docs/plans/2026-07-28-fundamentals-v1-implementation.md):

    EODHD_FIELD_MAP: dict[str, tuple[str, tuple[str, ...]]]
    parse_eodhd_payload(payload, *, symbol, report_lag_q=45, report_lag_y=90) -> DataFrame
    parse_eodhd_profile(payload, *, symbol) -> DataFrame
    parse_eodhd_splits(data, *, symbol) -> DataFrame

Field names and the canonical mapping follow spec §5 exactly (vendor keys were
verified against a live AAPL payload 2026-07-28). Parsing is tolerant: functions
never raise on missing sections; null values are dropped.
"""
import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

log = logging.getLogger("flexdata")

# ── plausibility window (spec §4) ───────────────────────────────────────────
# A vendor date is a usable knowledge date only when it lands after the period
# ends but within a plausible reporting delay.
_PLAUSIBLE_MIN_DAYS = 5
_PLAUSIBLE_MAX_DAYS = 180

# EODHD Financials section names -> ("q"/"y" sub-key present as quarterly/yearly)
_SECTIONS = ("Balance_Sheet", "Cash_Flow", "Income_Statement")

# ── canonical field map (spec §5) ───────────────────────────────────────────
# canonical_name -> (statement_section, (vendor_key, *fallback_keys))
# The first vendor key that yields a non-null value wins.
EODHD_FIELD_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    # Income statement (flow)
    "revenue": ("Income_Statement", ("totalRevenue",)),
    "cost_of_revenue": ("Income_Statement", ("costOfRevenue",)),
    "gross_profit": ("Income_Statement", ("grossProfit",)),
    "operating_income": ("Income_Statement", ("operatingIncome",)),
    "ebitda": ("Income_Statement", ("ebitda",)),
    "ebit": ("Income_Statement", ("ebit",)),
    "net_income": ("Income_Statement", ("netIncome",)),
    "interest_expense": ("Income_Statement", ("interestExpense",)),
    "income_tax_expense": ("Income_Statement", ("incomeTaxExpense",)),
    "pretax_income": ("Income_Statement", ("incomeBeforeTax",)),
    "rnd_expense": ("Income_Statement", ("researchDevelopment",)),
    # Balance sheet (stock)
    "total_assets": ("Balance_Sheet", ("totalAssets",)),
    "total_liabilities": ("Balance_Sheet", ("totalLiab",)),
    "total_equity": ("Balance_Sheet", ("totalStockholderEquity",)),
    "current_assets": ("Balance_Sheet", ("totalCurrentAssets",)),
    "current_liabilities": ("Balance_Sheet", ("totalCurrentLiabilities",)),
    "cash": ("Balance_Sheet", ("cash",)),
    "cash_and_short_term_investments": ("Balance_Sheet", ("cashAndShortTermInvestments",)),
    "short_term_investments": ("Balance_Sheet", ("shortTermInvestments",)),
    "inventory": ("Balance_Sheet", ("inventory",)),
    "receivables": ("Balance_Sheet", ("netReceivables",)),
    "short_term_debt": ("Balance_Sheet", ("shortTermDebt", "shortLongTermDebt")),
    "long_term_debt": ("Balance_Sheet", ("longTermDebtTotal", "longTermDebt")),
    "net_debt": ("Balance_Sheet", ("netDebt",)),
    "shares_outstanding": ("Balance_Sheet", ("commonStockSharesOutstanding",)),
    "goodwill": ("Balance_Sheet", ("goodWill",)),
    "intangibles": ("Balance_Sheet", ("intangibleAssets",)),
    # Cash flow (flow). free_cash_flow has a computed fallback (ocf - capex),
    # handled specially in the parser because it spans two vendor fields.
    "operating_cash_flow": ("Cash_Flow", ("totalCashFromOperatingActivities",)),
    "capex": ("Cash_Flow", ("capitalExpenditures",)),
    "free_cash_flow": ("Cash_Flow", ("freeCashFlow",)),
    "dividends_paid": ("Cash_Flow", ("dividendsPaid",)),
    "depreciation": ("Cash_Flow", ("depreciation",)),
}

# Canonical output column order for the statements frame.
_STATEMENT_COLUMNS = [
    "field", "freq", "period_end", "vendor_filing_date",
    "available_date", "available_basis", "value", "currency",
]

_FREQ_KEYS = (("q", "quarterly"), ("y", "yearly"))


def _to_float(x: Any) -> float:
    """Vendor numbers arrive as strings/None; coerce to float, NaN on failure."""
    if x is None:
        return np.nan
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v


def _parse_date(x: Any) -> pd.Timestamp:
    """Tolerant tz-naive date parse; NaT on failure or the vendor '0000-00-00'."""
    if x is None:
        return pd.NaT
    s = str(x).strip()
    if not s or s.startswith("0000"):
        return pd.NaT
    ts = pd.to_datetime(s, errors="coerce")
    if ts is pd.NaT or pd.isna(ts):
        return pd.NaT
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_localize(None)
    return pd.Timestamp(ts.date())


def _is_plausible(period_end: pd.Timestamp, vendor_date: pd.Timestamp) -> bool:
    """period_end + 5d <= vendor_date <= period_end + 180d (spec §4)."""
    if pd.isna(period_end) or pd.isna(vendor_date):
        return False
    lo = period_end + pd.Timedelta(days=_PLAUSIBLE_MIN_DAYS)
    hi = period_end + pd.Timedelta(days=_PLAUSIBLE_MAX_DAYS)
    return lo <= vendor_date <= hi


def _resolve_knowledge(period_end: pd.Timestamp, vendor_date: pd.Timestamp,
                       *, report_lag: int, vendor_basis: str
                       ) -> tuple[pd.Timestamp, str]:
    """Return (available_date, available_basis) for an initial row version.

    Uses the vendor date when plausible; otherwise imputes period_end + lag.
    ``vendor_basis`` is 'vendor_filing' for statements or 'vendor_report' for
    earnings (spec §4).
    """
    if _is_plausible(period_end, vendor_date):
        return vendor_date, vendor_basis
    return period_end + pd.Timedelta(days=report_lag), "imputed_lag"


def _iter_period_rows(section_block: Any):
    """Yield (freq, period_end_str, row_dict, currency_symbol) for a section.

    ``section_block`` is e.g. payload['Financials']['Balance_Sheet']; missing or
    malformed pieces are silently skipped.
    """
    if not isinstance(section_block, dict):
        return
    section_currency = section_block.get("currency_symbol")
    for freq, vendor_freq in _FREQ_KEYS:
        rows = section_block.get(vendor_freq)
        if not isinstance(rows, dict):
            continue
        for period_key, row in rows.items():
            if not isinstance(row, dict):
                continue
            currency = row.get("currency_symbol") or section_currency
            yield freq, period_key, row, currency


def _parse_financials(financials: Any, *, report_lag_q: int, report_lag_y: int
                      ) -> list[dict]:
    """Parse the three financial statements into canonical row dicts."""
    if not isinstance(financials, dict):
        return []
    # Group canonical fields by section so we walk each statement's rows once.
    by_section: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for canonical, (section, keys) in EODHD_FIELD_MAP.items():
        by_section.setdefault(section, []).append((canonical, keys))

    out: list[dict] = []
    for section in _SECTIONS:
        block = financials.get(section)
        canon_fields = by_section.get(section, [])
        for freq, period_key, row, currency in _iter_period_rows(block):
            period_end = _parse_date(row.get("date") or period_key)
            if pd.isna(period_end):
                continue
            vendor_date = _parse_date(row.get("filing_date"))
            report_lag = report_lag_q if freq == "q" else report_lag_y
            avail_date, basis = _resolve_knowledge(
                period_end, vendor_date, report_lag=report_lag,
                vendor_basis="vendor_filing",
            )
            for canonical, keys in canon_fields:
                value = np.nan
                for k in keys:
                    value = _to_float(row.get(k))
                    if not np.isnan(value):
                        break
                # free_cash_flow fallback: ocf - capex when vendor null.
                if np.isnan(value) and canonical == "free_cash_flow":
                    ocf = _to_float(row.get("totalCashFromOperatingActivities"))
                    capex = _to_float(row.get("capitalExpenditures"))
                    if not np.isnan(ocf) and not np.isnan(capex):
                        value = ocf - capex
                if np.isnan(value):
                    continue
                out.append({
                    "field": canonical,
                    "freq": freq,
                    "period_end": period_end,
                    "vendor_filing_date": vendor_date,
                    "available_date": avail_date,
                    "available_basis": basis,
                    "value": float(value),
                    "currency": currency,
                })
    return out


def _parse_earnings(payload: dict, *, report_lag_q: int) -> list[dict]:
    """eps_actual from Earnings::History (epsActual; reportDate -> knowledge)."""
    earnings = payload.get("Earnings")
    if not isinstance(earnings, dict):
        return []
    history = earnings.get("History")
    if not isinstance(history, dict):
        return []
    out: list[dict] = []
    for period_key, row in history.items():
        if not isinstance(row, dict):
            continue
        value = _to_float(row.get("epsActual"))
        if np.isnan(value):
            continue
        period_end = _parse_date(row.get("date") or period_key)
        if pd.isna(period_end):
            continue
        report_date = _parse_date(row.get("reportDate"))
        avail_date, basis = _resolve_knowledge(
            period_end, report_date, report_lag=report_lag_q,
            vendor_basis="vendor_report",
        )
        out.append({
            "field": "eps_actual",
            "freq": "q",
            "period_end": period_end,
            "vendor_filing_date": report_date,
            "available_date": avail_date,
            "available_basis": basis,
            "value": float(value),
            "currency": row.get("currency"),
        })
    return out


_EARNINGS_EVENT_COLUMNS = [
    "symbol", "period_end", "report_date", "timing", "eps_actual", "eps_estimate",
]
_TIMING = {"BeforeMarket": "before_open", "AfterMarket": "after_close"}


def parse_eodhd_earnings_events(payload: dict, *, symbol: str) -> pd.DataFrame:
    """Earnings::History -> one row per report with its announcement timing.

    Columns: symbol, period_end, report_date, timing ('before_open' |
    'after_close' | None when the vendor gives none), eps_actual, eps_estimate.
    eps_estimate is the vendor's latest stored value, not a point-in-time
    consensus. Upcoming scheduled reports are included (future report_date,
    eps_actual NaN). Rows without a report_date are dropped. Never raises on
    missing sections.
    """
    history = (payload.get("Earnings") or {}).get("History") if isinstance(payload, dict) else None
    rows = []
    if isinstance(history, dict):
        for period_key, row in history.items():
            if not isinstance(row, dict):
                continue
            report_date = _parse_date(row.get("reportDate"))
            if pd.isna(report_date):
                continue
            rows.append({
                "symbol": symbol,
                "period_end": _parse_date(row.get("date") or period_key),
                "report_date": report_date,
                "timing": _TIMING.get(row.get("beforeAfterMarket")),
                "eps_actual": _to_float(row.get("epsActual")),
                "eps_estimate": _to_float(row.get("epsEstimate")),
            })
    df = pd.DataFrame(rows, columns=_EARNINGS_EVENT_COLUMNS)
    for col in ("period_end", "report_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("eps_actual", "eps_estimate"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["timing"] = df["timing"].astype("object")
    return df.sort_values("report_date", kind="mergesort").reset_index(drop=True)


def _empty_statements() -> pd.DataFrame:
    df = pd.DataFrame({c: [] for c in _STATEMENT_COLUMNS})
    return _coerce_statement_dtypes(df)


def _coerce_statement_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("period_end", "vendor_filing_date", "available_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    for col in ("field", "freq", "available_basis", "currency"):
        df[col] = df[col].astype("object")
    return df[_STATEMENT_COLUMNS]


def parse_eodhd_payload(payload: dict, *, symbol: str,
                        report_lag_q: int = 45, report_lag_y: int = 90,
                        ) -> pd.DataFrame:
    """Vendor payload -> canonical long statements DataFrame.

    Columns: field, freq('q'|'y'), period_end, vendor_filing_date,
    available_date, available_basis('vendor_filing'|'vendor_report'|
    'imputed_lag'), value(float64), currency(str). Never raises on missing
    sections; drops null values.
    """
    if not isinstance(payload, dict) or not payload:
        return _empty_statements()
    rows: list[dict] = []
    rows.extend(_parse_financials(
        payload.get("Financials"),
        report_lag_q=report_lag_q, report_lag_y=report_lag_y,
    ))
    rows.extend(_parse_earnings(payload, report_lag_q=report_lag_q))
    if not rows:
        return _empty_statements()
    df = pd.DataFrame(rows, columns=_STATEMENT_COLUMNS)
    df = _coerce_statement_dtypes(df)
    df = df.sort_values(["field", "freq", "period_end"], kind="mergesort").reset_index(drop=True)
    return df


_PROFILE_COLUMNS = [
    "symbol", "sector", "industry", "gic_sector", "ipo_date",
    "is_delisted", "currency_code", "vendor_updated_at",
]


def parse_eodhd_profile(payload: dict, *, symbol: str) -> pd.DataFrame:
    """Current-only reference row from payload['General'] (spec §5).

    Columns: symbol, sector, industry, gic_sector, ipo_date, is_delisted,
    currency_code, vendor_updated_at. Always a single row; missing fields
    become None/NaT.
    """
    general = payload.get("General") if isinstance(payload, dict) else None
    if not isinstance(general, dict):
        general = {}
    is_delisted = general.get("IsDelisted")
    if is_delisted is not None:
        is_delisted = bool(is_delisted)
    row = {
        "symbol": symbol,
        "sector": general.get("Sector"),
        "industry": general.get("Industry"),
        "gic_sector": general.get("GicSector"),
        "ipo_date": _parse_date(general.get("IPODate")),
        "is_delisted": is_delisted,
        "currency_code": general.get("CurrencyCode"),
        "vendor_updated_at": _parse_date(general.get("UpdatedAt")),
    }
    df = pd.DataFrame([row], columns=_PROFILE_COLUMNS)
    df["ipo_date"] = pd.to_datetime(df["ipo_date"], errors="coerce")
    df["vendor_updated_at"] = pd.to_datetime(df["vendor_updated_at"], errors="coerce")
    df["is_delisted"] = df["is_delisted"].astype("object")
    return df


def _parse_split_ratio(raw: Any) -> float:
    """Parse an EODHD split factor to a float ratio.

    Handles '4:1', '4.000000/1.000000', and plain numeric forms -> 4.0.
    Returns NaN on failure or non-positive denominator.
    """
    if raw is None:
        return np.nan
    s = str(raw).strip()
    if not s:
        return np.nan
    for sep in (":", "/"):
        if sep in s:
            parts = s.split(sep)
            if len(parts) != 2:
                return np.nan
            num = _to_float(parts[0])
            den = _to_float(parts[1])
            if np.isnan(num) or np.isnan(den) or den == 0:
                return np.nan
            return num / den
    val = _to_float(s)
    return val if not np.isnan(val) else np.nan


_SPLIT_COLUMNS = ["date", "ratio"]


def parse_eodhd_splits(data: Any, *, symbol: str) -> pd.DataFrame:
    """EODHD /splits list -> DataFrame(date datetime64, ratio float64).

    Each element is a dict like {"date": "2020-08-31", "split": "4.000000/1.000000"}.
    Tolerant of empty/None/malformed input; drops rows with unparseable
    date or ratio; sorted by date.
    """
    if not data or not isinstance(data, list):
        return pd.DataFrame({"date": pd.to_datetime([]), "ratio": pd.Series([], dtype="float64")})
    rows: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        date = _parse_date(item.get("date"))
        ratio = _parse_split_ratio(item.get("split"))
        if pd.isna(date) or np.isnan(ratio):
            continue
        rows.append({"date": date, "ratio": float(ratio)})
    if not rows:
        return pd.DataFrame({"date": pd.to_datetime([]), "ratio": pd.Series([], dtype="float64")})
    df = pd.DataFrame(rows, columns=_SPLIT_COLUMNS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["ratio"] = pd.to_numeric(df["ratio"], errors="coerce").astype("float64")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    return df
