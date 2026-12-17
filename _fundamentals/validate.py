"""Real-data validation utilities for the fundamentals subsystem (plan T7).

These run against the actual cached Layer-2 store (``FundamentalsStore``) and
return DataFrames — nothing prints except the small ``__main__`` block that
pretty-prints when the module is executed as a script:

    python -m photondata._fundamentals.validate reconcile AAPL MSFT
    python -m photondata._fundamentals.validate filing
    python -m photondata._fundamentals.validate coverage

Three checks (spec §5 / §10):

- ``reconcile_quarterly_vs_annual`` — per symbol × field × fiscal year, the sum
  of the four constituent quarters (only when a full consecutive set exists) vs
  the reported annual value, with a relative-difference and an ``ok`` flag. A
  vendor switch to cumulative/YTD quarterly reporting would surface here as a
  spike in the mismatch rate rather than being silently assumed away.
- ``filing_date_report`` — the distribution of ``available_basis`` per symbol,
  the median vendor filing lag, and the share of vendor dates that were
  implausible enough to be imputed.
- ``coverage_report`` — a per-symbol row count / date-span / has-profile /
  has-splits / zero-row summary.

Only the public ``FundamentalsStore`` interface and the ``fields`` map are used
(no engine internals), so a caller can validate any cached tree.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from photondata._fundamentals.fields import EODHD_FIELD_MAP
from photondata._fundamentals.store import FundamentalsStore
from photondata.utils import log

# TTM/annual reconciliation tolerance: |rel_diff| <= 2% is "ok" (spec §5 note
# that AAPL FY2025 quarterly sums matched yearly exactly for the flow fields).
_RECON_TOL = 0.02
# A full fiscal year needs four consecutive quarters; the quarterly period_ends
# must sit inside the annual period_end's trailing ~15-month window.
_YEAR_LO_DAYS = 300   # a quarter as old as ~10 months still belongs to the year
_YEAR_HI_DAYS = 20    # allow a quarter to end a few days after the annual close

_DEFAULT_RECON_FIELDS = ("revenue", "net_income", "operating_cash_flow", "capex")


# ── helpers ──────────────────────────────────────────────────────────────────

def _resolve_symbols(store: FundamentalsStore, symbols) -> list[str]:
    """Symbols to validate: the given list, or every symbol in the store."""
    if symbols is None:
        return store.list_symbols()
    if isinstance(symbols, str):
        return [symbols]
    return list(symbols)


def _latest_versions(stmt: pd.DataFrame) -> pd.DataFrame:
    """Collapse the append-only version history to the latest version per
    ``(field, freq, period_end)`` — the value a same-day reader would see today.

    Validation is a data-quality check on the *current* vendor values, so we
    take the newest ``first_seen`` per key (not a PIT as-of read).
    """
    if stmt is None or stmt.empty:
        return stmt
    s = stmt.sort_values("first_seen", kind="stable")
    return s.groupby(["field", "freq", "period_end"], dropna=False).tail(1)


# ── 1. quarterly-vs-annual reconciliation ────────────────────────────────────

def reconcile_quarterly_vs_annual(
    store: FundamentalsStore,
    symbols=None,
    fields: Sequence[str] = _DEFAULT_RECON_FIELDS,
) -> pd.DataFrame:
    """Reconcile the sum of four consecutive quarters against the annual value.

    Returns one row per ``(symbol, field, fiscal_year)`` for which a **full
    set of four consecutive quarters** (adjacent spacing 80–100 days) exists
    inside that fiscal year's window AND an annual value is present. Columns:

        symbol, field, fiscal_year, quarterly_sum, annual_value,
        n_quarters (always 4 for emitted rows), rel_diff, ok

    ``rel_diff = (quarterly_sum - annual_value) / |annual_value|``; ``ok`` is
    ``|rel_diff| <= 2%``. Fiscal years without four consecutive quarters are
    excluded (never false-flagged as a mismatch). ``annual_value == 0`` yields
    ``rel_diff = NaN`` and ``ok = False`` (undefined ratio).
    """
    syms = _resolve_symbols(store, symbols)
    stmts = store.read_statements(syms)
    rows: list[dict] = []
    excluded = []
    for sym in syms:
        stmt = _latest_versions(stmts.get(sym))
        if stmt is None or stmt.empty:
            continue
        for field in fields:
            sub = stmt[stmt["field"] == field]
            if sub.empty:
                continue
            annual = sub[sub["freq"] == "y"].dropna(subset=["value"])
            quarterly = (sub[sub["freq"] == "q"].dropna(subset=["value"])
                         .drop_duplicates("period_end")
                         .sort_values("period_end"))
            if annual.empty:
                continue
            for a in annual.itertuples(index=False):
                a_end = a.period_end
                if pd.isna(a_end):
                    continue
                window = _four_consecutive_in_year(quarterly, a_end)
                if window is None:
                    excluded.append({"symbol": sym, "field": field, "fiscal_year": int(a_end.year),
                                     "reason": "incomplete consecutive quarters"})
                    continue  # incomplete year → excluded, not flagged
                q_sum = float(window["value"].sum())
                a_val = float(a.value)
                if a_val == 0:
                    rel = np.nan
                    ok = False
                else:
                    rel = (q_sum - a_val) / abs(a_val)
                    ok = bool(abs(rel) <= _RECON_TOL)
                rows.append({
                    "symbol": sym,
                    "field": field,
                    "fiscal_year": int(a_end.year),
                    "quarterly_sum": q_sum,
                    "annual_value": a_val,
                    "n_quarters": int(len(window)),
                    "rel_diff": rel,
                    "ok": ok,
                })
    result = pd.DataFrame(rows, columns=[
        "symbol", "field", "fiscal_year", "quarterly_sum", "annual_value",
        "n_quarters", "rel_diff", "ok",
    ])
    result.attrs["excluded_years"] = excluded
    return result


def _four_consecutive_in_year(quarterly: pd.DataFrame,
                              annual_end: pd.Timestamp) -> Optional[pd.DataFrame]:
    """The four quarters whose ends fall in ``annual_end``'s trailing window and
    form a consecutive fiscal sequence (adjacent spacing 80–100 days), else None.

    ``quarterly`` is sorted ascending by period_end and de-duplicated.
    """
    lo = annual_end - pd.Timedelta(days=_YEAR_LO_DAYS + 100)
    hi = annual_end + pd.Timedelta(days=_YEAR_HI_DAYS)
    in_year = quarterly[(quarterly["period_end"] > lo)
                        & (quarterly["period_end"] <= hi)]
    if len(in_year) < 4:
        return None
    # Take the four ending on/nearest the annual close.
    tail = in_year.sort_values("period_end").tail(4).reset_index(drop=True)
    ends = list(tail["period_end"])
    for a, b in zip(ends[:-1], ends[1:]):
        gap = (b - a).days
        if not (80 <= gap <= 100):
            return None
    # The newest quarter should line up with the annual close (within a quarter).
    if abs((ends[-1] - annual_end).days) > 100:
        return None
    return tail


def summarize_reconciliation(df: pd.DataFrame) -> pd.DataFrame:
    """Per-field mismatch summary of a ``reconcile_quarterly_vs_annual`` frame.

    Columns: field, n_years, n_ok, n_mismatch, mismatch_rate, median_abs_rel_diff.
    Returns an empty (typed) frame when ``df`` is empty.
    """
    cols = ["field", "n_years", "n_ok", "n_mismatch", "mismatch_rate",
            "median_abs_rel_diff"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    rows: list[dict] = []
    for field, grp in df.groupby("field", sort=True):
        n = int(len(grp))
        n_ok = int(grp["ok"].sum())
        n_mismatch = n - n_ok
        rows.append({
            "field": field,
            "n_years": n,
            "n_ok": n_ok,
            "n_mismatch": n_mismatch,
            "mismatch_rate": (n_mismatch / n) if n else np.nan,
            "median_abs_rel_diff": float(grp["rel_diff"].abs().median()),
        })
    return pd.DataFrame(rows, columns=cols)


# ── 2. filing-date / available_basis distribution ────────────────────────────

def filing_date_report(store: FundamentalsStore, symbols=None) -> pd.DataFrame:
    """Per-symbol distribution of ``available_basis`` and vendor filing lag.

    Columns:

        symbol, n_rows,
        vendor_filing, vendor_report, imputed_lag, observed  (row counts),
        median_filing_lag_days   (median vendor_filing_date - period_end over
                                  rows with a plausible vendor date),
        share_implausible_vendor (fraction of rows that carried a vendor date
                                  but were imputed because it was implausible).

    ``imputed_lag`` rows may or may not have had a vendor date; the implausible
    share counts only imputed rows whose ``vendor_filing_date`` is present (a
    date existed but fell outside the plausibility window).
    """
    syms = _resolve_symbols(store, symbols)
    stmts = store.read_statements(syms)
    rows: list[dict] = []
    for sym in syms:
        stmt = _latest_versions(stmts.get(sym))
        if stmt is None or stmt.empty:
            rows.append({
                "symbol": sym, "n_rows": 0,
                "vendor_filing": 0, "vendor_report": 0,
                "imputed_lag": 0, "observed": 0,
                "median_filing_lag_days": np.nan,
                "share_implausible_vendor": np.nan,
            })
            continue
        basis = stmt["available_basis"].astype("object")
        counts = basis.value_counts()
        vendor_rows = stmt[basis.isin(["vendor_filing", "vendor_report"])]
        lag = (vendor_rows["vendor_filing_date"] - vendor_rows["period_end"])
        lag_days = lag.dropna().dt.days
        # Implausible = imputed rows that nonetheless carried a vendor date.
        imputed = stmt[basis == "imputed_lag"]
        imputed_with_date = int(imputed["vendor_filing_date"].notna().sum())
        n_rows = int(len(stmt))
        rows.append({
            "symbol": sym,
            "n_rows": n_rows,
            "vendor_filing": int(counts.get("vendor_filing", 0)),
            "vendor_report": int(counts.get("vendor_report", 0)),
            "imputed_lag": int(counts.get("imputed_lag", 0)),
            "observed": int(counts.get("observed", 0)),
            "median_filing_lag_days": (float(lag_days.median())
                                       if len(lag_days) else np.nan),
            "share_implausible_vendor": (imputed_with_date / n_rows
                                         if n_rows else np.nan),
        })
    return pd.DataFrame(rows, columns=[
        "symbol", "n_rows", "vendor_filing", "vendor_report", "imputed_lag",
        "observed", "median_filing_lag_days", "share_implausible_vendor",
    ])


# ── 3. coverage report ───────────────────────────────────────────────────────

def coverage_report(store: FundamentalsStore, symbols=None) -> pd.DataFrame:
    """Per-symbol coverage summary.

    Columns:

        symbol, n_rows, first_period_end, last_period_end,
        has_profile, has_splits, zero_rows

    ``n_rows`` counts stored statement versions; ``zero_rows`` is True when the
    symbol has no statement rows at all (the all-NaN-columns trap the download
    path warns about).
    """
    syms = _resolve_symbols(store, symbols)
    stmts = store.read_statements(syms)
    profiles = store.read_profiles(syms)
    profile_syms = set()
    if profiles is not None and not profiles.empty and "symbol" in profiles.columns:
        profile_syms = {str(s) for s in profiles["symbol"].tolist()}
    rows: list[dict] = []
    for sym in syms:
        stmt = stmts.get(sym)
        n_rows = int(len(stmt)) if stmt is not None else 0
        if stmt is not None and not stmt.empty:
            pe = pd.to_datetime(stmt["period_end"], errors="coerce").dropna()
            first_pe = pe.min() if len(pe) else pd.NaT
            last_pe = pe.max() if len(pe) else pd.NaT
        else:
            first_pe = last_pe = pd.NaT
        splits = store.read_splits(sym)
        has_splits = bool(splits is not None and not splits.empty)
        rows.append({
            "symbol": sym,
            "n_rows": n_rows,
            "first_period_end": first_pe,
            "last_period_end": last_pe,
            "has_profile": sym in profile_syms,
            "has_splits": has_splits,
            "zero_rows": n_rows == 0,
        })
    out = pd.DataFrame(rows, columns=[
        "symbol", "n_rows", "first_period_end", "last_period_end",
        "has_profile", "has_splits", "zero_rows",
    ])
    out["first_period_end"] = pd.to_datetime(out["first_period_end"], errors="coerce")
    out["last_period_end"] = pd.to_datetime(out["last_period_end"], errors="coerce")
    return out


# ── script entry point (pretty-print only here) ──────────────────────────────

def _main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Validate a cached fundamentals store.")
    parser.add_argument("check", choices=["reconcile", "filing", "coverage"],
                        help="which validation to run")
    parser.add_argument("symbols", nargs="*",
                        help="symbols to check (default: all in the store)")
    parser.add_argument("--path", default=os.environ.get("FLEXDATA_PATH"),
                        help="FLEXDATA_PATH root (default: $FLEXDATA_PATH)")
    parser.add_argument("--source", default="eodhd")
    args = parser.parse_args(argv)

    if not args.path:
        parser.error("set --path or the FLEXDATA_PATH environment variable")

    store = FundamentalsStore(args.path, source=args.source)
    symbols = args.symbols or None

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 200)

    if args.check == "reconcile":
        df = reconcile_quarterly_vs_annual(store, symbols)
        print("── quarterly-vs-annual reconciliation ──")
        print(df.to_string(index=False))
        print("\n── per-field summary ──")
        print(summarize_reconciliation(df).to_string(index=False))
        excluded = df.attrs.get("excluded_years", [])
        print(f"\nExcluded years: {len(excluded)}")
        if excluded:
            print(pd.DataFrame(excluded).to_string(index=False))
        return int(not df.empty and (~df["ok"]).any())
    elif args.check == "filing":
        print("── filing-date / basis distribution ──")
        print(filing_date_report(store, symbols).to_string(index=False))
    else:
        print("── coverage report ──")
        print(coverage_report(store, symbols).to_string(index=False))
    return 0


if __name__ == "__main__":  # pragma: no cover - script convenience
    raise SystemExit(_main())
