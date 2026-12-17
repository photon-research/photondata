"""Read-only coverage report for a local FlexData store.

Per symbol: first bar, last bar, rows, the ``missing_ranges`` recorded in the
source's ``state.json``, and the largest gaps in the stored dates.

Gap rule: equity sources are checked against XNYS sessions (2000 onwards).
Futures and crypto sources have no holiday calendar here, so only gaps longer
than ``FUTURES_GAP_BDAYS`` business days are reported.

Nothing is written: bars are read with pyarrow, ``state.json`` is read directly
without taking the state lock (which would create a lock file).
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from photondata.storage import ParquetStore

FUTURES_GAP_BDAYS = 4
TOP_GAPS = 3

COLUMNS = [
    "source", "timeframe", "adjusted", "symbol", "first", "last", "rows",
    "gap_rule", "missing_days", "largest_gaps", "missing_ranges", "problem",
]


def _uses_business_days(source: str) -> bool:
    return "futures" in source or "crypto" in source


def _read_state(store: ParquetStore, source: str) -> dict:
    path = store._state_path(source)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _xnys_gaps(dates: pd.DatetimeIndex) -> list[tuple[str, str, int]]:
    """Runs of consecutive XNYS sessions missing between the first and last date."""
    from photondata.sessions import _get_xnys_calendar

    sessions = pd.DatetimeIndex(_get_xnys_calendar().sessions).tz_localize(None).normalize()
    expected = sessions[(sessions >= dates[0]) & (sessions <= dates[-1])]
    missing = ~expected.isin(dates)
    gaps = []
    start = None
    for i, is_missing in enumerate(missing):
        if is_missing and start is None:
            start = i
        if start is not None and (not is_missing or i == len(missing) - 1):
            end = i if is_missing else i - 1
            gaps.append((str(expected[start].date()), str(expected[end].date()), end - start + 1))
            start = None
    return gaps


def _bday_gaps(dates: pd.DatetimeIndex) -> list[tuple[str, str, int]]:
    """Gaps between consecutive dates with more than FUTURES_GAP_BDAYS business days missing."""
    if len(dates) < 2:
        return []
    prev = dates[:-1].values.astype("datetime64[D]")
    cur = dates[1:].values.astype("datetime64[D]")
    between = np.busday_count(prev + 1, cur)
    gaps = []
    for i in np.flatnonzero(between > FUTURES_GAP_BDAYS):
        first_missing = pd.Timestamp(prev[i]) + pd.offsets.BDay(1)
        last_missing = pd.Timestamp(cur[i]) - pd.offsets.BDay(1)
        gaps.append((str(first_missing.date()), str(last_missing.date()), int(between[i])))
    return gaps


def _symbol_row(store, source, timeframe, adjusted, symbol, state) -> dict:
    path = store._symbol_path(source, timeframe, adjusted, symbol)
    times = pd.to_datetime(pd.read_parquet(path, columns=["time"])["time"])
    if times.dt.tz is not None:
        times = times.dt.tz_localize(None)
    business_days = _uses_business_days(source)
    row = {
        "source": source, "timeframe": timeframe, "adjusted": adjusted,
        "symbol": symbol, "rows": len(times),
        "gap_rule": f">{FUTURES_GAP_BDAYS} bdays" if business_days else "xnys",
    }
    ranges = state.get(symbol, {}).get("missing_ranges", []) if isinstance(state.get(symbol), dict) else []
    row["missing_ranges"] = ";".join(f"{a}..{b}" for a, b in ranges)
    if times.empty:
        row.update(first="", last="", missing_days=0, largest_gaps="", problem=True)
        return row
    dates = pd.DatetimeIndex(times.dt.normalize().unique()).sort_values()
    gaps = _bday_gaps(dates) if business_days else _xnys_gaps(dates)
    largest = sorted(gaps, key=lambda g: -g[2])[:TOP_GAPS]
    row.update(
        first=str(times.min()),
        last=str(times.max()),
        missing_days=sum(g[2] for g in gaps),
        largest_gaps=";".join(f"{a}..{b}({n})" for a, b, n in largest),
        problem=bool(gaps or ranges),
    )
    return row


def coverage_report(root, sources=None, symbols=None, timeframe="1d") -> pd.DataFrame:
    """One row per stored symbol; symbols with problems sort first."""
    store = ParquetStore(Path(root).expanduser())
    rows = []
    for source in sources or store.list_sources():
        variants = store._resolve_adj_variants(source, timeframe, None)
        if not variants:
            continue
        # Prefer adjusted bars when both exist; the dates are the same.
        tf, adjusted = sorted(variants, key=lambda v: not v[1])[0]
        state = _read_state(store, source)
        names = symbols or store.list_symbols(source, tf, adjusted)
        for symbol in names:
            if not store._symbol_path(source, tf, adjusted, symbol).exists():
                continue
            rows.append(_symbol_row(store, source, tf, adjusted, symbol, state))
    report = pd.DataFrame(rows, columns=COLUMNS)
    if report.empty:
        return report
    return report.sort_values(
        ["problem", "missing_days", "source", "symbol"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


DATASET_COLUMNS = ["dataset", "symbols", "rows", "first", "last", "missing_chunks",
                   "freshness", "target", "lag_days", "behind"]


def dataset_coverage(root) -> pd.DataFrame:
    """One row per stored catalog dataset (views included): first and last time_end, rows, symbols,
    missing_chunks, and lag of the newest record day behind the freshness target (``behind`` = symbols
    short of it). The specs change log measures the newest day from its last snapshot check in state."""
    from photondata import datasets as ds

    rows = []
    for row in ds.CATALOG:
        symbols = ds.stored_symbols(root, row.name)
        state = ds._read_state(root, ds.base_row(row).name)
        if not symbols and not state:   # state alone (all first downloads failed) still gets a line
            continue
        target = ds.freshness_target(row)
        n_rows, firsts, lasts, days = 0, [], [], []
        for sym in symbols:
            times = ds.symbol_times(root, row, sym)
            if times.empty:
                continue
            n_rows += len(times)
            firsts.append(times.min())
            lasts.append(times.max())
            if row.time_end == "fetch_time":
                checked = state.get(sym, {}).get("last_updated")
                days.append(date.fromisoformat(checked) if checked else ds._record_day(row, times.max()).date())
            else:
                days.append(ds._record_day(row, times.max()).date())
        newest = max(days) if days else None
        rows.append({
            "dataset": row.name, "symbols": len(symbols), "rows": n_rows,
            "first": str(min(firsts)) if firsts else "", "last": str(max(lasts)) if lasts else "",
            "missing_chunks": sum(len(e.get("missing_chunks", [])) for e in state.values()),
            "freshness": row.freshness, "target": str(target),
            "lag_days": (target - newest).days if newest else None,
            "behind": sum(d < target for d in days),
        })
    return pd.DataFrame(rows, columns=DATASET_COLUMNS)
