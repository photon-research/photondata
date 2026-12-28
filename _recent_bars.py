"""Ask the provider again for the newest stored daily bars (2026-12-22).

Alpaca corrects a daily bar after we stored it (MU 2026-12-21: low 700.00, later 781.66), and the daily update only
adds bars after the last stored one. So the source-wide refresh asks the last SESSIONS stored sessions once more, raw,
and rewrites the bars whose open, high, low or close changed. Volume alone changes nothing: it differs on ~14% of bars.
"""
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from photondata.utils import parse_date

log = logging.getLogger("flexdata")

SESSIONS = 3
PRICES = ["open", "high", "low", "close"]
# More names than this moved by over 0.1% in one pass: the feed is wrong, not the store. Smaller moves do not count:
# every week or two Alpaca corrects 50-80 closes by about a cent (live, 4,371 names, 2026-10-19..12-21: at most 116
# names changed in three sessions, but no more than 10 a day by over 0.1%).
MAX_SHARE, MIN_LIMIT, LARGE = 0.01, 5, 0.001


def _by_day(df: pd.DataFrame) -> pd.DataFrame:
    df = df.set_index(pd.DatetimeIndex(pd.to_datetime(df["time"])).normalize())
    return df[~df.index.duplicated(keep="last")]


def _changes(stored: pd.DataFrame, fresh: pd.DataFrame) -> dict:
    """{day: {field: (old, new)}} for the days both have."""
    out = {}
    for day in stored.index.intersection(fresh.index):
        old, new = (frame.loc[day, PRICES].astype(float) for frame in (stored, fresh))
        if not (np.isfinite(new).all() and (new > 0).all()):
            continue
        moved = {f: (float(old[f]), float(new[f])) for f in PRICES if not abs(old[f] - new[f]) <= 1e-9 * new[f]}
        if moved:
            out[day] = moved
    return out


def _adjusted_rows(adjusted: pd.DataFrame, raw: pd.DataFrame, changes: dict) -> pd.DataFrame:
    """The adjusted bars of the changed days with each changed price x that day's own factor.

    The factor comes from the prices that did not change. The adjusted lane can be newer than the raw one (a dividend
    refetch already took the corrected bar), so a price that is right within a cent stays.
    """
    out = adjusted.loc[adjusted.index.intersection(list(changes))].copy()
    out[PRICES] = out[PRICES].astype(float)
    kept = []
    for day in out.index:
        same = [f for f in PRICES if f not in changes[day]] or PRICES
        factor = float((out.loc[day, same].astype(float) / raw.loc[day, same].astype(float)).median())
        wanted = {f: new * factor for f, (_, new) in changes[day].items()}
        wrong = {f: v for f, v in wanted.items() if not abs(out.loc[day, f] - v) <= 0.006}
        for field, value in wrong.items():
            out.loc[day, field] = value
        if wrong:
            kept.append(day)
    return out.loc[kept]


def reask(store, source: str, connector, state: dict) -> dict:
    """Returns {"checked": names, "rewritten": {symbol: text}}, plus "failed" or "stopped" when there is one."""
    from photondata.sessions import last_closed_us_equity_session, last_us_equity_sessions

    ends = {}
    for symbol, frames in state.items():
        end = parse_date(((frames.get("1d") or {}).get("raw") or {}).get("end"))
        if end is not None:
            ends[symbol] = pd.Timestamp(end).normalize()
    if not ends:
        return {"checked": 0, "rewritten": {}}
    last = min(max(ends.values()), pd.Timestamp(last_closed_us_equity_session()).normalize())
    days = last_us_equity_sessions(last, SESSIONS)
    symbols = sorted(s for s, end in ends.items() if end >= days[0])
    renames = store.read_rename_map(source)
    fresh = connector.download_bars_multi(symbols, "1d", start=str(days[0].date()), end=str(days[-1].date()),
                                          adjusted=False)
    if fresh.empty:
        raise ValueError(f"no raw bars for {days[0].date()}..{days[-1].date()}")
    fresh = {str(s).upper(): _by_day(g) for s, g in fresh.groupby("symbol")}

    def compare(symbol):
        new = fresh.get(symbol.upper())
        if new is None:
            return None
        new = new[new.index.isin(days)]
        segments = renames.get(symbol) or []
        if segments and segments[-1].get("start"):   # older bars can belong to another company
            new = new[new.index >= pd.Timestamp(segments[-1]["start"])]
        path = store._symbol_path(source, "1d", False, symbol)
        return _changes(_by_day(pd.read_parquet(path, columns=["time", *PRICES])), new) if path.exists() else None

    failed = {}

    def attempt(work, symbol):
        try:
            return work(symbol)
        except Exception as exc:
            failed[symbol] = f"{type(exc).__name__}: {exc}"
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        found = dict(zip(symbols, pool.map(lambda s: attempt(compare, s), symbols)))
    checked = sum(c is not None for c in found.values())
    changed = {s: c for s, c in found.items() if c}
    result = {"checked": checked, "rewritten": {}}

    def rewrite(symbol):
        changes = changed[symbol]
        raw = _by_day(pd.read_parquet(store._symbol_path(source, "1d", False, symbol)))
        path = store._symbol_path(source, "1d", True, symbol)
        # Adjusted first: when the raw write fails, the next pass still finds the difference.
        if path.exists():
            rows = _adjusted_rows(_by_day(pd.read_parquet(path)), raw, changes)
            if not rows.empty:
                store.upsert_symbol(source, symbol, rows.reset_index(drop=True), "1d", True)
        rows = raw.loc[list(changes)].copy()
        rows[PRICES] = rows[PRICES].astype(float)
        for day, moved in changes.items():
            for field, (_, new) in moved.items():
                rows.loc[day, field] = new
        store.upsert_symbol(source, symbol, rows.reset_index(drop=True), "1d", False)
        return "; ".join(f"{day.date()} " + ", ".join(f"{f} {old:g} -> {new:g}" for f, (old, new) in moved.items())
                         for day, moved in changes.items())

    large = [s for s, days_ in changed.items()
             if any(not abs(old / new - 1) <= LARGE for moved in days_.values() for old, new in moved.values())]
    if len(large) > max(MIN_LIMIT, MAX_SHARE * checked):
        result["stopped"] = f"{len(large)} of {checked} names changed by over 0.1%"
        log.warning("%s: %s in the last %d sessions, the limit is 1%%: no stored bar is rewritten (first: %s)",
                    source, result["stopped"], len(days), ", ".join(large[:10]))
    else:
        for symbol in changed:
            text = attempt(rewrite, symbol)
            if text:
                result["rewritten"][symbol] = text
        if result["rewritten"]:
            log.info("%s corrected %d stored daily bars, raw prices old -> new: %s", source, len(result["rewritten"]),
                     "; ".join(f"{s} {t}" for s, t in result["rewritten"].items()))
    if failed:
        result["failed"] = failed
        log.warning("%s: %d names not re-checked for corrected bars: %s", source, len(failed),
                    "; ".join(f"{s} {r}" for s, r in list(failed.items())[:10]))
    return result
