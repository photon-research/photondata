"""Ticker changes and ticker reuse.

Three pieces, kept deliberately small:

- ``derive_provider_renames`` turns a provider's corporate actions (Alpaca
  name changes, mergers, worthless removals) into rename-map entries tagged
  ``"origin": <source>``, so later syncs replace them without touching
  hand-written entries.
- ``data/ticker_overrides.json`` (reviewed, shipped with the package) settles
  what the provider cannot: a merger the index treats as the same company, a
  vendor membership list that follows a reused ticker, a ticker whose provider
  file joins two companies, a reviewed one-company crash, and so on.
- ``translate_index_events`` relabels index membership that still lists an
  old ticker after a rename, so a renamed member keeps one symbol and one
  price history.

``download_plan``/``compose_segments`` let a connector serve an override
history (for example CBS -> VIAC -> PARA -> PSKY -> SKYD) as one series under
the current ticker, and ``member_discontinuities`` is the data-sanity backstop
for index panels.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

OVERRIDES_PATH = Path(__file__).with_name("data") / "ticker_overrides.json"
OPEN_END = pd.Timestamp.max.normalize()
# Day-over-day adjusted close ratio that no real member does inside one company.
JUMP_RATIO = 10.0
# How long before a rename a point-in-time list may end the old ticker (its dates and the
# provider's rename day can differ by a day or two).
PIT_RENAME_SLACK = pd.Timedelta(days=7)

_TICKER = re.compile(r"^[A-Z]{1,6}([.\-][A-Z]{1,3})?$")
_MERGER_TYPES = ("stock_mergers", "cash_mergers", "stock_and_cash_mergers")
_PRICE_COLUMNS = ("open", "high", "low", "close", "vwap")


def _day(value) -> Optional[pd.Timestamp]:
    return None if value is None else pd.Timestamp(value).normalize()


def _iso(value: Optional[pd.Timestamp]) -> Optional[str]:
    return None if value is None else str(pd.Timestamp(value).date())


# ── reviewed overrides ────────────────────────────────────────────────


@lru_cache(maxsize=1)
def load_overrides() -> dict:
    """Return the validated package override file (empty sections if absent)."""
    data = {}
    if OVERRIDES_PATH.exists():
        data = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
    out = {
        "symbols": data.get("symbols") or {},
        "reuse": data.get("reuse") or {},
        "membership": data.get("membership") or {},
        "jumps": data.get("jumps") or {},
    }
    from photondata.storage import _validate_rename_map, _validate_reuse_map
    _validate_rename_map({k: v["history"] for k, v in out["symbols"].items()})
    _validate_reuse_map(out["reuse"])
    for symbol, entry in out["reuse"].items():
        sources = entry.get("sources")
        if sources is not None and not (
                isinstance(sources, list) and sources and all(isinstance(x, str) for x in sources)):
            raise ValueError(f"reuse {symbol}: sources must be a non-empty list of source names")
    for symbol, jumps in out["jumps"].items():
        for jump in jumps:
            if not jump.get("date") or not jump.get("reason"):
                raise ValueError(f"jumps {symbol}: every accepted jump needs date and reason")
            pd.Timestamp(jump["date"])
    for index, symbols in out["membership"].items():
        for symbol, intervals in symbols.items():
            for interval in intervals:
                if "start" not in interval or "end" not in interval:
                    raise ValueError(f"{index}/{symbol}: membership intervals need start and end")
    return out


def override_histories() -> dict[str, list[dict]]:
    return {k: v["history"] for k, v in load_overrides()["symbols"].items()}


def reuse_overrides(source: str) -> dict:
    """Reuse overrides that apply to reads from ``source``.

    An entry with ``sources`` applies only to those sources: a provider can
    file two companies under one ticker while another provider keeps the
    current company's full history (Polygon MS before 2006 vs EODHD MS).
    """
    return {k: v for k, v in load_overrides()["reuse"].items()
            if v.get("sources") is None or source in v["sources"]}


# ── provider corporate actions -> rename chains ───────────────────────


def derive_provider_renames(actions: dict, *, symbols: Optional[set] = None,
                            origin: str = "alpaca") -> dict:
    """Derive rename-map entries ``{current_ticker: segments}`` from corporate actions.

    ``actions`` is the provider payload keyed by action type (``name_changes``,
    ``stock_mergers``, ``cash_mergers``, ``stock_and_cash_mergers``,
    ``worthless_removals``). Each name change Y -> X on date D extends one
    company's chain. A company that later left through a merger or removal has
    no current ticker, so its chain is dropped.

    An old ticker that another company took on or after the rename (a name
    change into it) is tagged ``"reused_from": <date>``; membership is never
    relabelled through such a ticker. ``symbols`` keeps only chains that
    mention a relevant ticker. Every segment carries ``"origin": origin``.
    """
    left: dict[str, list[pd.Timestamp]] = {}
    for kind in _MERGER_TYPES:
        for ev in actions.get(kind) or ():
            ticker = ev.get("acquiree_symbol")
            date = ev.get("effective_date") or ev.get("process_date")
            if ticker and date:
                left.setdefault(ticker, []).append(_day(date))
    for ev in actions.get("worthless_removals") or ():
        if ev.get("symbol") and ev.get("process_date"):
            left.setdefault(ev["symbol"], []).append(_day(ev["process_date"]))
    changes = []
    for ev in actions.get("name_changes") or ():
        old, new, date = ev.get("old_symbol"), ev.get("new_symbol"), ev.get("process_date")
        if old and new and date and old != new and _TICKER.match(old) and _TICKER.match(new):
            changes.append((_day(date), old, new))
    changes.sort()
    taken: dict[str, list[pd.Timestamp]] = {}
    for date, _old, new in changes:
        taken.setdefault(new, []).append(date)

    chains: dict[str, list[dict]] = {}
    for date in sorted({d for d, _old, _new in changes}):
        # Same-day changes happen together: GDI -> IR and IR -> TT on one day
        # hand the IR ticker to Gardner Denver while Ingersoll-Rand becomes TT.
        today = [(old, new) for d, old, new in changes if d == date]
        moving = {old: chains.pop(old, None) or [{"ticker": old, "start": None, "end": None}]
                  for old, _new in today}
        for old, new in today:
            chain = moving[old]
            chain[-1]["end"] = _iso(date - pd.Timedelta(days=1))
            chain.append({"ticker": new, "start": _iso(date), "end": None})
            chains[new] = chain

    renames = {}
    for current, chain in chains.items():
        start = pd.Timestamp(chain[-1]["start"])
        if any(d >= start for d in left.get(current, ())):
            continue  # the company later left through a merger or removal
        if symbols is not None and not any(seg["ticker"] in symbols for seg in chain):
            continue
        segments = []
        for seg in chain:
            seg = {**seg, "origin": origin}
            if seg["ticker"] != current and seg["end"] is not None:
                renamed = pd.Timestamp(seg["end"]) + pd.Timedelta(days=1)
                later = [d for d in taken.get(seg["ticker"], ()) if d >= renamed]
                if later:
                    seg["reused_from"] = _iso(min(later))
            segments.append(seg)
        renames[current] = segments
    return renames


def merge_provider_entries(existing: dict, derived: dict, origin: str) -> dict:
    """Replace previous ``origin`` entries with ``derived``; keep hand-written ones."""
    merged = {k: v for k, v in existing.items() if not is_provider_entry(v, origin)}
    for key, value in derived.items():
        merged.setdefault(key, value)
    return merged


def is_provider_entry(segments: list[dict], origin: Optional[str] = None) -> bool:
    return bool(segments) and all(
        seg.get("origin") and (origin is None or seg.get("origin") == origin)
        for seg in segments
    )


# ── index membership translation ──────────────────────────────────────


def membership_aliases(rename_maps: list[dict]) -> dict:
    """Return ``{old_ticker: (current_ticker, rename_day)}``.

    Sources are provider-derived rename entries plus the override histories
    (the overrides win). Old tickers that another company took later are left
    out, as are tickers the override reuse section assigns to another company.
    """
    overrides = load_overrides()
    reused = {k: pd.Timestamp(v["current"]["start"]) for k, v in overrides["reuse"].items()}
    aliases = {}
    for rmap in [*rename_maps, override_histories()]:
        for current, segments in rmap.items():
            for seg in segments:
                ticker = seg["ticker"]
                if ticker == current or seg.get("end") is None or seg.get("reused_from"):
                    continue
                renamed = pd.Timestamp(seg["end"]) + pd.Timedelta(days=1)
                if ticker in reused and reused[ticker] >= renamed:
                    aliases.pop(ticker, None)
                    continue
                aliases[ticker] = (current, renamed)
    return aliases


def translate_index_events(events: pd.DataFrame, aliases: dict,
                           corrections: Optional[dict] = None, *,
                           ends_at_rename: bool = False) -> pd.DataFrame:
    """Relabel lagging old tickers to the current one, then apply corrections.

    A membership row for old ticker Y is relabelled to Y's current ticker only
    when the vendor still lists Y after the rename (the row starts on or before
    the rename day and ends after it). That is a vendor lag; a row that ended by
    the rename or started after it may belong to another company.

    ``ends_at_rename`` is for a list that names each member by its ticker on the
    day, where Y's row ends the day before the rename: a row that ends up to
    ``PIT_RENAME_SLACK`` before the rename day is relabelled too. A row that
    ended earlier is left alone, as above.

    ``corrections`` (``{symbol: [{"start", "end"}, ...]}``) replaces every
    interval of the listed symbols; an empty list removes the symbol. They
    apply only when the vendor rows mention a listed symbol, so an unrelated
    membership list is returned unchanged.
    """
    if corrections and not set(corrections) & set(events["symbol"]):
        corrections = None
    if events.empty or (not aliases and not corrections):
        return events
    rows = events.to_dict("records")
    touched = set()
    for _ in range(8):  # resolves A -> B -> C chains
        changed = False
        for row in rows:
            target = aliases.get(row["symbol"])
            if target and row["start_date"] <= target[1] and (
                    row["end_date"] > target[1]
                    or (ends_at_rename and row["end_date"] >= target[1] - PIT_RENAME_SLACK)):
                row["symbol"] = target[0]
                touched.add(target[0])
                changed = True
        if not changed:
            break
    if corrections:
        rows = [r for r in rows if r["symbol"] not in corrections]
        for symbol, intervals in corrections.items():
            for interval in intervals:
                end = _day(interval["end"])
                rows.append({
                    "symbol": symbol,
                    "vendor_code": "override",
                    "start_date": _day(interval["start"]) or pd.Timestamp("1900-01-01"),
                    "end_date": OPEN_END if end is None else end,
                    "name": interval.get("name", ""),
                    "is_active_now": int(end is None),
                    "is_delisted": 0,
                })
    out = pd.DataFrame(rows, columns=events.columns) if rows else events.iloc[0:0]
    if touched:
        out = _merge_overlaps(out, touched)
    return out.reset_index(drop=True)


def _merge_overlaps(events: pd.DataFrame, symbols: set) -> pd.DataFrame:
    counts = events["symbol"].value_counts()
    symbols = {s for s in symbols if counts.get(s, 0) > 1}
    if not symbols:
        return events
    keep = events[~events["symbol"].isin(symbols)]
    merged = []
    for _, group in events[events["symbol"].isin(symbols)].groupby("symbol", sort=False):
        current = None
        for row in group.sort_values("start_date").to_dict("records"):
            # start - 1 day, not end + 1 day: an open end is the last representable day (2262-04-11)
            if current is not None and row["start_date"] - pd.Timedelta(days=1) <= current["end_date"]:
                current["end_date"] = max(current["end_date"], row["end_date"])
                continue
            if current is not None:
                merged.append(current)
            current = dict(row)
        merged.append(current)
    return pd.concat([keep, pd.DataFrame(merged, columns=events.columns)], ignore_index=True)


# ── composing an override history into one series ─────────────────────


def download_plan(symbol: str, timeframe: str, start, end) -> Optional[list[dict]]:
    """Return the override segments overlapping ``[start, end]`` for ``symbol``.

    Only daily bars are composed. ``None`` means: download ``symbol`` as usual.
    Each segment carries ``asof`` (its last day) so providers that map tickers
    by date resolve the right company.
    """
    history = override_histories().get(str(symbol).upper())
    if not history or str(timeframe).lower() not in ("1d", "day", "1day"):
        return None
    lo, hi = _day(start), _day(end)
    plan = []
    for seg in history:
        seg_start, seg_end = _day(seg["start"]), _day(seg["end"])
        if (hi is not None and seg_start is not None and seg_start > hi) or \
                (lo is not None and seg_end is not None and seg_end < lo):
            continue
        plan.append({
            "ticker": seg["ticker"],
            "start": max([d for d in (lo, seg_start) if d is not None], default=None),
            "end": min([d for d in (hi, seg_end) if d is not None], default=None),
            "asof": _iso(seg_end),
        })
    if len(plan) == 1 and plan[0]["ticker"] == str(symbol).upper():
        return None
    return plan


def compose_segments(symbol: str, plan: list[dict], adjusted: bool,
                     fetch: Callable[[dict, bool], pd.DataFrame]) -> pd.DataFrame:
    """Fetch every planned segment and return one series labelled ``symbol``.

    ``fetch(segment, adjusted)`` returns the provider frame for one segment.
    Adjusted segments are rescaled at each boundary so the adjusted/raw ratio
    is continuous (the later company's adjustment basis wins). The series is
    refused, with a failure reason, when a segment fails or when the raw close
    moves ``JUMP_RATIO`` or more across a boundary (a wrong ticker or date in
    the override). A partial history would silently drop the older company.
    """
    symbol = str(symbol).upper()

    def failed(reason):
        out = pd.DataFrame()
        out.attrs["_flexdata_failed_symbols"] = {symbol: reason}
        return out

    parts, raws = [], []
    for seg in plan:
        for adj in ((True, False) if adjusted else (False,)):
            frame = fetch(seg, adj)
            failures = frame.attrs.get("_flexdata_failed_symbols") or {}
            if failures:
                return failed(f"history segment {seg['ticker']}: {next(iter(failures.values()))}")
            (parts if adj == adjusted else raws).append(_clip(frame, seg))
    if not adjusted:
        raws = parts
    for i in range(len(parts) - 1):
        older, newer = raws[i], raws[i + 1]
        if older.empty or newer.empty:
            continue
        ratio = newer["close"].iloc[0] / older["close"].iloc[-1]
        if not (1 / JUMP_RATIO < ratio < JUMP_RATIO):
            return failed(
                f"history {plan[i]['ticker']} -> {plan[i + 1]['ticker']}: raw close moved "
                f"{ratio:.4g}x across the boundary; check ticker_overrides.json"
            )
    if adjusted:
        for i in range(len(parts) - 2, -1, -1):
            older, newer = parts[i], parts[i + 1]
            if older.empty or newer.empty or raws[i].empty or raws[i + 1].empty:
                continue
            new_factor = newer["close"].iloc[0] / raws[i + 1]["close"].iloc[0]
            old_factor = older["close"].iloc[-1] / raws[i]["close"].iloc[-1]
            if not (np.isfinite(new_factor) and np.isfinite(old_factor)) or old_factor == 0:
                continue
            scale = new_factor / old_factor
            older = older.copy()
            for col in _PRICE_COLUMNS:
                if col in older.columns:
                    older[col] = older[col] * scale
            if "volume" in older.columns:
                older["volume"] = older["volume"] / scale
            parts[i] = older  # the next (earlier) boundary aligns to this rescaled part
    frames = [p for p in parts if not p.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = symbol
    return out.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)


def _clip(frame: pd.DataFrame, seg: dict) -> pd.DataFrame:
    if frame is None or frame.empty or "time" not in frame.columns:
        return pd.DataFrame()
    day = pd.to_datetime(frame["time"]).dt.normalize()
    mask = pd.Series(True, index=frame.index)
    if seg["start"] is not None:
        mask &= day >= seg["start"]
    if seg["end"] is not None:
        mask &= day <= seg["end"]
    return frame[mask].sort_values("time").reset_index(drop=True)


# ── data-sanity backstop for index panels ─────────────────────────────


def member_discontinuities(df: pd.DataFrame, member_column: str) -> dict[str, str]:
    """Return ``{symbol: reason}`` for members whose adjusted close jumps by
    ``JUMP_RATIO`` or more between two consecutive member rows.

    Inside one company an adjusted series does not move 10x in a day; when it
    does, the rows almost always join two companies under one ticker (or a
    split the provider never applied). Jumps outside membership are ignored:
    a ticker reused after the member left does not harm a membership panel.
    Reviewed one-company crashes in the override ``jumps`` section (Lehman on
    2008-09-15) are served; a jump on any other day still drops the symbol.
    """
    if df.empty or "close" not in df.columns or member_column not in df.columns:
        return {}
    frame = pd.DataFrame({
        "symbol": df.index.get_level_values("symbol").astype(str),
        "time": pd.to_datetime(df.index.get_level_values("time")),
        "close": pd.to_numeric(df["close"], errors="coerce").to_numpy(),
        "member": df[member_column].fillna(False).astype(bool).to_numpy(),
    }).sort_values(["symbol", "time"])
    frame = frame[frame["close"] > 0]
    prev_close = frame.groupby("symbol")["close"].shift()
    prev_member = frame.groupby("symbol")["member"].shift(fill_value=False)
    ratio = frame["close"] / prev_close
    bad = frame[(frame["member"] & prev_member) & ((ratio >= JUMP_RATIO) | (ratio <= 1 / JUMP_RATIO))]
    accepted = {(symbol, pd.Timestamp(jump["date"]))
                for symbol, jumps in load_overrides()["jumps"].items() for jump in jumps}
    if accepted and not bad.empty:
        keys = zip(bad["symbol"], bad["time"].dt.normalize())
        bad = bad[[key not in accepted for key in keys]]
    reasons = {}
    for symbol, group in bad.groupby("symbol"):
        row = group.iloc[0]
        r = float(ratio.loc[row.name])
        reasons[symbol] = (
            f"suspect ticker discontinuity: adjusted close moved {r:.4g}x on "
            f"{row['time'].date()} while an index member (two companies under one "
            "ticker?); symbol not served. Settle it in ticker_overrides.json."
        )
    return reasons
