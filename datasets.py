"""Catalog datasets: Binance USD-M data other than trade klines, plus exchange specs and daily market cap.

One ``Dataset`` row per dataset in ``CATALOG``. Each symbol is stored at
``<root>/binance/crypto/data/<name>/<SYMBOL>.parquet``. The key column ``time`` holds
``time_end`` (the end of the interval, the reading time, or the settlement time), next to
``available_at = time_end + publish_delay`` and the row's fields. A ``state.json`` in the same
folder keeps per symbol ``start``, ``end``, ``last_updated``, ``missing_chunks`` (file labels that
failed or are absent inside the symbol's listed range; retried on every update) and ``cut``.

Sources: ``binance_vision`` rows (files from data.binance.vision), ``specs`` (one exchangeInfo
snapshot per run, stored as a change log), ``market_cap_1d`` (seeded from a CSV, no updater here).
A row with ``view_of`` has no files of its own: it reads its base row's files through a filter.
``derived`` fields are computed at read time from stored data, never stored.

The client methods on ``FlexData`` (``update_dataset``, ``update_datasets``, ``get_dataset``,
``datasets``) are thin wrappers over the functions here.
"""
from __future__ import annotations

import io
import json
import math
import os
import zipfile
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from photondata.crypto import CRYPTO_SOURCE, DEFAULT_CRYPTO_START
from photondata.storage import ParquetStore, _file_lock, atomic_replace
from photondata.utils import (
    exclude_sync_conflict_artifacts, log, normalize_symbols, sanitize_symbol, symbol_from_path,
)

MAX_REQUESTS_PER_SECOND = 3  # Binance Vision pace for dataset updates (listing pages and files)


@dataclass(frozen=True)
class Dataset:
    name: str                  # API and script name
    source: str                # fetcher: "binance_vision", "binance_exchangeinfo" or "csv_seed"
    bv_type: str               # Binance Vision data type folder
    interval: Optional[str]    # interval folder ("1h"), None when the type has none
    listing: str               # where symbols and files are listed: "monthly+daily", "daily" or "monthly"
    layout: str                # CSV layout, a key of LAYOUTS
    time_kind: str             # "interval", "point" or "event"
    cadence: str               # expected spacing of records
    time_end: str              # "open+interval", "create_time", "calc_time_floor_1s", "fetch_time" or "date+1d"
    publish_delay: str         # added to time_end to give available_at
    max_age: Optional[str]     # carry limit for reads (None for events)
    fields: tuple              # (field, raw CSV column) pairs; numeric (float64)
    cut_verified_end: bool     # at ingest, drop records after the delivery passed in ``deliveries``
    freshness: str             # how current the data can be: "yesterday", "end_of_last_month" or "today"
    extra_columns: tuple = ()  # stored and readable columns that are not numeric fields (text, flags)
    view_of: Optional[str] = None   # a view reads this row's files; no files of its own
    derived: tuple = ()        # (field, kind, args) computed at read time, in order; see _add_derived


_OHLC = (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"))

CATALOG = (
    Dataset("mark_1h", "binance_vision", "markPriceKlines", "1h", "monthly+daily", "kline", "interval",
            "1h", "open+interval", "0s", "1h", _OHLC, True, "yesterday"),
    Dataset("premium_1h", "binance_vision", "premiumIndexKlines", "1h", "monthly+daily", "kline", "interval",
            "1h", "open+interval", "0s", "1h", _OHLC, True, "yesterday"),
    Dataset("funding", "binance_vision", "fundingRate", None, "monthly", "funding", "event",
            "settlement", "calc_time_floor_1s", "0s", None,
            (("rate", "last_funding_rate"), ("interval_hours", "funding_interval_hours")),
            True, "end_of_last_month",
            # mark: open of the mark_1h interval starting at the settlement floored to the hour: the mark at the
            # settlement instant (measured 3x closer to Binance's settlement markPrice than the previous close).
            derived=(("mark", "hour_start_join", ("mark_1h", "open")), ("rate_x_mark", "product", ("rate", "mark")))),
    Dataset("metrics_5m", "binance_vision", "metrics", None, "daily", "metrics", "point",
            "5m", "create_time", "0s", "5m",
            (("oi", "sum_open_interest"), ("oi_value", "sum_open_interest_value"),
             ("top_account_ratio", "count_toptrader_long_short_ratio"),
             ("top_position_ratio", "sum_toptrader_long_short_ratio"),
             ("account_ratio", "count_long_short_ratio"),
             ("taker_ratio", "sum_taker_long_short_vol_ratio")),
            True, "yesterday"),
    # One exchangeInfo snapshot a run, written only where a value changed (a change log).
    Dataset("specs", "binance_exchangeinfo", None, None, None, None, "point",
            "1d", "fetch_time", "0s", "3650d",
            (("tick_size", "binance_tick_size"), ("lot_step", "binance_lot_step"),
             ("min_qty", "binance_min_qty"), ("max_qty", "binance_max_qty"),
             ("market_lot_step", "binance_market_lot_step"), ("market_min_qty", "binance_market_min_qty"),
             ("market_max_qty", "binance_market_max_qty"), ("min_notional", "binance_min_notional"),
             ("onboard_date", None), ("delivery_date", None)),
            False, "today", extra_columns=("contract_type", "status", "seed")),
    # publish_delay 1h is provisional: set it from publication evidence (when day D's value first appears).
    # max_age 8d: only real observations are stored; a read carries the last one up to 8 days, then missing.
    # Seeded from a CSV with ``seed_market_cap``; this release has no updater for it.
    Dataset("market_cap_1d", "csv_seed", None, None, None, None, "point",
            "1d", "date+1d", "1h", "8d", (("market_cap", "market_cap"),), False, "yesterday"),
)
# Whole-hour readings of metrics_5m (time_end minute and second 0); reads the metrics_5m files.
CATALOG += (replace(next(r for r in CATALOG if r.name == "metrics_5m"),
                    name="metrics_1h", cadence="1h", max_age="1h", view_of="metrics_5m"),)


def get_row(name: str) -> Dataset:
    for row in CATALOG:
        if row.name == name:
            return row
    raise KeyError(f"Unknown dataset {name!r}; catalog: {[r.name for r in CATALOG]}")


# ── layouts ──────────────────────────────────────────────────────────

_KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
               "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
_METRICS_COLS = ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
                 "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
                 "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
_FUNDING_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def _read_csv(content: bytes, names: list[str]) -> pd.DataFrame:
    """The single CSV in a Binance Vision zip; older files have no header row."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        text = zf.read(zf.namelist()[0]).decode("utf-8", errors="replace")
    has_header = text.lstrip().split(",", 1)[0].strip().lower() == names[0]
    if has_header:
        df = pd.read_csv(io.StringIO(text))
        df.columns = [str(c).strip().lower() for c in df.columns]
        return df
    return pd.read_csv(io.StringIO(text), header=None, names=names)


def _epoch(values: pd.Series) -> pd.Series:
    """Epoch numbers to UTC tz-naive times; microseconds when the magnitude says so (2025+ spot files)."""
    numbers = pd.to_numeric(values, errors="coerce")
    unit = "us" if numbers.dropna().abs().median() > 100_000_000_000_000 else "ms"
    return pd.to_datetime(numbers, unit=unit).astype("datetime64[ns]")


def _parse_kline(content: bytes) -> pd.DataFrame:
    df = _read_csv(content, _KLINE_COLS)
    df["t"] = _epoch(df["open_time"])
    return df


def _parse_metrics(content: bytes) -> pd.DataFrame:
    df = _read_csv(content, _METRICS_COLS)
    raw = df["create_time"]
    df["t"] = (_epoch(raw) if pd.api.types.is_numeric_dtype(raw)
               else pd.to_datetime(raw, errors="coerce").astype("datetime64[ns]"))
    return df


def _parse_funding(content: bytes) -> pd.DataFrame:
    df = _read_csv(content, _FUNDING_COLS)
    df["t"] = _epoch(df["calc_time"])
    return df


LAYOUTS = {"kline": _parse_kline, "metrics": _parse_metrics, "funding": _parse_funding}


def _columns(row: Dataset) -> list[str]:
    raw_time = ["time_raw"] if row.time_end == "calc_time_floor_1s" else []
    return ["time", "available_at", *[f for f, _ in row.fields], *raw_time, *row.extra_columns]


def _normalize(df: pd.DataFrame, row: Dataset) -> pd.DataFrame:
    df = df[_columns(row)].copy()
    for col in ("time", "available_at", "time_raw"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col]).astype("datetime64[ns]")
    for field, _ in row.fields:
        df[field] = df[field].astype("float64")
    df = df.dropna(subset=["time"]).drop_duplicates(subset=["time"], keep="last")
    return df.sort_values("time").reset_index(drop=True)


def parse_file(row: Dataset, content: bytes) -> pd.DataFrame:
    """One Binance Vision zip to the stored frame: time (= time_end), available_at, fields[, time_raw]."""
    raw = LAYOUTS[row.layout](content)
    t = raw["t"]
    if row.time_end == "open+interval":
        time_end = t + pd.Timedelta(row.interval)
    elif row.time_end == "create_time":
        time_end = t
    elif row.time_end == "calc_time_floor_1s":
        time_end = t.dt.floor("1s")   # settlements carry a few ms of jitter (...001, ...003, ...005)
    else:
        raise ValueError(f"Unknown time_end rule {row.time_end!r}")
    out = pd.DataFrame({"time": time_end, "available_at": time_end + pd.Timedelta(row.publish_delay)})
    for field, col in row.fields:
        out[field] = pd.to_numeric(raw[col], errors="coerce")
    if row.time_end == "calc_time_floor_1s":
        out["time_raw"] = t
    return _normalize(out, row)


def _record_day(row: Dataset, time_end) -> pd.Series:
    """The UTC day a record belongs to (the day its file covers): interval rows by their start,
    a daily value (``date+1d``) by its date."""
    t = pd.to_datetime(time_end)
    if row.time_kind == "interval":
        t = t - pd.Timedelta(row.interval)
    elif row.time_end == "date+1d":
        t = t - pd.Timedelta(days=1)
    return t.dt.normalize() if isinstance(t, pd.Series) else t.normalize()


# ── storage ──────────────────────────────────────────────────────────

def _folder(root, name: str) -> Path:
    return Path(root) / CRYPTO_SOURCE / "data" / name


def _path(root, name: str, symbol: str) -> Path:
    return _folder(root, name) / f"{sanitize_symbol(symbol)}.parquet"


def _read_state(root, name: str) -> dict:
    path = _folder(root, name) / "state.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        log.warning("dataset state read failed for %s (%s); treating as empty", name, e)
        return {}


def _write_state_entries(root, name: str, entries: dict) -> bool:
    """Merge symbols' state entries under the folder lock; write only when one changed."""
    store = ParquetStore(root)
    path = _folder(root, name) / "state.json"
    with _file_lock(store._source_dir(CRYPTO_SOURCE), path):
        state = _read_state(root, name)
        changed = {s: e for s, e in entries.items() if state.get(s) != e}
        if not changed:
            return False
        state.update(changed)
        with atomic_replace(path) as tmp:
            tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
        return True


def _write_state_entry(root, name: str, symbol: str, entry: dict) -> bool:
    return _write_state_entries(root, name, {symbol: entry})


def _touch_last_updated(root, name: str, symbol: str, day: str) -> bool:
    """Move only ``last_updated`` of an existing entry forward to ``day`` (ISO date); never back, never other keys."""
    store = ParquetStore(root)
    path = _folder(root, name) / "state.json"
    with _file_lock(store._source_dir(CRYPTO_SOURCE), path):
        state = _read_state(root, name)
        entry = state.get(symbol)
        if entry is None or entry.get("last_updated", "") >= day:
            return False
        entry["last_updated"] = day
        with atomic_replace(path) as tmp:
            tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
        return True


def _merge(root, row: Dataset, symbol: str, new: Optional[pd.DataFrame],
           end_bound: Optional[pd.Timestamp]) -> tuple[bool, Optional[pd.DataFrame]]:
    """Merge new records into the symbol's file (new wins on equal time); write only on a change."""
    store = ParquetStore(root)
    path = _path(root, row.name, symbol)
    with _file_lock(store._source_dir(CRYPTO_SOURCE), path):
        old = _normalize(pd.read_parquet(path), row) if path.exists() else None
        parts = [p for p in (old, new) if p is not None and not p.empty]
        if not parts:
            return False, old
        merged = _normalize(pd.concat(parts, ignore_index=True), row)
        if end_bound is not None:
            merged = merged[merged["time"] <= end_bound].reset_index(drop=True)
        if old is not None and merged.equals(old):
            return False, old
        store.write_parquet_atomic(path, merged)
        return True, merged


# ── delisting cut ────────────────────────────────────────────────────

def _now() -> pd.Timestamp:
    """Current UTC time, tz-naive."""
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _yesterday() -> date:
    return datetime.now(timezone.utc).date() - timedelta(days=1)


def _verified_end(row: Dataset, symbol: str, deliveries: Optional[dict]):
    """(time_end bound, how): the delivery passed in; otherwise (None, "unverified") and nothing is cut.
    Leftover padding after a delisting is harmless: consumers attach dataset values to trade bars only."""
    if not row.cut_verified_end:
        return None, "none"
    if deliveries and symbol in deliveries:
        delivery = pd.Timestamp(deliveries[symbol])
        if delivery.tzinfo is not None:
            delivery = delivery.tz_convert("UTC").tz_localize(None)
        # The kline opening at delivery holds the settlement trades (kept, as in the klines path).
        bound = delivery + pd.Timedelta(row.interval) if row.time_kind == "interval" else delivery
        return bound, "delivery"
    return None, "unverified"


# ── update ───────────────────────────────────────────────────────────

def _days(first: date, last: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((last - first).days + 1)] if first <= last else []


def _label_days(label: str) -> list[date]:
    if len(label) == 7:
        first = date(int(label[:4]), int(label[5:7]), 1)
        return _days(first, (pd.Timestamp(first) + pd.offsets.MonthEnd(0)).date())
    return [date.fromisoformat(label)]


def _plan_days(row: Dataset, entry: dict, start, end_day: date, stored_days: set) -> list[date]:
    """Days to fetch: after the stored end, plus, when ``start`` is given, the days in [start, end]
    without stored records (a backward backfill stops at ``end``; a later one can fill what is left)."""
    lo = pd.Timestamp(start).date() if start is not None else None
    if not entry.get("end"):
        return _days(lo or date.fromisoformat(DEFAULT_CRYPTO_START), end_day)
    last_day = _record_day(row, entry["end"]).date()
    days = set(_days(last_day + timedelta(days=1), end_day))
    if lo is not None:
        days |= {d for d in _days(lo, end_day) if d not in stored_days}
    return sorted(days)


def _connector():
    from photondata.connectors.binance_vision import BinanceVisionConnector
    conn = BinanceVisionConnector()
    conn._min_interval = 1.0 / MAX_REQUESTS_PER_SECOND
    return conn


def _update_symbol(root, row: Dataset, conn, symbol: str, entry: dict, start, end_day: date,
                   deliveries: Optional[dict]) -> tuple[dict, bool, list[str]]:
    """Fetch, cut and merge one symbol. Returns (new state entry, wrote, non-404 errors)."""
    bound, cut = _verified_end(row, symbol, deliveries)
    bound_day = _record_day(row, bound).date() if bound is not None else None
    sym_end = min(end_day, bound_day) if bound is not None else end_day
    path = _path(root, row.name, symbol)
    stored_days = set()
    if start is not None and path.exists():
        stored_days = set(_record_day(row, pd.read_parquet(path, columns=["time"])["time"]).dt.date)
    days = _plan_days(row, entry, start, sym_end, stored_days)
    retry = [label for label in entry.get("missing_chunks", [])
             if bound_day is None or _label_days(label)[0] <= bound_day]   # nothing is due after a delivery
    # Retry days stop at the effective end; the rest of a label stays pending for a later run.
    retry_days = sorted({d for label in retry for d in _label_days(label) if d <= sym_end})
    keep = set(days) | set(retry_days)
    stored_first = _record_day(row, entry["start"]).date() if entry.get("start") else None
    frames, got_days, missing, errors = [], set(), set(), []
    month_holes: set[date] = set()
    daily = "daily" in row.listing

    def take(chunks):
        for label, content, err in chunks:
            if err is not None:
                missing.add(label)
                if not isinstance(err, FileNotFoundError):
                    errors.append(f"{label}: {type(err).__name__}: {err}")
                continue
            try:
                frame = parse_file(row, content)
            except Exception as e:  # a corrupt file is a missing chunk, retried next time
                missing.add(label)
                errors.append(f"{label}: parse {type(e).__name__}: {e}")
                continue
            record_days = _record_day(row, frame["time"]).dt.date
            planned = set(_label_days(label)) & keep
            own = record_days.isin(list(planned))
            if bound is not None:   # only records that survive the delivery cut count
                own &= frame["time"] <= bound
            if len(label) == 7 and daily:   # days a monthly file lacks go to its daily files (below)
                month_holes.update(planned - set(record_days[own]))
            if not own.any():   # empty, misdated or wholly cut file: still a hole
                if not (len(label) == 7 and daily):
                    missing.add(label)
                continue
            frames.append(frame[own])
            got_days.update(record_days[own])

    take(conn.download_dataset_chunked(row.bv_type, symbol, row.interval, row.listing, days,
                                       retry_days=retry_days, listed_from=stored_first))
    # A monthly file can lack whole days that its daily files have (Binance Vision's June 2026 mark and premium
    # files miss 06-29). Fetch the daily file for each such day inside the symbol's known span; a day still
    # without records stays a missing day label, retried next run. Days outside the span (before a listing, after
    # the last record) are not holes.
    if month_holes:
        known = set(got_days) | ({stored_first} if stored_first else set())
        if entry.get("end"):
            known.add(_record_day(row, entry["end"]).date())
        holes = sorted(d for d in month_holes if known and min(known) < d < max(known) and d <= sym_end)
        if holes:
            take(conn.download_dataset_chunked(row.bv_type, symbol, row.interval, "daily", holes,
                                               retry_days=holes))
            missing.update(d.isoformat() for d in holes if d not in got_days)

    def recovered(label):   # a day label needs that exact day; a month label any of its days, none deferred
        due = [d for d in _label_days(label) if d <= _yesterday()]
        return bool(due) and max(due) <= sym_end and any(d in got_days for d in due)

    still_missing = {label for label in set(retry) | missing if not recovered(label)}
    new = pd.concat(frames, ignore_index=True) if frames else None
    wrote, merged = _merge(root, row, symbol, new, bound)
    if merged is None or merged.empty:
        if not still_missing:
            return entry, wrote, errors
        merged_bounds = {}
    else:
        merged_bounds = {"start": str(merged["time"].min()), "end": str(merged["time"].max())}
    new_entry = {**merged_bounds, "missing_chunks": sorted(still_missing), "cut": cut,
                 "last_updated": str(datetime.now(timezone.utc).date())}
    return new_entry, wrote, errors


def update_dataset(root, name: str, symbols=None, start=None, end=None, deliveries=None) -> dict:
    """Bring one catalog dataset up to ``end`` (default yesterday UTC); idempotent.

    symbols default to every symbol the Binance Vision listing has for the row (new listings come
    from the listing, not from state). ``start`` earlier than a symbol's stored start backfills that
    part; otherwise each symbol resumes after its stored end, and its ``missing_chunks`` are retried.
    ``deliveries`` ({symbol: delivery time, UTC}) is the verified end for delisted contracts; no
    exchangeInfo call is made here.

    ``specs`` takes one exchangeInfo snapshot (symbols, start and end are ignored); ``market_cap_1d``
    is seeded from a CSV (``seed_market_cap``) and has no updater here; a view does nothing.
    """
    row = get_row(name)
    if row.view_of:
        return {"success": 0, "failed": 0, "written": 0, "view_of": row.view_of,
                "message": f"{name} is a view of {row.view_of}; update {row.view_of}"}
    if row.source == "binance_exchangeinfo":
        return _update_specs(root, row)
    if row.source == "csv_seed":
        return {"success": 0, "failed": 0, "written": 0,
                "skipped": f"{name} is not included in this release; load caps with seed_market_cap"}
    conn = _connector()
    end_day = min(pd.Timestamp(end).date(), _yesterday()) if end is not None else _yesterday()
    syms = normalize_symbols(symbols) if symbols is not None \
        else conn.list_dataset_symbols(row.bv_type, row.listing)
    source_dir = ParquetStore(root)._source_dir(CRYPTO_SOURCE)
    result = {"success": 0, "failed": 0, "failed_symbols": [], "written": 0, "missing_chunks": 0}
    reasons: dict[str, str] = {}
    for sym in syms:
        # One update per symbol at a time: state is read, merged and written under the symbol's lock.
        with _file_lock(source_dir, _path(root, name, sym)):
            prior = _read_state(root, name).get(sym, {})
            try:
                entry, wrote, errors = _update_symbol(root, row, conn, sym, prior, start, end_day, deliveries)
            except Exception as e:  # e.g. the listing failed; state unchanged, the next run tries again
                log.warning("dataset %s update failed for %s: %s", name, sym, e)
                errors, wrote, entry = [f"{type(e).__name__}: {e}"], False, None
            if entry and entry != prior:
                _write_state_entry(root, name, sym, entry)
        result["written"] += int(wrote)
        result["missing_chunks"] += len((entry or {}).get("missing_chunks", []))
        if errors:
            result["failed"] += 1
            result["failed_symbols"].append(sym)
            reasons[sym] = "; ".join(errors[:5]) + (f" (+{len(errors) - 5} more)" if len(errors) > 5 else "")
        else:
            result["success"] += 1
    if reasons:
        result["failure_reasons"] = reasons
    log.info("dataset %s: %d ok, %d failed, %d files written, %d missing chunks",
             name, result["success"], result["failed"], result["written"], result["missing_chunks"])
    if row.name == "funding" and end is None:
        result["tail"] = _update_funding_tail(root, row, syms, deliveries, named=symbols is not None,
                                              failed=result["failed_symbols"])
    return result


# ── funding tail (public fapi fundingRate) ───────────────────────────
# Binance Vision publishes funding a month at a time, so a read could be up to ~45 days old. The public
# fundingRate endpoint (no key) gives the same settlements (rate and calc time equal to the millisecond, checked
# 2026-12-16 on BTCUSDT, 1000PEPEUSDT, AXSUSDT), so the nightly update adds the settlements after the stored end.
# A tail failure leaves the stored file as it was and does not fail the dataset. After the first run the stored
# end stays current, so the monthly files are not fetched again and funding comes from the endpoint.

_FAPI = "https://fapi.binance.com"
FUNDING_REST_PER_SECOND = 1.5   # the endpoint shares 500 requests / 5 min per IP
_FUNDING_REST_LIMIT = 1000


class BinanceBanned(ConnectionError):
    """Binance answered 418/429 or the host-wide ban file is set: no more calls this run."""


_rest_session = None
_rest_last = 0.0


def _fapi_get(path: str, params: dict):
    """One public fapi GET (JSON), paced and obeying the host-wide Binance ban file."""
    import time
    import requests
    from photondata.connectors import binance_ban
    global _rest_session, _rest_last
    if binance_ban.banned_until() is not None:
        raise BinanceBanned("host-wide Binance ban file is set")
    wait = _rest_last + 1.0 / FUNDING_REST_PER_SECOND - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _rest_last = time.monotonic()
    _rest_session = _rest_session or requests.Session()
    resp = _rest_session.get(_FAPI + path, timeout=30, params=params)
    if resp.status_code in (418, 429):
        binance_ban.record_ban(binance_ban.ban_expiry(resp.text, resp.headers))
        raise BinanceBanned(f"binance HTTP {resp.status_code}")
    resp.raise_for_status()
    return resp.json()


def _funding_rest_get(symbol: str, start_ms: int) -> list[dict]:
    """One fundingRate page from ``start_ms``, oldest first."""
    return _fapi_get("/fapi/v1/fundingRate", {"symbol": symbol, "startTime": int(start_ms),
                                               "limit": _FUNDING_REST_LIMIT})


def _funding_rest_frame(rows: list[dict], row: Dataset, prev_time) -> pd.DataFrame:
    """REST settlements as stored rows. The endpoint has no interval, so interval_hours is the gap from the
    settlement before (for a symbol's first row, the gap to the next one). That equals Vision's own field on
    99.97% of the 3.1M stored settlements (2026-12-16); it differs only around an interval switch or a skipped
    settlement, e.g. ARTYUSDT 2026-12-14 21:00, the first 1h settlement after an 8h one at 16:00, reads 5."""
    raw = pd.to_datetime(pd.Series([r["fundingTime"] for r in rows], dtype="int64"), unit="ms")
    time_end = raw.dt.floor("1s")
    out = pd.DataFrame({"time": time_end, "available_at": time_end + pd.Timedelta(row.publish_delay),
                        "rate": pd.to_numeric(pd.Series([r["fundingRate"] for r in rows]), errors="coerce"),
                        "time_raw": raw})
    out = out.dropna(subset=["rate"]).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    gaps = out["time"].diff()
    if prev_time is not None and len(out):
        gaps.iloc[0] = out["time"].iloc[0] - prev_time
    elif len(out) > 1:
        gaps.iloc[0] = gaps.iloc[1]
    out["interval_hours"] = (gaps.dt.total_seconds() / 3600).round()
    return _normalize(out, row)


def _trading_from_specs(root) -> list[str]:
    """Contracts whose latest stored specs snapshot says TRADING (a contract listed this month is in it before
    Binance Vision has a monthly file for it)."""
    row = get_row("specs")
    out = []
    for sym in stored_symbols(root, row.name):
        last = _normalize(pd.read_parquet(_path(root, row.name, sym)), row).iloc[-1]
        if last["status"] == "TRADING" and "QUARTER" not in str(last["contract_type"]):   # dated futures have no funding
            out.append(sym)
    return out


DELIVERED_ASK_DAYS = 31   # a contract delivered this lately is still asked, up to its delivery


def _update_funding_tail(root, row: Dataset, symbols, deliveries: Optional[dict], named: bool = True,
                         failed=()) -> dict:
    """Add each contract's settlements after its stored end, capped at a delivery. Vision resumes the day after
    the stored end, so a contract delivered within DELIVERED_ASK_DAYS is still asked up to its delivery (else its
    last settlements would be lost); one delivered before that is not asked. With no symbols named, the contracts
    the stored specs show TRADING are asked too. A contract without stored rows whose files ``failed`` in this run
    is left to the next one: its stored end would come from the tail, and the history before it never be asked."""
    now = _now()
    delivered = {sym: pd.Timestamp(t) for sym, t in (deliveries or {}).items() if pd.Timestamp(t) <= now}
    done = {sym for sym, t in delivered.items() if t < now - pd.Timedelta(days=DELIVERED_ASK_DAYS)}
    if not named:
        symbols = list(dict.fromkeys([*symbols, *_trading_from_specs(root)]))
    first_of_last_month = (now.normalize().replace(day=1) - pd.offsets.MonthBegin(1))
    source_dir = ParquetStore(root)._source_dir(CRYPTO_SOURCE)
    out = {"asked": 0, "written": 0, "failed": 0, "failed_symbols": []}
    banned = False
    for sym in [s for s in symbols if s not in done]:
        if banned:
            out["failed"] += 1
            out["failed_symbols"].append(sym)
            continue
        path = _path(root, row.name, sym)
        with _file_lock(source_dir, path):
            stored = _normalize(pd.read_parquet(path), row) if path.exists() else None
            has_rows = stored is not None and not stored.empty
            if not has_rows and sym in failed:
                continue
            end = stored["time"].max() if has_rows else None
            start_ms = (int(stored["time_raw"].max().value // 10**6) + 1 if has_rows
                        else int(first_of_last_month.value // 10**6))
            out["asked"] += 1
            try:
                rows = []
                while True:
                    page = _funding_rest_get(sym, start_ms)
                    rows += page
                    if len(page) < _FUNDING_REST_LIMIT:
                        break
                    start_ms = int(page[-1]["fundingTime"]) + 1
            except Exception as e:   # the stored file stays; the next run asks again
                banned = isinstance(e, BinanceBanned)
                log.warning("dataset funding tail failed for %s: %s", sym, e)
                out["failed"] += 1
                out["failed_symbols"].append(sym)
                continue
            if not rows:
                continue
            new = _funding_rest_frame(rows, row, end)
            if end is not None:
                new = new[new["time"] > end]   # a stored settlement is never overwritten by the tail
            if new.empty:
                continue
            wrote, merged = _merge(root, row, sym, new, delivered.get(sym))
            if wrote:
                prior = _read_state(root, row.name).get(sym, {})
                _write_state_entry(root, row.name, sym, {
                    **prior, "start": str(merged["time"].min()), "end": str(merged["time"].max()),
                    "missing_chunks": prior.get("missing_chunks", []), "cut": prior.get("cut", "none"),
                    "last_updated": str(now.date())})
                out["written"] += 1
    log.info("dataset funding tail: %d asked, %d written, %d failed", out["asked"], out["written"], out["failed"])
    return out


def update_datasets(root, names=None, deliveries=None) -> dict:
    """``update_dataset`` for each catalog row (or the named ones); one failing dataset does not stop the rest."""
    out = {}
    for name in names if names is not None else [row.name for row in CATALOG]:
        try:
            out[name] = update_dataset(root, name, deliveries=deliveries)
        except Exception as e:
            log.warning("dataset %s update failed: %s", name, e)
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


# ── specs (exchangeInfo change log) ──────────────────────────────────

_FAR_FUTURE = pd.Timestamp("2100-01-01")   # live perpetuals carry deliveryDate 2100-12-25


def _float(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _epoch_seconds(ms) -> float:
    """Epoch milliseconds to epoch seconds (float); NaN when absent, zero or far-future."""
    value = _float(ms)
    if not value or math.isnan(value) or pd.Timestamp(int(value), unit="ms") >= _FAR_FUTURE:
        return float("nan")
    return value / 1000.0


def specs_from_exchange_info(info: dict, stamp) -> pd.DataFrame:
    """One row per USD-M contract: symbol, time (= ``stamp``, the response receipt, UTC), available_at,
    fields, extras."""
    stamp = pd.Timestamp(stamp)
    rows = []
    for entry in info.get("symbols", []):
        filters = {f.get("filterType"): f for f in entry.get("filters", [])}

        def num(kind, key):
            return _float(filters.get(kind, {}).get(key))

        rows.append({
            "symbol": str(entry["symbol"]).upper(),
            "tick_size": num("PRICE_FILTER", "tickSize"),
            "lot_step": num("LOT_SIZE", "stepSize"), "min_qty": num("LOT_SIZE", "minQty"),
            "max_qty": num("LOT_SIZE", "maxQty"),
            "market_lot_step": num("MARKET_LOT_SIZE", "stepSize"),
            "market_min_qty": num("MARKET_LOT_SIZE", "minQty"),
            "market_max_qty": num("MARKET_LOT_SIZE", "maxQty"),
            "min_notional": num("MIN_NOTIONAL", "notional"),
            "onboard_date": _epoch_seconds(entry.get("onboardDate")),
            "delivery_date": _epoch_seconds(entry.get("deliveryDate")),
            "contract_type": entry.get("contractType"), "status": entry.get("status"), "seed": 0,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out.insert(1, "time", stamp)
    out.insert(2, "available_at", stamp)
    return out


def _same_values(row: Dataset, a: pd.Series, b: pd.Series) -> bool:
    """Equal on every field and text column except ``seed``; two missing values are equal."""
    for col in [f for f, _ in row.fields] + [c for c in row.extra_columns if c != "seed"]:
        x, y = a.get(col), b.get(col)
        if not ((pd.isna(x) and pd.isna(y)) or x == y):
            return False
    return True


def _write_symbol_frames(root, row: Dataset, frames: dict, today: Optional[str]) -> int:
    """Merge each symbol's records and update its state (start, end, last_updated unless ``today`` is None);
    returns files written."""
    written, entries = 0, {}
    state = _read_state(root, row.name)
    for sym, frame in frames.items():
        wrote, merged = _merge(root, row, sym, _normalize(frame, row), None)
        written += int(wrote)
        if merged is not None and not merged.empty:
            entries[sym] = {**state.get(sym, {}), "start": str(merged["time"].min()),
                            "end": str(merged["time"].max())}
            if today is not None:
                entries[sym]["last_updated"] = today
    _write_state_entries(root, row.name, entries)
    return written


def _update_specs(root, row: Dataset) -> dict:
    """One fresh exchangeInfo request through the ban-aware path (never the 6 h cache); a ban or failure
    writes nothing. The snapshot is stamped when the response was received (UTC)."""
    try:
        info = _connector()._fetch_um_exchange_info(fresh=True)
    except Exception as e:
        log.warning("specs: exchangeInfo failed (%s); nothing written", e)
        return {"success": 0, "failed": 1, "written": 0, "error": f"{type(e).__name__}: {e}"}
    stamp = _now()   # response receipt
    snapshot = specs_from_exchange_info(info, stamp)
    today = str(stamp.date())
    source_dir = ParquetStore(root)._source_dir(CRYPTO_SOURCE)
    written = 0
    for rec in snapshot.to_dict("records"):
        sym = rec.pop("symbol")
        path = _path(root, row.name, sym)
        # Compare, merge and state update under the symbol's lock, so concurrent runs cannot both append
        # and an unchanged run cannot overwrite a newer entry.
        with _file_lock(source_dir, path):
            if path.exists():
                old = _normalize(pd.read_parquet(path), row)
                if not old.empty and _same_values(row, old.iloc[-1], pd.Series(rec)):
                    _touch_last_updated(root, row.name, sym, today)   # unchanged: only the check date moves
                    continue
            wrote, merged = _merge(root, row, sym, _normalize(pd.DataFrame([rec]), row), None)
            written += int(wrote)
            state = _read_state(root, row.name).get(sym) or {}
            _write_state_entry(root, row.name, sym, {**state, "start": str(merged["time"].min()),
                                                     "end": str(merged["time"].max()),
                                                     "last_updated": max(state.get("last_updated", ""), today)})
    log.info("specs: %d contracts, %d changed", len(snapshot), written)
    return {"success": len(snapshot), "failed": 0, "written": written, "time": str(stamp)}


def seed_specs(root, csv_path) -> dict:
    """Load the team specs CSV as one snapshot per symbol stamped at its ``Date`` (listing date), seed = 1.

    Binance publishes no specs history: before the first real snapshot, specs are the last known
    values assumed constant since listing."""
    row = get_row("specs")
    csv = pd.read_csv(Path(csv_path).expanduser())
    frames = {}
    for rec in csv.to_dict("records"):
        stamp = pd.Timestamp(rec["Date"])
        values = {field: _float(rec.get(raw)) if raw else float("nan") for field, raw in row.fields}
        frames[str(rec["Symbol"]).upper()] = pd.DataFrame([{
            "time": stamp, "available_at": stamp, **values, "contract_type": None, "status": None, "seed": 1}])
    written = _write_symbol_frames(root, row, frames, None)   # a seed is not a snapshot check
    return {"symbols": len(frames), "written": written}


def deliveries_from_specs(root, now=None) -> dict[str, pd.Timestamp]:
    """{symbol: delivery time (UTC, tz-naive)} for contracts whose latest snapshot has a real delivery
    date already past (as ``delisted_from_exchange_info``) and a status other than TRADING: the
    ``deliveries=`` the nightly job passes on."""
    row = get_row("specs")
    now = pd.Timestamp(now) if now is not None else _now()
    if now.tzinfo is not None:
        now = now.tz_convert("UTC").tz_localize(None)
    out = {}
    for sym in stored_symbols(root, row.name):
        last = _normalize(pd.read_parquet(_path(root, row.name, sym)), row).iloc[-1]
        status, delivery = last["status"], last["delivery_date"]
        if pd.notna(delivery) and isinstance(status, str) and status != "TRADING":
            ts = pd.Timestamp(round(float(delivery) * 1000), unit="ms")
            if ts <= now:
                out[sym] = ts
    return out


# ── market cap (seeded from a CSV, daily) ────────────────────

def _market_cap_frame(row: Dataset, days, caps) -> pd.DataFrame:
    time_end = pd.to_datetime(pd.Series(days)).dt.normalize() + pd.Timedelta(days=1)
    return pd.DataFrame({"time": time_end.to_numpy(),
                         "available_at": (time_end + pd.Timedelta(row.publish_delay)).to_numpy(),
                         "market_cap": pd.to_numeric(pd.Series(caps), errors="coerce").to_numpy()})


def seed_market_cap(root, csv_path) -> dict:
    """Load the team market-cap CSV (date, symbol, market_cap; keyed by Binance contract) into market_cap_1d.

    Only real observations are stored: non-finite or non-positive caps are dropped, a repeated
    (date, symbol) keeps its last row, and a value exactly equal to the same symbol's value on the
    previous day is a carried copy (the CSV fills weekly values forward) and is dropped. Reads carry the
    last real observation for up to ``max_age`` (8 days)."""
    row = get_row("market_cap_1d")
    csv = pd.read_csv(Path(csv_path).expanduser(), usecols=["date", "symbol", "market_cap"])
    csv["market_cap"] = pd.to_numeric(csv["market_cap"], errors="coerce")
    valid = csv["market_cap"].map(lambda v: math.isfinite(v) and v > 0)
    invalid = int((~valid).sum())
    csv = csv[valid].copy()
    csv["date"] = pd.to_datetime(csv["date"]).dt.normalize()
    csv["symbol"] = csv["symbol"].astype(str).str.upper()
    before = len(csv)
    csv = csv.drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
    duplicates = before - len(csv)
    by_symbol = csv.groupby("symbol")
    carried = ((by_symbol["date"].shift() == csv["date"] - pd.Timedelta(days=1))
               & (by_symbol["market_cap"].shift() == csv["market_cap"]))
    csv = csv[~carried]
    frames = {sym: _market_cap_frame(row, g["date"], g["market_cap"]) for sym, g in csv.groupby("symbol")}
    written = _write_symbol_frames(root, row, frames, str(datetime.now(timezone.utc).date()))
    return {"symbols": len(frames), "rows": len(csv), "written": written, "dropped_invalid": invalid,
            "dropped_duplicates": duplicates, "dropped_carried": int(carried.sum())}


# ── read ─────────────────────────────────────────────────────────────

def base_row(row: Dataset) -> Dataset:
    """The row whose files a row reads: itself, or the base of a view."""
    return get_row(row.view_of) if row.view_of else row


def stored_symbols(root, name: str) -> list[str]:
    folder = _folder(root, base_row(get_row(name)).name)
    files = exclude_sync_conflict_artifacts(folder.glob("*.parquet"), context=f"dataset {name}") \
        if folder.exists() else []
    return sorted(symbol_from_path(p) for p in files)


def _view_filter(row: Dataset, df: pd.DataFrame) -> pd.DataFrame:
    """A view keeps only whole-hour readings (time_end minute and second 0); other rows pass through."""
    if not row.view_of:
        return df
    return df[df["time"] == df["time"].dt.floor("h")].reset_index(drop=True)


def symbol_times(root, row: Dataset, symbol: str) -> pd.Series:
    """Stored time_end values of one symbol (through the view filter)."""
    times = pd.read_parquet(_path(root, base_row(row).name, symbol), columns=["time"])
    times["time"] = pd.to_datetime(times["time"])
    return _view_filter(row, times)["time"]


def _end_bound(end):
    """(bound, inclusive): a date-only end includes that whole UTC day."""
    if isinstance(end, date) and not isinstance(end, datetime):
        return pd.Timestamp(end) + pd.Timedelta(days=1), False
    if isinstance(end, str) and len(end.strip()) == 10:
        return pd.Timestamp(end) + pd.Timedelta(days=1), False
    ts = pd.Timestamp(end)
    return (ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts), True


def _add_derived(root, row: Dataset, out: pd.DataFrame) -> pd.DataFrame:
    """Read-time fields, in order. ``hour_end_join`` (dataset, field): that dataset's field at the record whose
    time_end equals this record's time_end floored to the hour; ``hour_start_join``: at the record starting there
    (time_end one hour later); NaN when absent. ``product`` (a, b): a * b."""
    for name, kind, args in row.derived:
        if kind in ("hour_end_join", "hour_start_join"):
            other, field = args
            key = out["time_end"].dt.floor("h") + pd.Timedelta(hours=1 if kind == "hour_start_join" else 0)
            values = pd.Series(float("nan"), index=out.index)
            if not out.empty:
                src = get_dataset(root, other, symbols=sorted(out["symbol"].unique()),
                                  start=key.min(), end=key.max(), fields=[field])
                src = src.set_index(["symbol", "time_end"])[field]
                values = pd.Series(src.reindex(pd.MultiIndex.from_arrays([out["symbol"], key])).to_numpy(),
                                   index=out.index, dtype="float64")
            out[name] = values
        elif kind == "product":
            out[name] = out[args[0]] * out[args[1]]
        else:
            raise ValueError(f"Unknown derived kind {kind!r} on dataset {row.name}")
    return out


def get_dataset(root, name: str, symbols=None, start=None, end=None, fields=None) -> pd.DataFrame:
    """Long frame: time_end, available_at, symbol, fields (UTC tz-naive), sorted by symbol and time_end.
    Derived fields (``row.derived``) are computed at read time; a view reads its base row's files."""
    row = get_row(name)
    base = base_row(row)
    stored = _columns(base)[2:]
    derived = [d[0] for d in row.derived]
    allowed = stored + derived
    cols = list(fields) if fields is not None else stored
    unknown = [c for c in cols if c not in allowed]
    if unknown:
        raise ValueError(f"Unknown field(s) {unknown} for dataset {name}; fields: {allowed}")
    read_cols = stored if any(c in derived for c in cols) else cols
    syms = normalize_symbols(symbols) if symbols is not None else stored_symbols(root, name)
    lo = pd.Timestamp(start) if start is not None else None
    if lo is not None and lo.tzinfo is not None:
        lo = lo.tz_convert("UTC").tz_localize(None)
    hi, hi_inclusive = _end_bound(end) if end is not None else (None, True)
    parts = []
    for sym in syms:
        path = _path(root, base.name, sym)
        if not path.exists():
            continue
        df = _view_filter(row, _normalize(pd.read_parquet(path), base))
        if lo is not None:
            df = df[df["time"] >= lo]
        if hi is not None:
            df = df[df["time"] <= hi] if hi_inclusive else df[df["time"] < hi]
        df = df[["time", "available_at", *read_cols]].rename(columns={"time": "time_end"})
        df.insert(2, "symbol", sym)
        parts.append(df)
    out_cols = ["time_end", "available_at", "symbol", *cols]
    if not parts:
        return pd.DataFrame(columns=out_cols)
    out = pd.concat(parts, ignore_index=True)
    if any(c in derived for c in cols):
        out = _add_derived(root, row, out)
    return out[out_cols]


def coverage(root, name: str, symbols=None) -> dict:
    """{symbol: (start, end, missing_days)} from the stored state: the first and last stored time_end
    (UTC tz-naive) and the days of ``missing_chunks`` (fetched and failed or absent) that lie inside start..end. For Binance Vision rows, whose records come every day (hourly bars, 5-minute metrics, funding
    settlements at most 24 hours apart), a day inside start..end without any stored record is missing too: a
    monthly file can lack days, and a backfill can leave a hole. A reader may treat a day inside start..end and
    not missing as complete; for an event dataset that means no event on it is a real zero. A view reports its
    base row's state."""
    row = get_row(name)
    state = _read_state(root, base_row(row).name)
    wanted = set(normalize_symbols(symbols)) if symbols is not None else None
    out = {}
    for sym, entry in state.items():
        if (wanted is not None and sym not in wanted) or not entry.get("start") or not entry.get("end"):
            continue
        start, end = pd.Timestamp(entry["start"]), pd.Timestamp(entry["end"])
        days = {d for label in entry.get("missing_chunks", []) for d in _label_days(label)}
        if row.source == "binance_vision" and _path(root, base_row(row).name, sym).exists():
            stored = set(_record_day(row, symbol_times(root, row, sym)).dt.date)
            if stored:
                days |= set(_days(min(stored), max(stored))) - stored
        # A chunk outside start..end (absent days of a listing month before the first record) is not a hole: a
        # reader already treats any time outside start..end as not covered.
        first, last = _record_day(row, start).date(), _record_day(row, end).date()
        out[sym] = (start, end, sorted(d for d in days if first <= d <= last))
    return out


def datasets(root) -> list[dict]:
    """Each catalog row as a dict (views and sources included) plus its stored coverage: symbols, first,
    last, missing_chunks. A view reports its base row's state."""
    out = []
    for row in CATALOG:
        state = _read_state(root, base_row(row).name)
        starts = [e["start"] for e in state.values() if e.get("start")]
        ends = [e["end"] for e in state.values() if e.get("end")]
        out.append({
            **asdict(row),
            "symbols": len(stored_symbols(root, row.name)),
            "first": min(starts, key=pd.Timestamp) if starts else None,
            "last": max(ends, key=pd.Timestamp) if ends else None,
            "missing_chunks": sum(len(e.get("missing_chunks", [])) for e in state.values()),
        })
    return out


def freshness_target(row: Dataset, today: Optional[date] = None) -> date:
    """The newest record day a current dataset has: yesterday, or the end of the last complete month;
    for ``today`` (the specs change log) the day of the last snapshot check."""
    today = today or datetime.now(timezone.utc).date()
    if row.freshness == "today":
        return today
    if row.freshness == "end_of_last_month":
        return today.replace(day=1) - timedelta(days=1)
    return today - timedelta(days=1)
