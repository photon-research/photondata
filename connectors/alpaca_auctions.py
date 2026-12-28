"""Alpaca auction helpers used only by the opt-in daily auction path.

Module scope and invariants
---------------------------
- This module is intentionally isolated from the default FlexData read/download/update path.
  Import it only when the auction feature is explicitly enabled.
- Auction cache lives outside the normal bars tree at `<root>/alpaca/auctions/...` and uses
  its own `auction_state.json`. Generic timeframe/state discovery must not see it.
- Auction requests always use Alpaca SIP, even if normal Alpaca bars/snapshots are being read
  with another feed. Mixed-feed validation should therefore be treated as best-effort.
- Joins are augmentation only: auction data can enrich existing daily bar rows but must never
  create standalone rows on its own.
- The state's `complete_from`..`complete_through` is one stretch without holes; every other day is still owed, whatever
  rows the parquet holds. An entry without `complete_from` (written before 2026-12-24) is asked again once.
- `complete_through` is conservative. Rows beyond that date may exist in parquet as provisional
  partial rows and should remain eligible for refetch on the next sync.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd
import requests

from photondata.storage import _file_lock, atomic_replace
from photondata.sessions import ET
from photondata.utils import log, normalize_symbols, sanitize_symbol

PARQUET_COMPRESSION = "zstd"
AUCTION_SOURCE = "alpaca"
DEFAULT_AUCTION_LIMIT = 10_000
DEFAULT_CLOSE_GRACE_MINUTES = 15

OPEN_AUCTION_COLUMNS = [
    "open_auction",
    "open_auction_volume",
    "open_auction_ts",
    "open_auction_exchange",
    "open_auction_condition",
    "open_auction_flags",
    "open_auction_candidate_count",
]
OPEN_CONDITION_PRIORITY = {"Q": 0, "O": 1}

CLOSE_AUCTION_COLUMNS = [
    "close_auction",
    "close_auction_volume",
    "close_auction_ts",
    "close_auction_exchange",
    "close_auction_condition",
    "close_auction_flags",
    "close_auction_candidate_count",
]
CLOSE_CONDITION_PRIORITY = {"M": 0, "6": 1}

AUCTION_CORE_COLUMNS = [
    "time",
    "symbol",
    "open_auction",
    "close_auction",
    "open_auction_volume",
    "close_auction_volume",
]

AUCTION_STORAGE_COLUMNS = [
    "time",
    "symbol",
    *OPEN_AUCTION_COLUMNS,
    *CLOSE_AUCTION_COLUMNS,
]

SUPPORTED_CONDITIONS = set(OPEN_CONDITION_PRIORITY) | set(CLOSE_CONDITION_PRIORITY) | {"5"}

ALPACA_EXCHANGE_FALLBACK = {
    "NYSE": "N",
    "NASDAQ": "Q",
    "AMEX": "A",
    "ARCA": "P",
    "BATS": "Z",
}


def _root_path(root_or_store) -> Path:
    if isinstance(root_or_store, (str, Path)):
        return Path(root_or_store)
    return Path(root_or_store.root)


def _auction_root(root_or_store, source: str = AUCTION_SOURCE) -> Path:
    return _root_path(root_or_store) / source / "auctions"


def _auction_raw_dir(root_or_store, source: str = AUCTION_SOURCE) -> Path:
    return _auction_root(root_or_store, source) / "raw"


def _auction_symbol_path(root_or_store, symbol: str, source: str = AUCTION_SOURCE) -> Path:
    return _auction_raw_dir(root_or_store, source) / f"{sanitize_symbol(symbol)}.parquet"


def _auction_state_path(root_or_store, source: str = AUCTION_SOURCE) -> Path:
    return _root_path(root_or_store) / source / "auction_state.json"


def read_auction_state(root_or_store, source: str = AUCTION_SOURCE) -> dict:
    path = _auction_state_path(root_or_store, source)
    if not path.exists():
        return {}
    try:
        with open(path) as handle:
            return json.load(handle) or {}
    except Exception as exc:  # pragma: no cover - defensive logging path
        log.warning("auction_state.json read failed for %s (%s); returning empty state", source, exc)
        return {}


def write_auction_state(root_or_store, state: dict, source: str = AUCTION_SOURCE) -> None:
    path = _auction_state_path(root_or_store, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_replace(path) as tmp_path:
        with open(tmp_path, "w") as handle:
            json.dump(state, handle, indent=2, default=str)


def apply_auction_state_updates(root_or_store, updates: dict | Iterable[tuple[str, Any]], source: str = AUCTION_SOURCE,
                                *, complete_from: Optional[dict] = None) -> dict:
    if isinstance(updates, dict):
        items = list(updates.items())
    else:
        items = list(updates)
    path = _auction_state_path(root_or_store, source)
    with _file_lock(_root_path(root_or_store) / source, path):
        state = read_auction_state(root_or_store, source)
        if not items:
            return state
        last_updated = str(pd.Timestamp.now("UTC").date())
        for symbol, complete_through in items:
            symbol = str(symbol).upper()
            entry = dict(state.get(symbol) or {})
            entry["last_updated"] = last_updated
            if complete_through is not None:
                entry["complete_through"] = str(pd.Timestamp(complete_through).normalize().date())
                if complete_from:
                    entry["complete_from"] = str(pd.Timestamp(complete_from[symbol]).date())
            elif "complete_through" not in entry:
                entry["complete_through"] = None
            state[symbol] = entry
        write_auction_state(root_or_store, state, source)
        return state


def _prepare_auction_write(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    prepared = df.copy()
    if prepared.empty:
        return prepared
    prepared.columns = [str(column).lower() for column in prepared.columns]
    if "time" not in prepared.columns:
        if isinstance(prepared.index, pd.DatetimeIndex):
            prepared = prepared.reset_index().rename(columns={prepared.index.name or "index": "time"})
        else:
            raise ValueError("auction cache rows require a time column or DatetimeIndex")
    prepared["time"] = pd.to_datetime(prepared["time"]).dt.normalize()
    prepared["symbol"] = str(symbol).upper()
    prepared = prepared.sort_values("time").drop_duplicates(subset=["time"], keep="last")
    return prepared.reset_index(drop=True)


def write_auction_symbol(root_or_store, symbol: str, df: pd.DataFrame, source: str = AUCTION_SOURCE) -> None:
    if df.empty:
        return
    prepared = _prepare_auction_write(df, symbol)
    path = _auction_symbol_path(root_or_store, symbol, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_replace(path) as tmp_path:
        prepared.to_parquet(tmp_path, compression=PARQUET_COMPRESSION, index=False)


def upsert_auction_symbol(root_or_store, symbol: str, df_new: pd.DataFrame, source: str = AUCTION_SOURCE) -> None:
    path = _auction_symbol_path(root_or_store, symbol, source)
    prepared_new = _prepare_auction_write(df_new, symbol)
    if prepared_new.empty:
        return
    with _file_lock(_root_path(root_or_store) / source, path):
        if path.exists():
            df_old = pd.read_parquet(path)
            combined = pd.concat([df_old, prepared_new], ignore_index=True)
            combined["time"] = pd.to_datetime(combined["time"]).dt.normalize()
            combined = combined.sort_values("time").drop_duplicates(subset=["time"], keep="last")
        else:
            combined = prepared_new
        write_auction_symbol(root_or_store, symbol, combined, source)


def get_auction_symbol_time_bounds(root_or_store, symbol: str, source: str = AUCTION_SOURCE) -> tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    path = _auction_symbol_path(root_or_store, symbol, source)
    if not path.exists():
        return None, None
    try:
        df = pd.read_parquet(path, columns=["time"])
    except Exception:
        return None, None
    if df.empty:
        return None, None
    time_values = pd.to_datetime(df["time"])
    return time_values.min(), time_values.max()


def read_auction_symbol(
    root_or_store,
    symbol: str,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    columns: Optional[list[str]] = None,
    source: str = AUCTION_SOURCE,
) -> pd.DataFrame:
    path = _auction_symbol_path(root_or_store, symbol, source)
    if not path.exists():
        return pd.DataFrame()
    read_columns = None
    if columns:
        read_columns = sorted({"time", "symbol"}.union(columns))
    df = pd.read_parquet(path, columns=read_columns)
    if df.empty:
        return pd.DataFrame()
    df["time"] = pd.to_datetime(df["time"]).dt.normalize()
    if start is not None:
        df = df[df["time"] >= pd.Timestamp(start).normalize()]
    if end is not None:
        df = df[df["time"] <= pd.Timestamp(end).normalize()]
    if df.empty:
        return pd.DataFrame()
    return df.drop(columns=["symbol"], errors="ignore").set_index("time").sort_index()


def read_auction_symbols(
    root_or_store,
    symbols: list[str],
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    columns: Optional[list[str]] = None,
    source: str = AUCTION_SOURCE,
    max_workers: int = 8,
) -> pd.DataFrame:
    normalized_symbols = normalize_symbols(symbols)
    if not normalized_symbols:
        return pd.DataFrame()

    def _read_one(symbol: str) -> Optional[pd.DataFrame]:
        path = _auction_symbol_path(root_or_store, symbol, source)
        if not path.exists():
            return None
        read_columns = None
        if columns:
            read_columns = sorted({"time", "symbol"}.union(columns))
        df = pd.read_parquet(path, columns=read_columns)
        if df.empty:
            return None
        df["time"] = pd.to_datetime(df["time"]).dt.normalize()
        if start is not None:
            df = df[df["time"] >= pd.Timestamp(start).normalize()]
        if end is not None:
            df = df[df["time"] <= pd.Timestamp(end).normalize()]
        return df if not df.empty else None

    worker_count = min(max_workers, len(normalized_symbols))
    if worker_count <= 1:
        frames = [_read_one(symbol) for symbol in normalized_symbols]
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            frames = list(executor.map(_read_one, normalized_symbols))
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return combined.set_index(["time", "symbol"]).sort_index()


def map_asset_exchange_to_sip(exchange_value) -> Optional[str]:
    if exchange_value is None:
        return None
    if isinstance(exchange_value, dict):
        exchange_value = exchange_value.get("value") or exchange_value.get("exchange") or exchange_value.get("code")
    exchange_text = str(exchange_value).strip().upper()
    if not exchange_text:
        return None
    if len(exchange_text) == 1:
        return exchange_text
    return ALPACA_EXCHANGE_FALLBACK.get(exchange_text)


def resolve_listing_exchange_map(connector, symbols: list[str]) -> dict[str, Optional[str]]:
    normalized_symbols = normalize_symbols(symbols)
    listing_map: dict[str, Optional[str]] = {symbol: None for symbol in normalized_symbols}
    try:
        assets = connector.list_symbols(market="stocks", type="CS")
        if isinstance(assets, list):
            by_symbol = {
                str(asset.get("ticker") or "").upper(): asset
                for asset in assets
                if isinstance(asset, dict) and asset.get("ticker")
            }
            for symbol in normalized_symbols:
                if symbol in by_symbol:
                    listing_map[symbol] = map_asset_exchange_to_sip(by_symbol[symbol].get("exchange"))
    except Exception as exc:  # pragma: no cover - best-effort path
        log.warning("Auction listing exchange lookup failed for %d symbols: %s", len(normalized_symbols), exc)

    trading_client = None
    if any(value is None for value in listing_map.values()) and hasattr(connector, "_get_trading_client"):
        try:
            trading_client = connector._get_trading_client()
        except Exception:
            trading_client = None

    if trading_client is not None:
        for symbol, exchange_code in list(listing_map.items()):
            if exchange_code is not None:
                continue
            try:
                asset = trading_client.get_asset(symbol)
            except Exception:
                continue
            exchange_value = getattr(getattr(asset, "exchange", None), "value", None) or getattr(asset, "exchange", None)
            listing_map[symbol] = map_asset_exchange_to_sip(exchange_value)
    return listing_map


def _alpaca_headers(connector) -> dict[str, str]:
    api_key = getattr(connector, "api_key", None)
    secret_key = getattr(connector, "_secret_key", None)
    if not api_key or not secret_key:
        raise ValueError("Alpaca auction requests require API key and secret key")
    return {
        "APCA-API-KEY-ID": str(api_key),
        "APCA-API-SECRET-KEY": str(secret_key),
    }


def _request_json(
    session: requests.Session,
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, Any],
    retries: int,
    backoff_max_seconds: float,
) -> dict:
    last_error: Optional[Exception] = None
    for attempt in range(retries + 1):
        response = None
        try:
            response = session.get(url, headers=headers, params=params, timeout=30)
            if response.status_code in {429, 500, 502, 503, 504}:
                retry_after = response.headers.get("Retry-After")
                if attempt >= retries:
                    response.raise_for_status()
                delay = min(float(retry_after or 2 ** attempt), backoff_max_seconds)
                time.sleep(delay)
                continue
            response.raise_for_status()
            payload = response.json()
            return payload if isinstance(payload, dict) else {"auctions": payload}
        except Exception as exc:  # pragma: no cover - retried network path
            if response is not None and 400 <= response.status_code < 500:
                raise   # a refusal (bad key, plan, request): retrying cannot help
            last_error = exc
            if attempt >= retries:
                raise
            delay = min(float(2 ** attempt), backoff_max_seconds)
            time.sleep(delay)
    raise RuntimeError(f"Auction request failed unexpectedly: {last_error}")


def _chunk_date_ranges(start, end, chunk_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if end_ts < start_ts:
        return []
    ranges = []
    chunk = max(int(chunk_days), 1)
    cur_start = start_ts
    while cur_start <= end_ts:
        cur_end = min(cur_start + pd.Timedelta(days=chunk - 1), end_ts)
        ranges.append((cur_start, cur_end))
        cur_start = cur_end + pd.Timedelta(days=1)
    return ranges


def _normalize_condition_code(condition_value) -> Optional[str]:
    if condition_value is None:
        return None
    if isinstance(condition_value, dict):
        for key in ("code", "value", "condition"):
            if key in condition_value:
                return _normalize_condition_code(condition_value[key])
        return None
    if isinstance(condition_value, (list, tuple, set)):
        for item in condition_value:
            normalized = _normalize_condition_code(item)
            if normalized is not None:
                return normalized
        return None
    text = str(condition_value).strip().upper()
    if not text:
        return None
    if text in SUPPORTED_CONDITIONS:
        return text
    if text in {"OFFICIAL_OPEN", "MARKET_CENTER_OFFICIAL_OPEN", "OPENING_TRADE", "OPENING"}:
        return "Q" if "OFFICIAL" in text else "O"
    if text in {"OFFICIAL_CLOSE", "MARKET_CENTER_OFFICIAL_CLOSE", "CLOSING_TRADE", "CLOSING"}:
        return "M" if "OFFICIAL" in text else "6"
    if text == "REOPENING":
        return "5"
    for delimiter in (",", ";", " ", "|"):
        if delimiter in text:
            for part in text.split(delimiter):
                normalized = _normalize_condition_code(part)
                if normalized is not None:
                    return normalized
    return None


def _normalize_explicit_side(side_value) -> Optional[str]:
    if side_value is None:
        return None
    if isinstance(side_value, dict):
        for key in ("type", "event_type", "side", "value"):
            if key in side_value:
                return _normalize_explicit_side(side_value[key])
        return None
    text = str(side_value).strip().lower()
    if not text:
        return None
    if "open" in text:
        return "open"
    if "close" in text:
        return "close"
    return None


def _side_from_event(condition_code: Optional[str], explicit_side: Optional[str]) -> Optional[str]:
    if explicit_side in {"open", "close"}:
        return explicit_side
    if condition_code in OPEN_CONDITION_PRIORITY:
        return "open"
    if condition_code in CLOSE_CONDITION_PRIORITY:
        return "close"
    return None


def _first_present(raw_event: dict, *keys: str):
    for key in keys:
        if key in raw_event and raw_event[key] is not None:
            return raw_event[key]
    return None


def _parse_event_dict(raw_event: dict, symbol_hint: Optional[str] = None) -> Optional[dict[str, Any]]:
    if not isinstance(raw_event, dict):
        return None
    symbol = _first_present(raw_event, "symbol", "S") or symbol_hint
    if not symbol:
        return None
    timestamp_value = _first_present(raw_event, "t", "timestamp", "time", "event_ts", "event_time")
    if timestamp_value is None:
        return None
    try:
        event_ts = pd.Timestamp(timestamp_value)
    except Exception:
        return None
    if event_ts.tzinfo is None:
        event_ts = event_ts.tz_localize("UTC")
    else:
        event_ts = event_ts.tz_convert("UTC")
    price = pd.to_numeric(_first_present(raw_event, "price", "p"), errors="coerce")
    size = pd.to_numeric(_first_present(raw_event, "size", "s", "volume", "v"), errors="coerce")
    exchange_value = _first_present(raw_event, "exchange", "x", "exchange_code")
    condition_code = _normalize_condition_code(_first_present(raw_event, "condition", "conditions", "c"))
    explicit_side = _normalize_explicit_side(_first_present(raw_event, "type", "event_type", "auction_type", "side"))
    side = _side_from_event(condition_code, explicit_side)
    return {
        "symbol": str(symbol).upper(),
        "event_ts": event_ts,
        "price": price,
        "size": size,
        "exchange": map_asset_exchange_to_sip(exchange_value) or (str(exchange_value).strip().upper() if exchange_value is not None else None),
        "condition": condition_code,
        "explicit_side": explicit_side,
        "side": side,
    }


def _extract_events_from_payload(payload: dict | list, *, symbol_hint: Optional[str] = None) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        records: list[dict[str, Any]] = []
        for item in payload:
            records.extend(_extract_events_from_payload(item, symbol_hint=symbol_hint))
        return records
    if not isinstance(payload, dict):
        return []
    auctions = payload.get("auctions") or payload.get("auction") or payload.get("results")
    if isinstance(auctions, dict):
        records = []
        for nested_symbol, nested_payload in auctions.items():
            records.extend(_extract_events_from_payload(nested_payload, symbol_hint=str(nested_symbol).upper()))
        return records
    if isinstance(auctions, list):
        return _extract_events_from_payload(auctions, symbol_hint=symbol_hint)
    grouped_records: list[dict[str, Any]] = []
    for field_name, explicit_side in (("o", "open"), ("open", "open"), ("c", "close"), ("close", "close")):
        grouped_side = payload.get(field_name)
        if grouped_side is None:
            continue
        grouped_items = grouped_side if isinstance(grouped_side, list) else [grouped_side]
        for item in grouped_items:
            if not isinstance(item, dict):
                continue
            item_payload = dict(item)
            item_payload.setdefault("side", explicit_side)
            parsed = _parse_event_dict(item_payload, symbol_hint)
            if parsed is not None:
                grouped_records.append(parsed)
    if grouped_records:
        return grouped_records
    direct = _parse_event_dict(payload, symbol_hint)
    return [direct] if direct is not None else []


def _paginate_auction_endpoint(
    session: requests.Session,
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, Any],
    retries: int,
    backoff_max_seconds: float,
    symbol_hint: Optional[str] = None,
) -> list[dict[str, Any]]:
    next_page_token = None
    event_rows: list[dict[str, Any]] = []
    while True:
        page_params = dict(params)
        if next_page_token:
            page_params["page_token"] = next_page_token
        payload = _request_json(
            session,
            url,
            headers=headers,
            params=page_params,
            retries=retries,
            backoff_max_seconds=backoff_max_seconds,
        )
        event_rows.extend(_extract_events_from_payload(payload, symbol_hint=symbol_hint))
        next_page_token = payload.get("next_page_token")
        if not next_page_token:
            break
    return event_rows


def download_auction_events_multi(
    connector,
    symbols: list[str],
    start,
    end,
    *,
    asof=None,
    currency: Optional[str] = None,
    batch_size: int = 200,
    chunk_days: int = 90,
    limit: int = DEFAULT_AUCTION_LIMIT,
    retries: int = 5,
    backoff_max_seconds: float = 30.0,
) -> tuple[pd.DataFrame, set[str]]:
    normalized_symbols = normalize_symbols(symbols)
    if not normalized_symbols:
        return pd.DataFrame(), set()
    base_url = "https://data.alpaca.markets/v2/stocks"
    headers = _alpaca_headers(connector)
    processed_symbols: set[str] = set()
    coverage_updates = {}
    failed_symbols = set()
    all_events: list[dict[str, Any]] = []
    with requests.Session() as session:
        for chunk_start, chunk_end in _chunk_date_ranges(start, end, chunk_days):
            chunk_processed = set()
            for index in range(0, len(normalized_symbols), max(int(batch_size), 1)):
                batch = normalized_symbols[index:index + max(int(batch_size), 1)]
                batch_params = {
                    "start": str(chunk_start.date()),
                    "end": str(chunk_end.date()),
                    "feed": "sip",
                    "limit": int(limit),
                    "sort": "asc",
                }
                if asof is not None:
                    batch_params["asof"] = str(pd.Timestamp(asof).date())
                if currency is not None:
                    batch_params["currency"] = str(currency)
                try:
                    batch_params["symbols"] = ",".join(batch)
                    batch_events = _paginate_auction_endpoint(
                        session,
                        f"{base_url}/auctions",
                        headers=headers,
                        params=batch_params,
                        retries=retries,
                        backoff_max_seconds=backoff_max_seconds,
                    )
                    all_events.extend(batch_events)
                    chunk_processed.update(batch)
                    continue
                except Exception as exc:
                    if getattr(getattr(exc, "response", None), "status_code", None) in (401, 403):
                        raise   # the key or the plan is refused: per-symbol requests would all fail too
                    log.warning(
                        "Auction multi-symbol request failed for %d symbols (%s..%s): %s. Falling back to single-symbol requests.",
                        len(batch),
                        batch[0],
                        batch[-1],
                        exc,
                    )
                for symbol in batch:
                    single_params = dict(batch_params)
                    single_params.pop("symbols", None)
                    try:
                        single_events = _paginate_auction_endpoint(
                            session,
                            f"{base_url}/{symbol}/auctions",
                            headers=headers,
                            params=single_params,
                            retries=retries,
                            backoff_max_seconds=backoff_max_seconds,
                            symbol_hint=symbol,
                        )
                        all_events.extend(single_events)
                        chunk_processed.add(symbol)
                    except Exception as exc:
                        log.warning("Auction single-symbol request failed for %s: %s", symbol, exc)
            failed_symbols.update(set(normalized_symbols) - chunk_processed)
            for symbol in chunk_processed - failed_symbols:
                processed_symbols.add(symbol)
                coverage_updates[symbol] = chunk_end
    events = (pd.DataFrame(all_events) if all_events else pd.DataFrame(columns=[
        "symbol", "event_ts", "price", "size", "exchange", "condition", "explicit_side", "side"]))
    events.attrs["coverage_updates"] = coverage_updates
    return events, processed_symbols


def _coerce_boundary_timestamp(date_value: pd.Timestamp, time_value: str) -> pd.Timestamp:
    return pd.Timestamp(f"{date_value.date()} {time_value}", tz=ET)


def resolve_session_boundaries(connector, start, end) -> dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]]:
    boundaries: dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]] = {}
    try:
        trading_client = connector._get_trading_client()
    except Exception:
        return boundaries
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    try:
        calendar = None
        try:
            from alpaca.trading.requests import GetCalendarRequest
            calendar = trading_client.get_calendar(GetCalendarRequest(start=str(start_ts.date()), end=str(end_ts.date())))
        except Exception:
            calendar = trading_client.get_calendar(start=str(start_ts.date()), end=str(end_ts.date()))
        for row in calendar or []:
            date_value = getattr(row, "date", None) or getattr(row, "session_date", None)
            open_value = getattr(row, "open", None) or getattr(row, "session_open", None)
            close_value = getattr(row, "close", None) or getattr(row, "session_close", None)
            if date_value is None:
                continue
            boundary_date = pd.Timestamp(date_value).normalize()
            open_ts = pd.Timestamp(open_value)
            close_ts = pd.Timestamp(close_value)
            if open_ts.tzinfo is None:
                open_ts = open_ts.tz_localize(ET)
            else:
                open_ts = open_ts.tz_convert(ET)
            if close_ts.tzinfo is None:
                close_ts = close_ts.tz_localize(ET)
            else:
                close_ts = close_ts.tz_convert(ET)
            boundaries[boundary_date] = (open_ts, close_ts)
    except Exception:
        return {}
    return boundaries


def _boundary_for_side(
    trade_date: pd.Timestamp,
    side: str,
    session_boundaries: Optional[dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]]],
) -> tuple[pd.Timestamp, bool]:
    if session_boundaries and trade_date in session_boundaries:
        session_open, session_close = session_boundaries[trade_date]
        return (session_open if side == "open" else session_close), False
    if side == "open":
        return _coerce_boundary_timestamp(trade_date, "09:30:00"), True
    return _coerce_boundary_timestamp(trade_date, "16:00:00"), True


def _selected_flags_to_string(flags: set[str]) -> Optional[str]:
    return ";".join(sorted(flag for flag in flags if flag)) or None


def _select_side_candidate(
    side_frame: pd.DataFrame,
    *,
    trade_date: pd.Timestamp,
    side: str,
    primary_exchange_code: Optional[str],
    allow_unmapped_primary: bool,
    session_boundaries: Optional[dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]]],
) -> dict[str, Any]:
    flags: set[str] = set()
    candidate_count = 0
    if side_frame.empty:
        return {
            "selected": None,
            "flags": flags,
            "candidate_count": candidate_count,
        }

    filtered = side_frame.copy()
    invalid_mask = (filtered["price"] <= 0) | (filtered["size"] < 0)
    if invalid_mask.any():
        flags.add("invalid_event_values")
        filtered = filtered[~invalid_mask].copy()
    if filtered.empty:
        return {
            "selected": None,
            "flags": flags,
            "candidate_count": candidate_count,
        }

    filtered["exchange"] = filtered["exchange"].map(map_asset_exchange_to_sip).fillna(filtered["exchange"])
    if primary_exchange_code:
        primary_candidates = filtered[filtered["exchange"] == primary_exchange_code].copy()
        if primary_candidates.empty:
            if allow_unmapped_primary:
                flags.add("primary_exchange_inferred")
                filtered = filtered.copy()
            else:
                return {
                    "selected": None,
                    "flags": flags,
                    "candidate_count": candidate_count,
                }
        else:
            filtered = primary_candidates
    else:
        flags.add("missing_primary_exchange")
        if allow_unmapped_primary:
            flags.add("primary_exchange_inferred")
        else:
            return {
                "selected": None,
                "flags": flags,
                "candidate_count": candidate_count,
            }

    boundary_ts, used_fallback = _boundary_for_side(trade_date, side, session_boundaries)
    if used_fallback:
        flags.add("calendar_fallback")
    filtered = filtered.copy()
    filtered["candidate_count"] = len(filtered)
    filtered["condition_rank"] = filtered["condition"].map(OPEN_CONDITION_PRIORITY if side == "open" else CLOSE_CONDITION_PRIORITY).fillna(999)
    filtered["boundary_distance"] = (filtered["event_ts_et"] - boundary_ts).abs().dt.total_seconds()
    filtered["size_rank"] = pd.to_numeric(filtered["size"], errors="coerce").fillna(0)
    filtered["event_ts_order"] = filtered["event_ts"].astype("int64")
    ascending = [True, True, False, side == "open"]
    filtered = filtered.sort_values(
        ["condition_rank", "boundary_distance", "size_rank", "event_ts_order"],
        ascending=ascending,
    )
    selected = filtered.iloc[0].copy()
    candidate_count = int(selected["candidate_count"])
    return {
        "selected": selected,
        "flags": flags,
        "candidate_count": candidate_count,
    }


def normalize_primary_auction_daily(
    events: pd.DataFrame | list[dict] | dict,
    listing_exchange_map: dict[str, Optional[str]],
    *,
    allow_unmapped_primary: bool = False,
    session_boundaries: Optional[dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]]] = None,
) -> pd.DataFrame:
    if isinstance(events, pd.DataFrame):
        event_frame = events.copy()
    else:
        event_frame = pd.DataFrame(_extract_events_from_payload(events))
    if event_frame.empty:
        return pd.DataFrame(columns=AUCTION_STORAGE_COLUMNS)

    event_frame["symbol"] = event_frame["symbol"].astype(str).str.upper()
    event_frame["event_ts"] = pd.to_datetime(event_frame["event_ts"], utc=True, errors="coerce")
    event_frame = event_frame[event_frame["event_ts"].notna()].copy()
    if event_frame.empty:
        return pd.DataFrame(columns=AUCTION_STORAGE_COLUMNS)
    event_frame["event_ts_et"] = event_frame["event_ts"].dt.tz_convert(ET)
    event_frame["time"] = event_frame["event_ts_et"].dt.tz_localize(None).dt.normalize()
    event_frame["condition"] = event_frame["condition"].map(_normalize_condition_code)
    event_frame["explicit_side"] = event_frame["explicit_side"].map(_normalize_explicit_side)
    event_frame["side"] = [
        _side_from_event(condition_code, explicit_side)
        for condition_code, explicit_side in zip(event_frame["condition"], event_frame["explicit_side"])
    ]
    event_frame["exchange"] = event_frame["exchange"].map(map_asset_exchange_to_sip).fillna(event_frame["exchange"])

    rows: list[dict[str, Any]] = []
    for (symbol, trade_date), group in event_frame.groupby(["symbol", "time"], sort=True):
        primary_exchange_code = listing_exchange_map.get(symbol)
        group_flags: set[str] = set()
        row: dict[str, Any] = {
            "time": pd.Timestamp(trade_date).normalize(),
            "symbol": symbol,
        }
        for column in OPEN_AUCTION_COLUMNS + CLOSE_AUCTION_COLUMNS:
            row[column] = pd.NA

        for side_name in ("open", "close"):
            side_frame = group[group["side"] == side_name].copy()
            selection = _select_side_candidate(
                side_frame,
                trade_date=pd.Timestamp(trade_date).normalize(),
                side=side_name,
                primary_exchange_code=primary_exchange_code,
                allow_unmapped_primary=allow_unmapped_primary,
                session_boundaries=session_boundaries,
            )
            selected = selection["selected"]
            group_flags.update(selection["flags"])
            row[f"{side_name}_auction_candidate_count"] = selection["candidate_count"] or pd.NA
            if selected is None:
                row[f"{side_name}_auction_flags"] = _selected_flags_to_string(selection["flags"])
                continue
            row[f"{side_name}_auction"] = selected["price"]
            row[f"{side_name}_auction_volume"] = selected["size"]
            row[f"{side_name}_auction_ts"] = pd.Timestamp(selected["event_ts"]).tz_convert("UTC").tz_localize(None)
            row[f"{side_name}_auction_exchange"] = selected["exchange"]
            row[f"{side_name}_auction_condition"] = selected["condition"] or selected["explicit_side"]
            side_flags = set(selection["flags"])
            if primary_exchange_code is None and selected["exchange"] is not None:
                side_flags.add("missing_primary_exchange")
            row[f"{side_name}_auction_flags"] = _selected_flags_to_string(side_flags)

        if pd.notna(row["open_auction_ts"]) and pd.notna(row["close_auction_ts"]):
            if pd.Timestamp(row["close_auction_ts"]) < pd.Timestamp(row["open_auction_ts"]):
                for side_name in ("open", "close"):
                    side_flags = set((str(row[f"{side_name}_auction_flags"] or "")).split(";")) - {""}
                    side_flags.add("auction_time_order_anomaly")
                    row[f"{side_name}_auction_flags"] = _selected_flags_to_string(side_flags)
        rows.append(row)

    normalized = pd.DataFrame(rows)
    if normalized.empty:
        return pd.DataFrame(columns=AUCTION_STORAGE_COLUMNS)
    normalized["time"] = pd.to_datetime(normalized["time"]).dt.normalize()
    return normalized.sort_values(["time", "symbol"]).reset_index(drop=True)


def build_adjustment_ratio(adjusted_close: pd.Series, raw_close: pd.Series) -> pd.Series:
    adjusted_values = pd.to_numeric(adjusted_close, errors="coerce")
    raw_values = pd.to_numeric(raw_close, errors="coerce").replace(0, pd.NA)
    return adjusted_values / raw_values


def apply_auction_adjustment(
    auction_df: pd.DataFrame,
    ratio: pd.Series,
    *,
    disabled_index: Optional[pd.Index] = None,
) -> pd.DataFrame:
    if auction_df.empty:
        return auction_df.copy()
    adjusted_df = auction_df.copy()
    aligned_ratio = pd.to_numeric(ratio.reindex(adjusted_df.index), errors="coerce")
    disabled_mask = pd.Series(False, index=adjusted_df.index)
    if disabled_index is not None and len(disabled_index):
        disabled_mask.loc[disabled_index.intersection(adjusted_df.index)] = True
    missing_ratio_mask = aligned_ratio.isna() | disabled_mask
    for column in ("open_auction", "close_auction"):
        if column not in adjusted_df.columns:
            continue
        adjusted_df[column] = pd.to_numeric(adjusted_df[column], errors="coerce")
        adjusted_df.loc[~missing_ratio_mask, column] = adjusted_df.loc[~missing_ratio_mask, column] * aligned_ratio.loc[~missing_ratio_mask]
        adjusted_df.loc[missing_ratio_mask, column] = pd.NA
    if missing_ratio_mask.any():
        adjusted_df["missing_adjustment_ratio"] = missing_ratio_mask
    return adjusted_df


def expand_auction_base_columns(columns, *, swap_enabled: bool, include_diagnostics: bool) -> Optional[list[str]]:
    if columns is None:
        return None
    requested = [columns] if isinstance(columns, str) else list(columns)
    filtered = []
    for column in requested:
        text = str(column)
        if text.startswith("open_auction") or text.startswith("close_auction"):
            continue
        if text in {"open_auction_diff_bps", "close_auction_diff_bps", "missing_adjustment_ratio"}:
            continue
        filtered.append(text)
    expanded = list(dict.fromkeys(filtered))
    # Auction validation compares against bar open/close, and adjusted auction prices need
    # the bar close ratio. Internal reads therefore always need open/close when auctions are on.
    for base_column in ("open", "close"):
        if base_column not in expanded:
            expanded.append(base_column)
    return expanded


def _required_auction_sides(requested_columns, *, swap_enabled: bool) -> set[str]:
    if requested_columns is None:
        required = {"open", "close"}
    else:
        requested = {str(column) for column in (requested_columns if isinstance(requested_columns, list) else [requested_columns])}
        required = set()
        if "open_auction" in requested:
            required.add("open")
        if "close_auction" in requested:
            required.add("close")
    if swap_enabled:
        required.update({"open", "close"})
    return required


def join_auction_daily(
    base_df: pd.DataFrame,
    auction_df: pd.DataFrame,
    *,
    requested_columns=None,
    swap_enabled: bool = False,
    strict: bool = False,
    include_diagnostics: bool = False,
) -> pd.DataFrame:
    if base_df.empty:
        return base_df.copy()
    joined = base_df.copy()
    if auction_df.empty:
        for column in AUCTION_STORAGE_COLUMNS:
            if column not in {"time", "symbol"} and column not in joined.columns:
                joined[column] = pd.NA
    else:
        if isinstance(joined.index, pd.MultiIndex):
            auction_join = auction_df.copy()
            if not isinstance(auction_join.index, pd.MultiIndex):
                raise ValueError("Multi-symbol auction joins require a MultiIndex auction frame")
        else:
            auction_join = auction_df.copy()
            if isinstance(auction_join.index, pd.MultiIndex):
                symbols = auction_join.index.get_level_values("symbol").unique()
                if len(symbols) > 1:
                    raise ValueError("Single-symbol auction joins received multiple symbols")
                auction_join = auction_join.droplevel("symbol")
        joined = joined.join(auction_join, how="left")

    if include_diagnostics and "open" in joined.columns and "open_auction" in joined.columns:
        joined["open_auction_diff_bps"] = 10_000 * (pd.to_numeric(joined["open_auction"], errors="coerce") / pd.to_numeric(joined["open"], errors="coerce") - 1)
    if include_diagnostics and "close" in joined.columns and "close_auction" in joined.columns:
        joined["close_auction_diff_bps"] = 10_000 * (pd.to_numeric(joined["close_auction"], errors="coerce") / pd.to_numeric(joined["close"], errors="coerce") - 1)

    if strict:
        required_sides = _required_auction_sides(requested_columns, swap_enabled=swap_enabled)
        for side_name in required_sides:
            side_column = f"{side_name}_auction"
            if side_column not in joined.columns:
                raise ValueError(f"Strict auction mode requires {side_column}")
            missing_rows = joined.index[joined[side_column].isna()]
            if len(missing_rows):
                sample = list(missing_rows[:5])
                raise ValueError(f"Strict auction mode missing {side_column} for {len(missing_rows)} rows; sample={sample}")

    if swap_enabled:
        if "open" in joined.columns and "open_auction" in joined.columns:
            joined["open"] = joined["open_auction"].where(joined["open_auction"].notna(), joined["open"])
        if "close" in joined.columns and "close_auction" in joined.columns:
            joined["close"] = joined["close_auction"].where(joined["close_auction"].notna(), joined["close"])
    return joined


def compute_final_auction_coverage_date(end, *, now_et: Optional[pd.Timestamp] = None, close_grace_minutes: int = DEFAULT_CLOSE_GRACE_MINUTES) -> Optional[pd.Timestamp]:
    if end is None:
        return None
    end_date = pd.Timestamp(end).normalize()
    now_value = now_et if now_et is not None else pd.Timestamp.now(ET)
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize(ET)
    else:
        now_value = now_value.tz_convert(ET)
    today = now_value.normalize().tz_localize(None)
    if end_date < today:
        return end_date
    close_cutoff = pd.Timestamp(f"{today.date()} 16:00:00", tz=ET) + pd.Timedelta(minutes=close_grace_minutes)
    if now_value >= close_cutoff:
        return end_date
    return today - pd.Timedelta(days=1)


def summarize_auction_validation(
    joined_df: pd.DataFrame,
    *,
    warn_threshold: float,
    now_et: Optional[pd.Timestamp] = None,
    suppress_same_day_missing_close_until_final: bool = True,
    close_grace_minutes: int = DEFAULT_CLOSE_GRACE_MINUTES,
) -> dict[str, Any]:
    if joined_df.empty:
        return {
            "missing_open": 0,
            "missing_close": 0,
            "warn_open": 0,
            "warn_close": 0,
            "max_abs_diff_bps": 0.0,
            "examples": [],
        }
    now_value = now_et if now_et is not None else pd.Timestamp.now(ET)
    if now_value.tzinfo is None:
        now_value = now_value.tz_localize(ET)
    else:
        now_value = now_value.tz_convert(ET)
    today = now_value.normalize().tz_localize(None)

    if isinstance(joined_df.index, pd.MultiIndex):
        trade_dates = pd.DatetimeIndex(pd.to_datetime(joined_df.index.get_level_values("time"))).normalize()
        symbols = joined_df.index.get_level_values("symbol").astype(str)
    else:
        trade_dates = pd.DatetimeIndex(pd.to_datetime(joined_df.index)).normalize()
        symbols = pd.Index([None] * len(joined_df))
    summary_frame = joined_df.copy()
    summary_frame["_trade_date"] = trade_dates.values
    summary_frame["_symbol"] = symbols.values

    missing_open_mask = summary_frame.get("open_auction", pd.Series(pd.NA, index=summary_frame.index)).isna()
    missing_close_mask = summary_frame.get("close_auction", pd.Series(pd.NA, index=summary_frame.index)).isna()
    if suppress_same_day_missing_close_until_final:
        close_cutoff = pd.Timestamp(f"{today.date()} 16:00:00", tz=ET) + pd.Timedelta(minutes=close_grace_minutes)
        if now_value < close_cutoff:
            missing_close_mask &= summary_frame["_trade_date"] < today

    examples = []
    max_abs_diff = 0.0
    warn_open_mask = pd.Series(False, index=summary_frame.index)
    warn_close_mask = pd.Series(False, index=summary_frame.index)
    if "open_auction_diff_bps" in summary_frame.columns:
        warn_open_mask = summary_frame["open_auction_diff_bps"].abs() >= (warn_threshold * 10_000)
        if warn_open_mask.any():
            max_abs_diff = max(max_abs_diff, float(summary_frame.loc[warn_open_mask, "open_auction_diff_bps"].abs().max()))
    if "close_auction_diff_bps" in summary_frame.columns:
        warn_close_mask = summary_frame["close_auction_diff_bps"].abs() >= (warn_threshold * 10_000)
        if warn_close_mask.any():
            max_abs_diff = max(max_abs_diff, float(summary_frame.loc[warn_close_mask, "close_auction_diff_bps"].abs().max()))
    warning_rows = summary_frame[warn_open_mask | warn_close_mask].head(10)
    for index, row in warning_rows.iterrows():
        if warn_open_mask.loc[index]:
            examples.append((row["_symbol"], str(row["_trade_date"].date()), "open", row.get("open"), row.get("open_auction"), row.get("open_auction_diff_bps")))
        if warn_close_mask.loc[index]:
            examples.append((row["_symbol"], str(row["_trade_date"].date()), "close", row.get("close"), row.get("close_auction"), row.get("close_auction_diff_bps")))
    return {
        "missing_open": int(missing_open_mask.sum()),
        "missing_close": int(missing_close_mask.sum()),
        "warn_open": int(warn_open_mask.sum()),
        "warn_close": int(warn_close_mask.sum()),
        "max_abs_diff_bps": max_abs_diff,
        "examples": examples[:10],
    }


def download_primary_auction_daily(
    connector,
    symbols: list[str],
    start,
    end,
    *,
    asof=None,
    source_opts: Optional[dict] = None,
) -> dict[str, Any]:
    options = dict(source_opts or {})
    auction_events, processed_symbols = download_auction_events_multi(
        connector,
        symbols,
        start,
        end,
        asof=asof,
        batch_size=int(options.get("auction_batch_size", 200)),
        chunk_days=int(options.get("auction_chunk_days", 90)),
        limit=int(options.get("auction_limit", DEFAULT_AUCTION_LIMIT)),
        retries=int(options.get("auction_retries", 5)),
        backoff_max_seconds=float(options.get("auction_backoff_max_seconds", 30.0)),
    )
    listing_exchange_map = resolve_listing_exchange_map(connector, symbols)
    session_boundaries = resolve_session_boundaries(connector, start, end)
    normalized_daily = normalize_primary_auction_daily(
        auction_events,
        listing_exchange_map,
        allow_unmapped_primary=bool(options.get("auction_allow_unmapped_primary", False)),
        session_boundaries=session_boundaries,
    )
    coverage_end = compute_final_auction_coverage_date(end)
    coverage_updates = {
        symbol: min(coverage_end, auction_events.attrs.get("coverage_updates", {}).get(symbol, coverage_end))
        for symbol in processed_symbols
    }
    return {
        "daily": normalized_daily,
        "processed_symbols": processed_symbols,
        "coverage_updates": coverage_updates,
        "listing_exchange_map": listing_exchange_map,
        "session_boundaries": session_boundaries,
    }
