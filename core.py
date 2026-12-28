"""FlexData — orchestrates storage, connectors, and user-facing reads.

High-level invariants / gotchas:
- **Intraday storage**: stored parquet `time` is tz-naive UTC for all markets.
- **Daily storage (US assets)**: `time` is ET session date (tz-naive midnight).
- **`get()` output defaults**: equities+futures intraday are returned as US/Eastern tz-naive;
  crypto remains UTC tz-naive.
- **Session selection**: equities use `session="rth|eth|full"` at read-time; futures use the
  same `session` knob with product-specific RTH windows.
- **Bounds interpretation for intraday**: equities+futures `start/end` are interpreted in ET
  and converted to UTC for store reads; crypto uses UTC.
- **Schema markers**: `<db_root>/<source>/meta.json` prevents silently mixing legacy ET-stored
  equities intraday with canonical UTC intraday.

Auto-aggregate (`auto_aggregate=True`, default):
- `get(timeframe="15m")` reads the finest available stored TF (e.g. "5m" or "1m") and
  aggregates on-the-fly via `_aggregate_intraday_df`. Never touches storage layout.
- Pipeline order: read → session filter → aggregate → column filter → adjust → ET-naive.
  Session filter MUST precede aggregation (prevents cross-session bars).
  Adjustment MUST follow aggregation (daily ratio is constant, cheaper on fewer bars).
- Futures always aggregate from "1m" (only "1m"/"1d" are ever stored for futures).
- Futures contract metadata (`contract`) is opt-in at read time via
  `get(..., market="futures", include_contract=True)`.
- `_ensure_data` receives `source_tf` (the TF to download), never the user-visible TF.
  Critical for futures: download() rejects timeframes other than "1m"/"1d".
- `bar_offset` (int, minutes): shifts bucket origin relative to session start.
  bar_offset=-2 → 1h candles at 9:28, 10:28 ... instead of 9:30, 10:30 ...
"""
import fnmatch
import gc
import hashlib
import json
import os
import re
import time
from datetime import date as _date, datetime as _datetime, time as _time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union
import numpy as np
import pandas as pd
try:
    from tqdm import tqdm as _tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable/broken
    def _tqdm(iterable, *args, **kwargs):
        return iterable
from photondata.storage import ParquetStore, atomic_replace, merged_download_start
from photondata.connectors import get_connector_with_config as get_connector
from photondata import ticker_history
from photondata.source_spec import resolve_source_spec
from photondata.quality import (
    FINDING_COLUMNS,
    QualityCatalog,
    attach_peer_evidence,
    classify_bars,
)
from photondata.ranked_universe import (
    INTERNAL_RANKED_MEMBERSHIP_COLUMN,
    RANKED_CACHE_KIND,
    RANKED_CACHE_SCHEMA_VERSION,
    THIN_DAY_SESSIONS,
    apply_asof_lag_to_pairs,
    cache_relevant_source_opts,
    effective_min_history,
    normalize_ranked_universe_spec,
    normalize_universe_materialization,
    ranked_cache_paths,
    ranked_pairs_metric_mode,
    stable_hash,
    selector_query_start,
    validate_ranked_universe_v1,
)
from photondata.utils import (
    exclude_sync_conflict_artifacts, log, parse_date, normalize_symbols,
    is_daily_timeframe, sanitize_symbol, _tf_to_minutes, find_best_source_tf,
)

_DEFAULT_PATH = os.environ.get("FLEXDATA_PATH", os.path.expanduser("~/data/flexdata"))
_DEFAULT_START = "2003-09-10"
_DATE_ONLY_RE = r"^\d{4}-\d{2}-\d{2}$"
_ASSET_TYPE_ALIASES = {
    "CS": "CS",
    "COMMONSTOCK": "CS",
    "COMMON": "CS",
    "STOCK": "CS",
    "STOCKS": "CS",
    "EQUITY": "CS",
    "EQUITIES": "CS",
    "ETF": "ETF",
    "ETFS": "ETF",
    "EXCHANGETRADEDFUND": "ETF",
    "EXCHANGETRADEDFUNDS": "ETF",
    "UNKNOWN": "UNKNOWN",
}


class SyncUnavailable(RuntimeError):
    """Raised when a required data sync cannot be started."""


class _YahooUnavailable(SyncUnavailable):
    """Raised when the optional Yahoo connector cannot be loaded."""


class StaleDataError(RuntimeError):
    """Raised when a current daily read would serve bars older than the previous closed session."""


# Index tickers have no Alpaca bars, so a default read of them keeps Polygon.
_INDEX_TICKERS = frozenset({"VIX", "VVIX", "SKEW", "VIX3M"})


def _is_index_symbol(symbol: str) -> bool:
    s = str(symbol).upper().split("@", 1)[0].strip()
    return s.startswith(("I:", "^")) or s in _INDEX_TICKERS


def _default_price_source(symbols, market: Optional[str] = None) -> str:
    """Alpaca for US equities/ETFs; Polygon when the request includes an index ticker.

    Futures and crypto route by ``market``; they keep the old "polygon" placeholder so
    their paths see exactly the arguments they saw before.
    """
    if market in ("futures", "crypto", "crypto-spot"):
        return "polygon"
    if symbols in (None, "", []):
        return "alpaca"
    syms = [symbols] if isinstance(symbols, str) else list(symbols)
    return "polygon" if any(_is_index_symbol(s) for s in syms) else "alpaca"


def _reject_yahoo_futures_market(source, market):
    if market == "futures" and str(source).strip().lower() == "yahoo":
        raise ValueError("Use source='yahoo' without market='futures'.")


def _reject_ibkr_intraday(source, timeframe):
    if (source is not None and timeframe is not None and not is_daily_timeframe(timeframe)
            and resolve_source_spec(source).provider == "ibkr"):
        raise ValueError(f"IBKR intraday bars are not stored; use photondata.ibkr_bars(symbol, "
                         f"timeframe={timeframe!r}, ...) to fetch them")


def _reject_futures_kwargs(method, kwargs):
    _reject_yahoo_futures_market(kwargs.get("source"), "futures")
    if kwargs:
        raise TypeError(f"FlexData.{method}() got an unexpected keyword argument {next(iter(kwargs))!r}")


_YAHOO_FUTURE_KINDS = {"future", "yahoo_continuous"}


def _yahoo_symbol_kinds(source: str, symbols) -> dict[str, str]:
    if source != "yahoo":
        return {}
    try:
        from photondata.connectors.yahoo import yahoo_symbol_kind
    except ModuleNotFoundError as exc:
        if exc.name != "photondata.connectors.yahoo":
            raise
        return {}
    return {symbol: yahoo_symbol_kind(symbol) for symbol in symbols}


@lru_cache(maxsize=1)
def _get_yahoo_futures_calendar():
    import exchange_calendars as xcals

    return xcals.get_calendar("us_futures", start="2000-01-01", end="2050-12-31")


def _last_closed_yahoo_futures_session() -> pd.Timestamp:
    closes = _get_yahoo_futures_calendar().closes
    return closes.index[closes.searchsorted(pd.Timestamp.now("US/Eastern"), side="right") - 1]


def _yahoo_futures_intraday_target(now, end, timeframe):
    mins = _tf_to_minutes(timeframe)
    if not mins:
        return None
    requested = _bound_to_utc_naive(end, local_tz="US/Eastern", is_end=True)
    at = min(now, requested.tz_localize("UTC")) if requested is not None else now
    calendar = _get_yahoo_futures_calendar()
    opens = calendar.opens
    session = opens.searchsorted(at, side="right") - 1
    if session < 0:
        return None
    bar = pd.Timedelta(minutes=mins)
    if now < opens.iloc[session] + bar:
        session -= 1
        if session < 0:
            return None
    opened = opens.iloc[session]
    closes = calendar.execution_time_from_close(calendar.closes.iloc[session])
    last_start = min(at, min(closes, now) - bar)
    return (opened + (last_start - opened) // bar * bar).tz_convert("UTC").tz_localize(None)


def _yahoo_contract_is_final(symbol, entry, now):
    from photondata.connectors.yahoo import yahoo_contract_month_end

    month_end = yahoo_contract_month_end(symbol)
    # Yahoo cannot fetch more bars after the contract month ends.
    return month_end is not None and now.date() > month_end.date() and bool(entry.get("end"))


def _crypto_deliveries(connector, market_type: str) -> dict:
    """deliveryDate of each delisted USD-M perp, so downloads stop there (Binance Vision pads them
    with flat zero-volume bars). Without exchangeInfo the run continues uncut and says so."""
    if market_type == "spot":
        return {}
    try:
        return connector.delisted_um_contracts()
    except Exception as e:
        log.warning("Binance exchangeInfo unavailable (%s); delisted perps are not cut at delivery this run", e)
        return {}


def _failure_reason(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _bv_failure_leaves_hole(label: str, reason: str, covered, timeframe: str) -> bool:
    """Whether storing the Binance Vision chunks after this failed one would hide a hole from every later run
    (crypto downloads resume from the newest stored bar). A day Binance Vision never published (404) stays
    reported but is not held, and a failed re-fetch of a file whose last bar is already stored leaves no hole."""
    from photondata.crypto import tf_duration
    if str(reason).startswith("FileNotFoundError"):
        return False
    if covered is None:
        return True
    token = str(label).rsplit(" ", 1)[-1]   # "SYM tf 2026-11-21" (daily) or "SYM tf 2026-10" (monthly)
    try:
        first = pd.Timestamp(token)
    except ValueError:
        return True
    end = first + (pd.DateOffset(months=1) if len(token) == 7 else pd.Timedelta(days=1))
    bar = pd.DateOffset(months=1) if timeframe == "1mo" else pd.Timedelta(tf_duration(timeframe))
    return pd.Timestamp(covered) < end - bar   # the file's last bar is not stored yet


def _has_expected_equity_session(start, end, *, start_exclusive: bool) -> bool:
    """Whether an equity request range contains an XNYS session."""
    from photondata.sessions import is_us_equity_trading_day

    start_date = pd.Timestamp(start).date()
    end_date = pd.Timestamp(end).date()
    if start_exclusive:
        start_date += pd.Timedelta(days=1).to_pytimedelta()
    if start_date > end_date:
        return False
    return any(
        is_us_equity_trading_day(day)
        for day in pd.date_range(start_date, end_date, freq="D")
    )


def _missing_equity_sessions(after, times, sessions=None) -> list:
    """Expected sessions after ``after`` and up to the last returned date."""
    from photondata.sessions import is_us_equity_trading_day

    present = set(pd.DatetimeIndex(pd.to_datetime(times)).normalize())
    if not present:
        return []
    if sessions is not None:
        expected = sessions[(sessions > pd.Timestamp(after).normalize()) & (sessions <= max(present))]
        return list(expected.difference(present))
    days = pd.date_range(pd.Timestamp(after).normalize() + pd.Timedelta(days=1), max(present), freq="D")
    return [day for day in days if day not in present and is_us_equity_trading_day(day)]


_GAP_RETRY_SESSIONS = 5


def _gap_is_recent(day, newest, sessions=None) -> bool:
    """Whether ``day`` is among the last 5 sessions up to ``newest``."""
    from photondata.sessions import is_us_equity_trading_day

    if sessions is not None:
        count = sessions.searchsorted(newest, side="right") - sessions.searchsorted(day)
        return count <= _GAP_RETRY_SESSIONS
    days = pd.date_range(pd.Timestamp(day).normalize(), pd.Timestamp(newest).normalize(), freq="D")
    return sum(is_us_equity_trading_day(d) for d in days) <= _GAP_RETRY_SESSIONS


def _state_covered_times(times, missing, label: str, held: list, accepted: list, sessions=None):
    """The part of ``times`` that sync state may cover; rows are written either way.

    A missing session among the last 5 before the newest returned day keeps state
    before the earliest such session, so the next sync asks again. Older missing
    sessions alone are accepted.
    """
    newest = times.max()
    missing = [day for day in missing if day < newest]
    if not missing:
        return times
    gap = f"{label} " + ", ".join(str(day.date()) for day in missing)
    recent = [day for day in missing if _gap_is_recent(day, newest, sessions)]
    if not recent:
        accepted.append(gap)
        return times
    held.append(gap)
    return times[times < min(recent)]


def _log_daily_gaps(path: str, held: list, accepted: list):
    if held:
        log.warning("%s: %d series miss a recent session; rows written, state kept before it "
                    "so the next sync asks again: %s", path, len(held), ", ".join(sorted(held)[:20]))
    if accepted:
        log.warning("%s: %d series miss an older session; gap accepted: %s",
                    path, len(accepted), ", ".join(sorted(accepted)[:20]))


def _drop_unfinished_daily(df: pd.DataFrame, source: str, symbol: Optional[str] = None) -> pd.DataFrame:
    """Drop daily rows dated after the last closed session.

    A sync during the session would otherwise store the vendor's forming bar
    as final. Sync state then ends on the last closed session, so the next sync
    after the close fetches that day again.
    """
    from photondata.sessions import last_closed_us_equity_session

    if df.empty or resolve_source_spec(source).is_non_us:
        return df
    t = pd.DatetimeIndex(pd.to_datetime(df["time"] if "time" in df.columns else df.index))
    if t.tz is not None:
        t = t.tz_convert("America/New_York").tz_localize(None)
    yahoo_future = symbol is not None and (
        _yahoo_symbol_kinds(source, [symbol]).get(symbol) in _YAHOO_FUTURE_KINDS
    )
    last_closed = (_last_closed_yahoo_futures_session() if yahoo_future
                   else last_closed_us_equity_session())
    return df[np.asarray(t.normalize() <= last_closed)]


def _check_stale_daily(df: pd.DataFrame, symbols: list[str], single: bool,
                       source: str, end: Optional[pd.Timestamp], mode: str,
                       yahoo_state: Optional[dict] = None) -> list:
    """Find symbols in a current daily read whose stored bars miss more than the newest closed session.

    The newest closed session may not be published yet, so a last bar on the session
    before it passes. Symbols with no bars in ``df`` are left to the existing handling.
    """
    from photondata.sessions import _get_xnys_calendar, last_closed_us_equity_session

    if df.empty:
        return []
    if single:
        last_bars = {symbols[0]: pd.Timestamp(df.index.max())}
    else:
        times = pd.to_datetime(df.index.get_level_values("time"))
        last_bars = pd.Series(times, index=df.index.get_level_values("symbol")).groupby(level=0).max().to_dict()
    kinds = _yahoo_symbol_kinds(source, last_bars)
    closed_sessions, stale = {}, []
    stale_session_dates = set()
    for sym, bar in sorted(last_bars.items()):
        if yahoo_state is not None and kinds.get(sym) == "future":
            entry = yahoo_state.get(sym, {}).get("1d", {}).get("raw", {})
            if _yahoo_contract_is_final(sym, entry, pd.Timestamp.now("US/Eastern")):
                continue
        yahoo_future = kinds.get(sym) in _YAHOO_FUTURE_KINDS
        if yahoo_future not in closed_sessions:
            if yahoo_future:
                last_closed = _last_closed_yahoo_futures_session()
                sessions = _get_yahoo_futures_calendar().sessions
            else:
                last_closed = last_closed_us_equity_session()
                sessions = _get_xnys_calendar().closes.index
            closed_sessions[yahoo_future] = (last_closed, sessions[sessions.get_loc(last_closed) - 1])
        last_closed, expected = closed_sessions[yahoo_future]
        if (end is None or end.normalize() >= last_closed) and pd.Timestamp(bar).normalize() < expected:
            stale.append({"symbol": sym, "source": source, "last_bar": pd.Timestamp(bar).date().isoformat(),
                          "expected": expected.date().isoformat()})
            stale_session_dates.add(last_closed.date().isoformat())
    if not stale:
        return stale
    closed = ", ".join(sorted(stale_session_dates))
    message = f"Stale daily data; last closed session is {closed}: " + "; ".join(
        f"{v['symbol']} (source={v['source']}, last bar {v['last_bar']}, expected {v['expected']} or later)"
        for v in stale)
    if mode == "raise":
        raise StaleDataError(message)
    log.warning("%s", message)
    return stale


def _sync_outcome(symbols: list[str], failure_reasons: dict[str, str]) -> dict:
    failed_symbols = sorted(failure_reasons)
    return {
        "success": len(symbols) - len(failed_symbols),
        "failed": len(failed_symbols),
        "failed_symbols": failed_symbols,
        "failure_reasons": {symbol: failure_reasons[symbol] for symbol in failed_symbols},
    }


def _merge_sync_outcomes(symbols: list[str], outcomes: list[dict]) -> dict:
    failure_reasons = {}
    capped = {}
    for outcome in outcomes:
        failure_reasons.update(outcome.get("failure_reasons") or {})
        capped.update(outcome.get("capped") or {})
    merged = _sync_outcome(symbols, failure_reasons)
    if capped:
        merged["capped"] = capped
    return merged


def _cap_record(requested_end, available_end, accepted_end=None) -> dict:
    """What a vendor-capped request asked for and the end the vendor named (ISO strings).

    ``accepted_end`` is the cutoff actually served when it differs from the named end (licence day edge).
    """
    record = {"requested_end": pd.Timestamp(requested_end).isoformat(),
              "available_end": pd.Timestamp(available_end).isoformat()}
    if accepted_end is not None:
        record["accepted_end"] = pd.Timestamp(accepted_end).isoformat()
    return record


def _start_caps_by_symbol(lane_caps: dict) -> dict:
    capped = {}
    for (symbol, _, _), cap in lane_caps.items():
        prior = capped.get(symbol)
        if prior is None or pd.to_datetime(cap["available_start"], utc=True) > pd.to_datetime(
                prior["available_start"], utc=True):
            capped[symbol] = cap
    return capped


def _attach_sync_outcome(df: pd.DataFrame, outcome: Optional[dict],
                         requested_symbols: list[str],
                         capped: Optional[dict] = None) -> pd.DataFrame:
    # A capped symbol received only part of the requested window.
    if capped:
        df.attrs["flexdata_capped"] = [{"symbol": symbol, **capped[symbol]} for symbol in sorted(capped)]
    elif isinstance(df.attrs.get("flexdata_capped"), dict):
        # Older cached parquet may contain the connector's request metadata.
        df.attrs.pop("flexdata_capped")
    if outcome is None:
        return df
    available = set()
    if not df.empty:
        if isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
            available.update(str(s).upper() for s in df.index.get_level_values("symbol"))
        elif len(requested_symbols) == 1:
            available.add(requested_symbols[0])
        elif isinstance(df.columns, pd.MultiIndex):
            for level in range(df.columns.nlevels):
                values = {str(v).upper() for v in df.columns.get_level_values(level)}
                available.update(values.intersection(requested_symbols))
        else:
            available.update(str(c).upper() for c in df.columns if str(c).upper() in requested_symbols)
    attached = dict(outcome)
    attached["failure_reasons"] = dict(outcome.get("failure_reasons") or {})
    attached["failed_symbols"] = list(outcome.get("failed_symbols") or [])
    # A required symbol whose local read failed was not delivered, whatever the sync reported.
    read_failures = {symbol: reason
                     for symbol, reason in (df.attrs.get("_flexdata_failed_symbols") or {}).items()
                     if symbol in requested_symbols and symbol not in attached["failure_reasons"]}
    if read_failures:
        attached.update(_sync_outcome(requested_symbols, {**attached["failure_reasons"], **read_failures}))
    attached["served_stale"] = [
        symbol for symbol in attached["failed_symbols"] if symbol in available
    ]
    capped_symbols = sorted(symbol for symbol in (capped or {})
                            if symbol in requested_symbols and symbol not in attached["failed_symbols"])
    if capped_symbols:
        # Counted apart: success + failed + len(capped) == symbols; capped is not a failure.
        attached["capped"] = capped_symbols
        attached["success"] = attached.get("success", 0) - len(capped_symbols)
    df.attrs["flexdata_sync_outcome"] = attached
    return df


def _futures_fetch_end(now) -> tuple:
    """(the newest COMPLETE Eastern calendar day, its exclusive end as a UTC instant).

    The store keys futures by UTC day, but every reader of this lane works in Eastern days:
    ``_bound_to_utc_naive(end, local_tz="US/Eastern", is_end=True)`` ends a day at 04:59:59.999 UTC
    the next morning, and the daily rebuild moves post-close bars to the next trade date. A window
    that ended at midnight UTC therefore stopped four or five hours short of the Eastern day it was
    meant to complete, and 19:00-23:59 ET was absent from every stored day.

    The day is complete: a partial day stored as a whole one is the fault this lane cannot have. The
    boundary follows the offset, so it is 05:00 UTC in winter and 04:00 in summer, never a fixed hour.
    """
    moment = pd.Timestamp(now)
    moment = moment.tz_localize("UTC") if moment.tzinfo is None else moment.tz_convert("UTC")
    today_et = moment.tz_convert("US/Eastern").normalize()
    last_complete = (today_et - pd.Timedelta(days=1)).date()
    end_excl = (pd.Timestamp(last_complete) + pd.Timedelta(days=1)) \
        .tz_localize("US/Eastern").tz_convert("UTC")
    return last_complete, end_excl


def _databento_available_end_from_error(exc: Exception) -> Optional[pd.Timestamp]:
    """Extract Databento's latest queryable UTC timestamp from a range error."""
    # Old 422: "available up to '<ts>'"; licence-lag 422: "Try again with an end time before <ts>."
    match = re.search(r"available up to '([^']+)'|end time before '?(\d{4}-\d{2}-\d{2}T[\d:]+(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)",
                      str(exc), flags=re.IGNORECASE)
    if not match:
        return None
    try:
        timestamp = pd.Timestamp(match.group(1) or match.group(2))
    except Exception:
        return None
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _databento_licence_day_edge(exc: Exception, start, refused_end) -> Optional[pd.Timestamp]:
    """00:00 UTC of the day a licence-lag 422 ("end time before <ts>") names, if strictly inside (start, refused_end)."""
    text = str(exc).lower()
    if "dataset_unavailable_range" not in text or not any(w in text for w in ("license", "licence", "subscription")):
        return None
    named_end = _databento_available_end_from_error(exc)
    if named_end is None:
        return None
    day_edge = named_end.normalize()
    return day_edge if start < day_edge < refused_end else None


def _databento_available_start_from_error(exc: Exception) -> Optional[pd.Timestamp]:
    """Extract the dataset's earliest queryable UTC timestamp from a Databento range error."""
    match = re.search(r"before the available start of dataset \S+ \('([^']+)'\)", str(exc),
                      flags=re.IGNORECASE)
    if not match:
        return None
    try:
        timestamp = pd.Timestamp(match.group(1))
    except Exception:
        return None
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _futures_range_has_session(a, b) -> bool:
    """Whether a UTC day range can hold Globex bars: not only Saturdays and Good Fridays (CME fully closed)."""
    from pandas.tseries.holiday import GoodFriday
    days = pd.date_range(pd.Timestamp(a).normalize(), pd.Timestamp(b).normalize(), freq="D")
    closed = set(GoodFriday.dates(days.min(), days.max())) if len(days) else set()
    return any(d.dayofweek != 5 and d not in closed for d in days)


def _remaining_missing_ranges(existing, recovered, failed) -> list[list[str]]:
    """Futures ``missing_ranges`` after a call: old ranges minus the day spans it re-fetched, plus its failures.

    Ranges with no Globex session cannot hold bars and count as resolved.
    """
    remaining = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in existing]
    for good_start, good_end in recovered:
        uncovered = []
        for a, b in remaining:
            if b < good_start or a > good_end:
                uncovered.append((a, b))
            else:
                if a < good_start:
                    uncovered.append((a, good_start - pd.Timedelta(days=1)))
                if b > good_end:
                    uncovered.append((good_end + pd.Timedelta(days=1), b))
        remaining = uncovered
    missing = {(str(a.date()), str(b.date())) for a, b in remaining} | set(failed)
    return [list(r) for r in sorted(missing) if _futures_range_has_session(*r)]


def _canonical_asset_type(value) -> str:
    text = "" if value is None else str(value).strip().upper()
    compact = re.sub(r"[^A-Z0-9]+", "", text)
    return _ASSET_TYPE_ALIASES.get(compact, text or "UNKNOWN")


def _normalize_asset_type_filter(values) -> Optional[set[str]]:
    if values is None:
        return None
    if isinstance(values, str):
        raw_values = [values]
    else:
        raw_values = list(values)
    out = {_canonical_asset_type(v) for v in raw_values if str(v).strip()}
    return out


def _normalize_upper_filter(values) -> Optional[set[str]]:
    if values is None:
        return None
    if isinstance(values, str):
        raw_values = [values]
    else:
        raw_values = list(values)
    out = {str(v).strip().upper() for v in raw_values if str(v).strip()}
    return out


def _metadata_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float) != 0
    text = series.fillna("").astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y"})


def _is_date_only_str(x) -> bool:
    return isinstance(x, str) and bool(pd.Series([x]).str.match(_DATE_ONLY_RE).iloc[0])


def _format_bound_for_connector(x, *, default: str) -> str:
    """Preserve the public distinction between date and timestamp bounds."""
    if x is None:
        return default
    if _is_date_only_bound(x):
        return pd.Timestamp(x).date().isoformat()
    return str(x if isinstance(x, str) else pd.Timestamp(x))


def _is_date_only_bound(x) -> bool:
    if x is None:
        return False
    if _is_date_only_str(x):
        return True
    if isinstance(x, _date) and not isinstance(x, _datetime):
        return True
    return False


def _bound_to_utc_naive(x, *, local_tz: str, is_end: bool) -> Optional[pd.Timestamp]:
    if x is None:
        return None
    if _is_date_only_bound(x):
        d = pd.Timestamp(x).date()
        ts_local = pd.Timestamp(d)
        if is_end:
            ts_local = ts_local + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    else:
        ts_local = pd.Timestamp(x)
        if is_end:
            ts_local = ts_local - pd.Timedelta(nanoseconds=1)
    if ts_local.tzinfo is None:
        ts_local = ts_local.tz_localize(local_tz)
    else:
        ts_local = ts_local.tz_convert(local_tz)
    return ts_local.tz_convert("UTC").tz_localize(None)


def _to_local_tz_naive(ts: Optional[pd.Timestamp], *, local_tz: str) -> Optional[pd.Timestamp]:
    """Normalize user-supplied timestamps for safe comparisons.

    - If tz-aware: convert to `local_tz` and drop timezone info.
    - If tz-naive: treat as already in `local_tz` (do not shift).
    """
    if ts is None:
        return None
    if not isinstance(ts, pd.Timestamp):
        ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        return ts
    return ts.tz_convert(local_tz).tz_localize(None)


def _bound_day(ts, source: str) -> Optional[pd.Timestamp]:
    """The day a bound falls on, as the midnight label ``source``'s daily rows carry: UTC days for crypto, else New York."""
    tz = "UTC" if "crypto" in source else "US/Eastern"
    return None if ts is None else _to_local_tz_naive(ts, local_tz=tz).normalize()


def _utc_naive_index_to_et_naive(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if isinstance(df.index, pd.MultiIndex):
        t = pd.DatetimeIndex(pd.to_datetime(df.index.get_level_values("time"))).tz_localize("UTC")
        t_et = t.tz_convert("America/New_York").tz_localize(None)
        levels = [t_et]
        for name in df.index.names[1:]:
            levels.append(df.index.get_level_values(name))
        dfo = df.copy()
        dfo.index = pd.MultiIndex.from_arrays(levels, names=df.index.names)
        return dfo.sort_index()
    if isinstance(df.index, pd.DatetimeIndex):
        t = pd.DatetimeIndex(pd.to_datetime(df.index)).tz_localize("UTC")
        dfo = df.copy()
        dfo.index = t.tz_convert("America/New_York").tz_localize(None)
        dfo.index.name = "time"
        return dfo
    return df


def _inclusive_end_if_date_only(x) -> Optional[pd.Timestamp]:
    """Convert a date-only bound to an inclusive end-of-day Timestamp.

    For intraday filtering, entity and user bounds are often stored as date-only values
    (tz-naive midnight). Interpreting those literally would exclude the entire day.
    """
    if x is None:
        return None
    ts = pd.Timestamp(x)
    if _is_date_only_bound(x):
        return ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return ts


def _ts_max(a, b):
    """max() that treats None as -infinity."""
    if a is None: return b
    if b is None: return a
    return max(a, b)


def _ts_min(a, b):
    """min() that treats None as +infinity."""
    if a is None: return b
    if b is None: return a
    return min(a, b)


def _tz_naive_date(ts):
    """Extract date as tz-naive midnight Timestamp for day-level comparison.
    Returns None for None/NaT/unparseable (safe for downstream comparisons).
    """
    if ts is None:
        return None
    try:
        result = pd.Timestamp(ts.date())
        return None if pd.isna(result) else result
    except (ValueError, AttributeError):
        return None


def _intraday_same_day_freshness_active(now_local: pd.Timestamp,
                                        market: Optional[str]) -> bool:
    """Return True when same-day timestamp freshness should be enforced.

    This avoids treating a partial same-day intraday cache as permanently fresh
    while also avoiding noisy off-session refresh attempts.
    """
    now_local = pd.Timestamp(now_local)
    if now_local.tzinfo is not None:
        now_local = now_local.tz_localize(None)
    wd = now_local.weekday()
    tod = now_local.time()

    if market in ("crypto", "crypto-spot"):
        return True

    if market == "futures":
        if wd == 5:
            return False
        if wd == 6:
            return tod >= _time(18, 0)
        if wd == 4:
            return tod < _time(17, 0)
        return not (_time(17, 0) <= tod < _time(18, 0))

    from photondata.sessions import is_us_equity_trading_day
    if not is_us_equity_trading_day(now_local):
        return False
    return _time(4, 0) <= tod < _time(20, 0)


def _latest_completed_bar_start_local(now_local: pd.Timestamp,
                                      timeframe: str) -> Optional[pd.Timestamp]:
    mins = _tf_to_minutes(timeframe)
    if mins is None:
        return None
    now_local = pd.Timestamp(now_local)
    if now_local.tzinfo is not None:
        now_local = now_local.tz_localize(None)
    bucket_start = now_local.floor(f"{mins}min")
    return bucket_start - pd.Timedelta(minutes=mins)


def _intraday_freshness_cutoff_local(now_local: pd.Timestamp,
                                     timeframe: str) -> Optional[pd.Timestamp]:
    """Allow one completed-bar lag before forcing an intraday top-off update."""
    latest_completed = _latest_completed_bar_start_local(now_local, timeframe)
    mins = _tf_to_minutes(timeframe)
    if latest_completed is None or mins is None:
        return None
    return latest_completed - pd.Timedelta(minutes=mins)


def _best_state_entry(state: dict, sym: str, timeframe: str,
                      is_futures: bool = False):
    """Get best available state entry for sym+timeframe.

    Futures: always look up '1m' — daily is derived by rebuild, not in state.
    Others: prefer adjusted for daily, raw for intraday.
    """
    lookup_tf = "1m" if is_futures else timeframe
    sym_state = state.get(sym, {}).get(lookup_tf, {})
    if not sym_state:
        return None
    is_daily = is_daily_timeframe(lookup_tf)
    entry = (sym_state.get("adjusted" if is_daily else "raw")
             or sym_state.get("raw") or sym_state.get("adjusted"))
    if not entry or not entry.get("end"):
        return None
    return entry


# ── Auto-aggregate helpers ─────────────────────────────────────────────────────
# Pure module-level functions; no FlexData state needed.

def _expand_agg_columns(columns: Optional[list]) -> Optional[list]:
    """Expand user-requested columns to include aggregation dependencies.

    Returns None (= read all columns) when columns is None.
    Always adds 'close': _aggregate_intraday_df uses it for the dropna guard.
    Adds 'volume' when 'vwap' is requested: needed for the weighted average.
    The final column filter in the caller trims the result back to the user's
    original list, so the extra reads are invisible to callers.
    """
    if columns is None:
        return None
    needed = set(columns) | {"close"}
    if "vwap" in columns:
        needed.add("volume")
    return sorted(needed)


def _aggregate_intraday_df(df: pd.DataFrame, target_tf: str,
                           *, tz_groupby: str = "America/New_York",
                           bar_offset: int = 0,
                           session_origin=None,
                           crypto: bool = False) -> pd.DataFrame:
    """Aggregate UTC tz-naive single-symbol intraday DataFrame to target_tf.

    Input:   DatetimeIndex, UTC tz-naive, OHLCV columns present.
    Output:  same format, bars at target_tf boundaries (bar-start label).

    Parameters
    ----------
    tz_groupby:
        Timezone for grouping bars into calendar days. Use "America/New_York"
        for equities/futures, "UTC" for crypto.
    session_origin:
        Optional per-row session anchors (UTC tz-naive). Rows with the same anchor
        form one session and buckets count from the anchor instead of the first
        bar, so bar edges do not depend on where a read starts (futures Globex).
    bar_offset:
        Signed integer minutes. Shifts the bucket origin relative to the
        first bar of each session (or to ``session_origin``). bar_offset=-2 → 1h candles start 2 min
        earlier (9:28, 10:28, ...). abs(bar_offset) must be < req_mins.
    crypto:
        Crypto read path: buckets sit on fixed UTC boundaries (minutes since 00:00 UTC, shifted by
        bar_offset, divided by the bucket size) and are labelled at the bucket start, so a missing
        first bar does not move them; quote_volume, trades and the taker volumes are summed.

    Gotchas
    -------
    - Session filter MUST be applied BEFORE calling this function; otherwise
      a bar could span session boundaries (e.g. pre-market mixed with RTH).
    - bar-start labeling: each output bar is labeled at the UTC timestamp of
      its first source bar, NOT at an epoch-aligned boundary. This is correct
      for non-standard intervals (7m, 13m) and bar_offset cases.
    - groupby(sort=False): string key "20240108_10" sorts lexicographically
      before "20240108_2", which would be wrong. Correct order comes from the
      final sort_index() on real UTC timestamps.
    - work.index.name is forced to "time" so reset_index() always creates a
      column named "time" (synthetic DataFrames may have unnamed indexes).
    - Minutes-since-epoch uses timedelta arithmetic (not astype(int64)), which
      is resolution-agnostic: works for datetime64[ns], [us], [ms], [s].
    """
    if df.empty:
        return df

    # ── input validation ───────────────────────────────────────────────────────
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            f"_aggregate_intraday_df requires a DatetimeIndex, got {type(df.index).__name__}")
    if df.index.tz is not None:
        raise ValueError(
            f"_aggregate_intraday_df requires a tz-naive UTC index, "
            f"got tz={df.index.tz!r}. Strip timezone before calling.")
    req_mins = _tf_to_minutes(target_tf)
    if req_mins is None or req_mins <= 0:
        raise ValueError(f"Cannot aggregate to daily/unsupported timeframe: {target_tf!r}")
    if bar_offset != 0 and abs(bar_offset) >= req_mins:
        raise ValueError(
            f"bar_offset ({bar_offset} min) must be smaller in magnitude "
            f"than target timeframe ({req_mins} min)"
        )

    # ── vwap prep ──────────────────────────────────────────────────────────────
    has_vwap = "vwap" in df.columns and "volume" in df.columns
    work = df.copy()
    work.index.name = "time"           # ensure named; reset_index() relies on it
    if has_vwap:
        # Bars with NaN vwap are excluded from BOTH numerator and denominator.
        # Using fillna(0) for NaN-vwap bars in the numerator AND tracking only
        # valid-vwap volume avoids the bias that would arise from including such
        # bars' volume in the denominator while contributing 0 to the numerator.
        valid_vwap = work["vwap"].notna()
        work["_vwap_vol"] = work["vwap"].fillna(0) * work["volume"].fillna(0) * valid_vwap
        work["_vwap_valid_vol"] = work["volume"].fillna(0) * valid_vwap

    # ── integer minutes since UTC epoch (vectorised, resolution-agnostic) ────────
    # Using TimedeltaIndex floor-division avoids the datetime64[ns]/[us]/[s]
    # resolution ambiguity: astype(int64) gives different units per resolution.
    _epoch = pd.Timestamp("1970-01-01")
    _one_min = pd.Timedelta("1min")
    ts_min_s = pd.Series(
        ((work.index - _epoch) // _one_min).astype(np.int64),
        index=work.index,
    )

    # ── session group: given anchors, or calendar day in target timezone ──────
    if session_origin is not None:
        origin = pd.DatetimeIndex(session_origin)
        date_grp_str = pd.Series(origin.strftime("%Y%m%d%H%M"), index=work.index)
        session_start_min = pd.Series(((origin - _epoch) // _one_min).astype(np.int64),
                                      index=work.index)
    else:
        date_grp_str = pd.Series(
            work.index.tz_localize("UTC")
                  .tz_convert(tz_groupby)
                  .strftime("%Y%m%d"),       # "20240108" — lexicographic sort is date sort
            index=work.index,
        )

    # ── session-relative bucket index ─────────────────────────────────────────
    # Origin = first bar's minute of each session (or session_origin) + bar_offset.
    # bar_offset=-2: origin is 2 min before first bar → first bar lands at bucket 0.
    # bar_offset=+2: first two bars get bucket index -1 (partial first bucket).
    label_min = None
    if crypto:
        shifted = ts_min_s - bar_offset
        day, bucket = shifted // 1440, (shifted % 1440) // req_mins
        combined_key = day.astype(str) + "_" + bucket.astype(str)
        label_min = day * 1440 + bucket * req_mins + bar_offset
    else:
        if session_origin is None:
            session_start_min = ts_min_s.groupby(date_grp_str).transform("first")
        offset_from_origin = ts_min_s - session_start_min - bar_offset
        bucket = (offset_from_origin // req_mins).astype(int)
        combined_key = date_grp_str + "_" + bucket.astype(str)   # e.g. "20240108_3"

    # ── aggregation rules ─────────────────────────────────────────────────────
    _RULES = {
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "cnt": "sum", "_vwap_vol": "sum", "_vwap_valid_vol": "sum",
        "contract": "last",
    }
    if crypto:
        _RULES.update({"quote_volume": "sum", "trades": "sum",
                       "taker_buy_volume": "sum", "taker_buy_quote_volume": "sum"})
    rules: dict[str, str] = {}
    for col in work.columns:
        if col in _RULES:
            rules[col] = _RULES[col]
        elif col != "vwap" and work[col].dtype.kind in "fiubc":
            rules[col] = "last"   # unknown numeric columns default to last
    rules["_bar_start"] = "first"     # captures actual first-bar timestamp for label

    work2 = work.reset_index()                # "time" column now present
    work2["_bar_start"] = (work2["time"] if label_min is None
                           else _epoch + pd.to_timedelta(label_min.to_numpy(), unit="min"))
    work2["_key"] = combined_key.values
    agg_cols = {c: r for c, r in rules.items() if c in work2.columns}

    # sort=False: avoid lexicographic sort on string keys (wrong for bucket≥10).
    # Correct temporal order comes from sort_index() on _bar_start below.
    result = work2.groupby("_key", sort=False).agg(agg_cols)

    # ── reconstruct DatetimeIndex ──────────────────────────────────────────────
    result = result.set_index("_bar_start").sort_index()
    result.index = pd.to_datetime(result.index)
    result.index.name = "time"

    # ── finalise vwap ─────────────────────────────────────────────────────────
    if has_vwap:
        result["vwap"] = result["_vwap_vol"] / result["_vwap_valid_vol"].replace(0, np.nan)
    # Always drop internal working columns — defensive if input df had these names
    result = result.drop(columns=["_vwap_vol", "_vwap_valid_vol"], errors="ignore")

    # Defensive: drop rows with NaN close (only possible from bad source data)
    _close_cols = [c for c in ["close"] if c in result.columns]
    return result.dropna(subset=_close_cols) if _close_cols else result


def _compute_cum_factors(factors_df: pd.DataFrame,
                         start_date: str, end_date: str) -> pd.Series:
    """Compute cumulative adjustment factor per trading date (back-adjustment).

    Convention: a factor with ex_date D applies to all bars with date < D.
    On the ex_date itself, the stock already trades at the new price, so
    the factor does NOT apply. This is implemented by shifting each factor's
    position to (ex_date - 1 business day) before backfilling.

    Returns Series indexed by business date; dates >= last event get 1.0.
    """
    dates = pd.bdate_range(start_date, end_date)
    if factors_df.empty:
        return pd.Series(1.0, index=dates, name="cum_factor")
    f = factors_df[factors_df["status"] == "A"].copy()
    if f.empty:
        return pd.Series(1.0, index=dates, name="cum_factor")
    f["ex_date"] = pd.to_datetime(f["ex_date"]).dt.normalize()
    daily_factor = f.groupby("ex_date")["factor"].prod()
    daily_factor = daily_factor.sort_index(ascending=False)
    cum = daily_factor.cumprod()
    # Shift each event to the last business day BEFORE ex_date so the factor
    # applies to dates < ex_date (not on ex_date itself)
    cum.index = cum.index - pd.tseries.offsets.BDay(1)
    result = cum.reindex(dates)
    result = result.bfill().fillna(1.0)
    result.name = "cum_factor"
    return result


_ALPACA_BULK_MARKETS = {None, "equities", "stocks"}


def _can_use_alpaca_bulk(connector, source: str, market, num_symbols: int,
                         min_symbols: int = 20) -> bool:
    return (source == "alpaca"
            and market in _ALPACA_BULK_MARKETS
            and hasattr(connector, "download_bars_multi")
            and num_symbols >= min_symbols)



def _utc_naive(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts if ts.tzinfo is None else ts.tz_convert("UTC").tz_localize(None)

class FlexData:
    def __init__(self, path: Optional[str] = None, *,
                 connector_options: Optional[dict[str, dict]] = None,
                 show_progress: bool = True,
                 allow_legacy_intraday: Optional[bool] = None):
        self.path = Path(path or _DEFAULT_PATH)
        self.path.mkdir(parents=True, exist_ok=True)
        self._store = ParquetStore(self.path)
        self._quality_catalog = QualityCatalog(self.path)
        self._connector_options = connector_options or {}
        self._connectors: dict = {}
        self._live_collectors: dict = {}
        self._adj_diff_checked: set[tuple[str, pd.Timestamp, str]] = set()
        self._show_progress = show_progress
        if allow_legacy_intraday is None:
            allow_legacy_intraday = os.environ.get("FLEXDATA_ALLOW_LEGACY_INTRADAY", "").strip() in ("1", "true", "yes")
        self._allow_legacy_intraday = bool(allow_legacy_intraday)

    def __repr__(self):
        return f"FlexData('{self.path}')"

    @staticmethod
    def _normalize_quality(quality):
        value = "source" if quality is None else str(quality).strip().lower()
        if value not in {"source", "strict"}:
            raise ValueError("quality must be one of: None, 'source', 'strict'")
        return value

    def _apply_strict_quality(self, frame, source, symbols):
        result = self._quality_catalog.apply(frame, source=source, symbols=symbols)
        result.attrs["quality"] = {"mode": "strict", "source": source,
                                   "exception_fingerprint": self._quality_catalog.fingerprint}
        return result

    @staticmethod
    def _is_quality_equity_source(source):
        try:
            return resolve_source_spec(source).provider in {"eodhd", "polygon", "alpaca"}
        except ValueError:
            return False

    def audit_quality(self, symbols=None, *, source=None, peer_source=None,
                      start=None, end=None, timeframe="1d", adjusted=True, market=None):
        """Audit locally stored daily bars without syncing or modifying data."""
        if source is None:
            source = _default_price_source(symbols, market)
        if str(timeframe).lower() != "1d":
            raise ValueError("audit_quality supports daily bars only in v1")
        resolved = self._resolve_source(source, market)
        is_crypto = market in ("crypto", "crypto-spot")
        effective_adjusted = False if is_crypto else bool(adjusted)
        peer_resolved = None
        if peer_source is not None:
            peer_resolved = self._resolve_source(peer_source, None)
            if peer_resolved == resolved:
                raise ValueError("peer source must differ from primary source")
            if (
                is_crypto
                or not self._is_quality_equity_source(resolved)
                or not self._is_quality_equity_source(peer_resolved)
            ):
                peer_resolved = None
        requested = self._store.list_symbols(resolved, "1d", effective_adjusted) if symbols is None else normalize_symbols(symbols)
        if not requested:
            raise ValueError("no symbols available to audit")
        frames, missing, paths = [], [], []
        rows_scanned = peer_matched = peer_unassessed = 0
        for symbol in requested:
            try:
                primary = self._store.read_symbol(resolved, symbol, "1d", effective_adjusted, start, end)
            except FileNotFoundError:
                missing.append(symbol)
                continue
            raw = primary.reset_index()
            rows_scanned += len(raw)
            findings = classify_bars(raw, source=resolved, symbol=symbol, market=market)
            if peer_source is None:
                coverage = {"matched": 0, "not_assessed": 0}
            else:
                peer = None
                if peer_resolved is not None:
                    try:
                        peer = self._store.read_symbol(peer_resolved, symbol, "1d", effective_adjusted, start, end).reset_index()
                    except FileNotFoundError:
                        pass
                findings, coverage = attach_peer_evidence(
                    findings, primary=raw, peer=peer,
                    peer_source=peer_resolved or peer_source,
                    source=resolved, symbol=symbol,
                )
            if peer_source is not None:
                peer_matched += coverage["matched"]
                peer_unassessed += coverage["not_assessed"]
            if not findings.empty:
                frames.append(findings)
            paths.append(self._store._symbol_path(resolved, "1d", effective_adjusted, symbol))
        if rows_scanned == 0:
            raise ValueError("none of the requested symbols are readable")
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FINDING_COLUMNS)
        vintage_rows = [f"{p.relative_to(self.path)}|{p.stat().st_size}|{p.stat().st_mtime_ns}" for p in sorted(paths)]
        result.attrs["manifest"] = {
            "schema_version": 1, "source": resolved, "peer_source": peer_resolved or peer_source,
            "market": market, "timeframe": "1d", "adjusted": effective_adjusted,
            "symbols_requested": len(requested), "symbols_scanned": len(requested) - len(missing),
            "symbols_missing": sorted(missing), "rows_scanned": rows_scanned, "findings": len(result),
            "counts_by_rule": result["rule"].value_counts().sort_index().to_dict(),
            "peer_status_counts": result["peer_status"].value_counts().sort_index().to_dict(),
            "peer_rows_matched": peer_matched, "peer_rows_not_assessed": peer_unassessed,
            "source_vintage_fingerprint": hashlib.sha256("\n".join(vintage_rows).encode()).hexdigest(),
            "exception_fingerprint": self._quality_catalog.fingerprint,
            "created_at": pd.Timestamp.now("UTC").isoformat(),
        }
        return result

    def _get_connector(self, source: str):
        spec, opts = self._connector_kwargs(source)
        try:
            return get_connector(spec.provider, cache=self._connectors, **opts)
        except (ImportError, ValueError) as exc:
            if spec.provider == "yahoo" and (
                    isinstance(exc, ImportError) or str(exc).startswith("Unknown data source:")):
                raise _YahooUnavailable(
                    "Yahoo sync requires the optional Yahoo connector. Run pip install 'photondata[yahoo]'."
                ) from exc
            raise

    def _connector_kwargs(self, source: str) -> tuple[object, dict]:
        spec = resolve_source_spec(source)
        opts = {}
        opts.update(self._connector_options.get(spec.provider, {}))
        opts.update(self._connector_options.get(spec.store_source, {}))
        opts.update(spec.connector_options)
        return spec, opts

    @staticmethod
    def _is_non_us_source(source: str) -> bool:
        try:
            return resolve_source_spec(source).is_non_us
        except ValueError:
            return False

    def _apply_state_updates(self, source: str, updates: list[tuple], *,
                             download_start=None, start_caps: Optional[dict] = None,
                             requested_end=None) -> dict:
        # Merge only these entries under the state lock: writing back a state dict read
        # before the vendor work would erase entries other operations committed meanwhile.
        final_symbols = set()
        if source == "yahoo" and requested_end is not None and updates:
            from photondata.connectors.yahoo import yahoo_contract_month_end

            end_utc = _bound_to_utc_naive(requested_end, local_tz="US/Eastern", is_end=True)
            checked_through = min(end_utc.tz_localize("UTC") + pd.Timedelta(nanoseconds=1),
                                  pd.Timestamp.now("UTC"))
            for symbol in {row[0] for row in updates}:
                month_end = yahoo_contract_month_end(symbol)
                if month_end is not None and checked_through >= _get_yahoo_futures_calendar().closes.asof(month_end):
                    final_symbols.add(symbol)
        if not start_caps and (source != "yahoo" or not updates):
            return self._store.apply_state_updates(source, updates, download_start=download_start)
        start_caps = start_caps or {}

        def merge(state):
            last_updated = str(pd.Timestamp.now("UTC").date())
            for symbol, timeframe, adjusted, start, end in updates:
                adj_key = "adjusted" if adjusted else "raw"
                lanes = state.setdefault(symbol, {}).setdefault(timeframe, {})
                entry = {"last_updated": last_updated, "start": str(start), "end": str(end)}
                cap = start_caps.get((symbol, timeframe, adjusted))
                # Earlier cached bars can survive a cap without covering the gap to the new bars.
                covered_from = (cap["available_start"] if cap else
                                merged_download_start(lanes.get(adj_key, {}), start, download_start))
                if covered_from is not None:
                    entry["download_start"] = covered_from
                if source == "yahoo" and (symbol in final_symbols or lanes.get(adj_key, {}).get("yahoo_final")):
                    entry["yahoo_final"] = True
                lanes[adj_key] = entry

        return self._store.mutate_state(source, merge)

    # ── market → source mapping ───────────────────────────────────────
    _FUTURES_SOURCE = "databento/futures"
    _EQUITIES_DATABENTO_SOURCE = "databento/equities"
    _CRYPTO_SOURCE = "binance/crypto"
    _CRYPTO_SPOT_SOURCE = "binance-spot/crypto"

    @staticmethod
    def _resolve_source(source: str, market: Optional[str]) -> str:
        if market == "futures":
            return FlexData._FUTURES_SOURCE
        if market == "equities" and source == "databento":
            return FlexData._EQUITIES_DATABENTO_SOURCE
        if market == "crypto":
            return FlexData._CRYPTO_SOURCE
        if market == "crypto-spot":
            return FlexData._CRYPTO_SPOT_SOURCE
        return resolve_source_spec(source).store_source

    # ── AUTO-SYNC ──────────────────────────────────────────────────────

    def _has_api_credentials(self, source: str, market: Optional[str]) -> bool:
        """Check whether the source supports anonymous sync or has API credentials."""
        if market in ("crypto", "crypto-spot"):
            return True  # Binance Vision is public
        conn_source = ("databento" if market == "futures" or
                       (source == "databento" and market == "equities")
                       else self._resolve_source(source, market))
        try:
            c = self._get_connector(conn_source)
            return (getattr(type(c), "supports_anonymous_sync", False) is True
                    or bool(getattr(c, "api_key", None)))
        except _YahooUnavailable:
            raise
        except Exception:
            return False

    def _ensure_data(self, symbols, *, start, end, timeframe,
                     source, market, force, source_opts=None,
                     require: bool = False, capped: Optional[dict] = None,
                     adjusted: Optional[bool] = None):
        """Check local state and download/update only what's needed.

        `capped` (optional sink) receives {symbol: cap record} for vendor-clamped requests.
        `adjusted` (optional) is the daily variant the caller reads; a symbol without it is downloaded.
        """
        if not self._has_api_credentials(source, market):
            if require:
                raise SyncUnavailable(
                    f"Required sync is unavailable for {market or source}"
                )
            log.warning(
                "No API credentials for %s. Using local data only. "
                "Set the appropriate API key to enable auto-sync.",
                market or source,
            )
            return
        if isinstance(symbols, str):
            symbols = [symbols]
        clean_syms, _ = self._parse_entity_symbols(symbols)
        syms = normalize_symbols(clean_syms)
        if not syms:
            return _sync_outcome([], {}) if require else None
        resolved = self._resolve_source(source, market)
        is_crypto = market in ("crypto", "crypto-spot")
        is_futures = market == "futures"
        state = self._store.read_state(resolved)
        if not state:
            tf_check = "1m" if is_futures else timeframe
            is_daily = is_daily_timeframe(tf_check)
            if is_crypto or is_futures or not is_daily:
                adj_flags = [False]
            else:
                adj_flags = [True, False]
            any_on_disk = any(
                self._store._symbol_path(resolved, tf_check, adj, sym).exists()
                for sym in syms for adj in adj_flags
            )
            if any_on_disk:
                state = self._store.rebuild_state(resolved)
                self._store.write_state(resolved, state)
        # Default download start for missing symbols
        if start is not None:
            dl_start = start
        elif is_crypto:
            from photondata.crypto import DEFAULT_CRYPTO_START
            dl_start = DEFAULT_CRYPTO_START
        elif is_futures:
            dl_start = "2015-01-01"
        else:
            dl_start = _DEFAULT_START
        # Staleness threshold
        if is_crypto:
            from datetime import datetime as _dt, timezone as _tz
            stale_thresh = (pd.Timestamp(_dt.now(_tz.utc).date())
                            - pd.Timedelta("1D"))
        else:
            stale_thresh = (pd.Timestamp.now("US/Eastern").normalize()
                            - pd.Timedelta("1D")).tz_localize(None)
        lookup_tf = "1m" if is_futures else timeframe
        entry_is_daily = is_daily_timeframe(lookup_tf)
        yahoo_kinds = _yahoo_symbol_kinds(resolved, syms)
        has_yahoo_futures = any(kind in _YAHOO_FUTURE_KINDS for kind in yahoo_kinds.values())
        yahoo_futures_close = (_last_closed_yahoo_futures_session()
                               if entry_is_daily and has_yahoo_futures
                               else None)
        session_tz = "UTC" if is_crypto else "US/Eastern"
        parsed_end = None
        parsed_end_local_ts = None
        requested_end_date = None
        if end is not None:
            if entry_is_daily:
                parsed_end = requested_end_date = _tz_naive_date(parse_date(end))
            else:
                ts = pd.Timestamp(parse_date(end) or end)
                if ts.tzinfo is None:
                    ts = ts.tz_localize(session_tz)
                else:
                    ts = ts.tz_convert(session_tz)
                parsed_end_local_ts = ts.tz_localize(None)
                parsed_end = pd.Timestamp(ts.date())
        now_local = pd.Timestamp.now(session_tz)
        now_local_naive = now_local.tz_localize(None)
        yahoo_intraday_target = (_yahoo_futures_intraday_target(now_local, end, lookup_tf)
                                 if not entry_is_daily and has_yahoo_futures else None)
        if (not is_crypto
                and not self._is_non_us_source(resolved)):
            # Do not chase weekend/holiday dates with completed-session data.
            from photondata.sessions import is_us_equity_trading_day, last_closed_us_equity_session
            last_closed = last_closed_us_equity_session()
            stale_thresh = min(stale_thresh, last_closed)
            if entry_is_daily and parsed_end is not None:
                parsed_end = min(parsed_end, last_closed)
            elif parsed_end_local_ts is not None:
                # Cap only the sync target, leaving the caller's read bounds intact.
                sync_end = parsed_end_local_ts
                if _is_date_only_bound(end):
                    sync_end += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
                live_end = sync_end >= now_local_naive
                sync_end = min(sync_end, now_local_naive)
                if live_end and _intraday_same_day_freshness_active(sync_end, market):
                    # An explicit end at "now" needs the latest completed bar, never the forming one.
                    parsed_end_local_ts = _latest_completed_bar_start_local(sync_end, lookup_tf)
                elif (not is_us_equity_trading_day(sync_end)
                      and not (is_futures and _intraday_same_day_freshness_active(sync_end, market))):
                    parsed_end = last_closed_us_equity_session(now=sync_end)
                    parsed_end_local_ts = None

        intraday_same_day_cutoff = None
        if not entry_is_daily and _intraday_same_day_freshness_active(now_local_naive, market):
            intraday_same_day_cutoff = _intraday_freshness_cutoff_local(now_local_naive, lookup_tf)

        def _session_date(local_time):
            date = local_time.normalize()
            # Freshness follows the 18:00 ET Globex rollover, not the RTH close.
            if is_futures and local_time.hour >= 18:
                date += pd.offsets.BDay(1)
            return date

        def _sym_end_session_date(end_value) -> Optional[pd.Timestamp]:
            ts = parse_date(end_value)
            if ts is None:
                return None
            if entry_is_daily:
                return _tz_naive_date(ts)
            try:
                t = pd.Timestamp(ts)
                t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
                t = t.tz_convert(session_tz).tz_localize(None)
                return _session_date(t)
            except Exception:
                return None

        def _sym_end_local_ts(end_value) -> Optional[pd.Timestamp]:
            ts = parse_date(end_value)
            if ts is None:
                return None
            try:
                t = pd.Timestamp(ts)
                t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
                return t.tz_convert(session_tz).tz_localize(None)
            except Exception:
                return None
        # Categorize symbols
        to_download, to_update, up_to_date = [], [], []
        prefix_backfill: list[str] = []   # required crypto: stored history starts after the requested start
        # Recorded futures gaps (UTC day ranges) inside the requested window force a download, which retries them.
        gap_from = pd.Timestamp(parse_date(start)).date() if start is not None else None
        gap_to = pd.Timestamp(parse_date(end)).date() if end is not None else None

        def _gap_in_window(sym) -> bool:
            return any((gap_to is None or pd.Timestamp(a).date() <= gap_to)
                       and (gap_from is None or pd.Timestamp(b).date() >= gap_from)
                       and _futures_range_has_session(a, b)
                       for a, b in state.get(sym, {}).get("missing_ranges", []))

        for sym in syms:
            yahoo_kind = yahoo_kinds.get(sym, "equity")
            yahoo_future = yahoo_kind in _YAHOO_FUTURE_KINDS
            if force or (is_futures and _gap_in_window(sym)):
                to_download.append(sym)
                continue
            if (require and not entry_is_daily) or yahoo_kind != "equity":
                entry = state.get(sym, {}).get(lookup_tf, {}).get("raw")
                if not entry or not entry.get("end"):
                    entry = None
            else:
                entry = _best_state_entry(state, sym, timeframe, is_futures)
                if entry is not None and adjusted is not None and entry_is_daily and not is_crypto:
                    # The other variant's state does not cover a read of this one.
                    variant = state[sym][lookup_tf].get("adjusted" if adjusted else "raw") or {}
                    if (not variant.get("end")
                            or not os.path.exists(self._store._symbol_path(resolved, lookup_tf, adjusted, sym))):
                        entry = None
            if entry is None:
                to_download.append(sym)
                continue
            if start is not None:
                existing_dl_start = entry.get(
                    "download_start", entry.get("start", ""))
                if existing_dl_start:
                    s1 = _to_local_tz_naive(parse_date(start), local_tz=session_tz)
                    s2 = _to_local_tz_naive(parse_date(existing_dl_start), local_tz=session_tz)
                    if s1 is not None and s2 is not None and s1 < s2:
                        to_download.append(sym)
                        if require and is_crypto:
                            prefix_backfill.append(sym)
                        continue
            sym_end = _sym_end_session_date(entry["end"])
            if sym_end is None:
                to_download.append(sym)
                continue
            if yahoo_future:
                if yahoo_kind == "future" and _yahoo_contract_is_final(sym, entry, now_local):
                    covered_start = entry.get("download_start") or entry.get("start")
                    if entry_is_daily:
                        after_last = start is not None and _tz_naive_date(parse_date(start)) > sym_end
                        before_first = requested_end_date is not None and covered_start and (
                            requested_end_date < _tz_naive_date(parse_date(covered_start))
                        )
                    else:
                        after_last = start is not None and (
                            _bound_to_utc_naive(start, local_tz=session_tz, is_end=False) > pd.Timestamp(entry["end"])
                        )
                        before_first = end is not None and covered_start and (
                            _bound_to_utc_naive(end, local_tz=session_tz, is_end=True) <
                            _bound_to_utc_naive(covered_start, local_tz=(
                                session_tz if entry.get("download_start") else "UTC"), is_end=False)
                        )
                    (to_download if after_last or before_first else up_to_date).append(sym)
                elif entry_is_daily:
                    target = yahoo_futures_close
                    if requested_end_date is not None:
                        target = _get_yahoo_futures_calendar().sessions.asof(min(requested_end_date, target))
                    (to_update if sym_end < target else up_to_date).append(sym)
                else:
                    behind = yahoo_intraday_target is not None and pd.Timestamp(entry["end"]) < yahoo_intraday_target
                    (to_update if behind else up_to_date).append(sym)
                continue
            sym_end_local_ts = _sym_end_local_ts(entry["end"]) if not entry_is_daily else None
            if parsed_end_local_ts is not None:
                if sym_end_local_ts is None:
                    to_download.append(sym)
                    continue
                (to_update if sym_end_local_ts < parsed_end_local_ts
                 else up_to_date).append(sym)
            elif parsed_end is not None:
                (to_update if sym_end < parsed_end
                 else up_to_date).append(sym)
            elif (not entry_is_daily
                  and intraday_same_day_cutoff is not None
                  and (is_futures or sym_end == _session_date(now_local_naive))
                  and sym_end_local_ts is not None):
                (to_update if sym_end_local_ts < intraday_same_day_cutoff
                 else up_to_date).append(sym)
            else:
                # A completed session needs that day's own bars; a Globex evening bar starts the next session.
                stale_end = (pd.Timestamp(sym_end_local_ts.date())
                             if is_futures and sym_end_local_ts is not None else sym_end)
                (to_update if stale_end < stale_thresh
                 else up_to_date).append(sym)
        failure_reasons: dict[str, str] = {}

        def _record_failures(result: Optional[dict], default_reason: str):
            result = result or {}
            reasons = result.get("failure_reasons") or {}
            for symbol in result.get("failed_symbols") or []:
                failure_reasons[symbol] = reasons.get(symbol, default_reason)

        # Log summary
        if not to_download and not to_update:
            if up_to_date:
                log.debug("All %d symbols up-to-date", len(up_to_date))
        else:
            parts = []
            if up_to_date:
                parts.append(f"{len(up_to_date)} up-to-date")
            if to_download:
                parts.append(f"{len(to_download)} to download")
            if to_update:
                parts.append(f"{len(to_update)} to update")
            log.info("Data sync: %s", ", ".join(parts))
            # Download missing
            if to_download:
                download_kwargs = dict(
                    start=dl_start, end=end, timeframe=timeframe,
                    source=source, market=market, source_opts=source_opts,
                )
                if require:
                    download_kwargs["detailed"] = True
                # The crypto resume clamp would skip a missing prefix, so fetch those from the start.
                # Binance Vision takes calendar dates, so the bounds go in as UTC naive.
                prefix_extra = {"resume": False,
                                "start": _to_local_tz_naive(parse_date(dl_start), local_tz="UTC"),
                                "end": _to_local_tz_naive(parse_date(end), local_tz="UTC")}
                for batch, extra in (([s for s in to_download if s not in prefix_backfill], {}),
                                     (prefix_backfill, prefix_extra)):
                    if not batch:
                        continue
                    download_result = self.download(batch, **{**download_kwargs, **extra})
                    if capped is not None:
                        capped.update((download_result or {}).get("capped") or {})
                    if require:
                        _record_failures(download_result, "Download failed")
            # Update stale
            if to_update:
                if is_futures:
                    update_result = self.update_futures(to_update)
                elif is_crypto:
                    mt = "spot" if market == "crypto-spot" else "um"
                    update_result = self.update_crypto(
                        to_update, timeframe=timeframe, market_type=mt)
                elif resolved == self._EQUITIES_DATABENTO_SOURCE:
                    update_result = self._update_equities_databento(
                        to_update, self._store.read_state(resolved), timeframe, 8, source_opts)
                else:
                    update_kwargs = dict(timeframe=timeframe, source=resolved)
                    if require:
                        update_kwargs["detailed"] = True
                    update_result = self.update(to_update, **update_kwargs)
                if capped is not None:
                    capped.update((update_result or {}).get("capped") or {})
                if require:
                    _record_failures(update_result, "Update failed")
        if require and is_crypto and prefix_backfill:
            # A backfilled prefix must have served rows inside the requested window, not just any stored rows.
            lo = _bound_to_utc_naive(start, local_tz="UTC", is_end=False)
            hi = _bound_to_utc_naive(end, local_tz="UTC", is_end=True)
            for sym in prefix_backfill:
                if sym in failure_reasons:
                    continue
                try:
                    got = self._store.read_symbol(resolved, sym, timeframe, False, lo, hi, ["close"])
                except FileNotFoundError:
                    got = pd.DataFrame()
                except Exception as exc:   # one unreadable file fails its own symbol, not the batch
                    failure_reasons[sym] = f"Local read failed: {type(exc).__name__}: {exc}"
                    continue
                if got.empty:
                    failure_reasons[sym] = "No data in the requested window"
        # Auto-refresh adjusted daily data if stale (once per day)
        refresh_symbols = [sym for sym in syms if yahoo_kinds.get(sym, "equity") == "equity"]
        if (not is_futures and not is_crypto
                and is_daily_timeframe(timeframe)
                and refresh_symbols and self._adj_refresh_needed(resolved, refresh_symbols)):
            try:
                refresh_results = self.refresh_adjusted(
                    sources=resolved, symbols=refresh_symbols
                )
                if require:
                    refresh_result = (refresh_results or {}).get(resolved, {})
                    _record_failures(refresh_result, "Adjusted refresh failed")
            except Exception as exc:
                log.warning("Auto adj-refresh failed for %s: %s", resolved, exc)
                if require:
                    reason = _failure_reason(exc)
                    for symbol in refresh_symbols:
                        failure_reasons[symbol] = reason
        return _sync_outcome(syms, failure_reasons) if require else None

    # ── GET ───────────────────────────────────────────────────────────

    @staticmethod
    def _should_join_alpaca_auctions(source: str, market: Optional[str], timeframe: str,
                                     get_true: bool, swap: bool) -> bool:
        """Validate the opt-in Alpaca auction request without touching the default path.

        The feature is supported only for Alpaca equities daily bars. Callers use the
        boolean return value to keep the rest of `get()` unchanged when auctions are off.
        """
        if not get_true and not swap:
            return False
        resolved_source = FlexData._resolve_source(source, market)
        if resolved_source != "alpaca":
            raise ValueError("True auction open/close prices are supported only for source='alpaca'.")
        if market in ("crypto", "crypto-spot", "futures"):
            raise ValueError("True auction open/close prices are supported only for Alpaca equities daily data.")
        if market not in (None, "equities", "stocks"):
            raise ValueError("True auction open/close prices are supported only for Alpaca equities daily data.")
        if str(timeframe).lower() != "1d":
            raise ValueError("True auction open/close prices are supported only for timeframe='1d'.")
        return True

    @staticmethod
    def _auction_symbol_bounds_from_frame(df: pd.DataFrame, syms: list[str]) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
        """Compute per-symbol daily bounds from the already-filtered bar frame.

        This keeps auction backfill aligned to the effective rows the bar path will actually
        return after entity/reuse filtering and realtime merge.
        """
        if df.empty:
            return {}
        if isinstance(df.index, pd.MultiIndex):
            work = pd.DataFrame(
                {
                    "time": pd.DatetimeIndex(pd.to_datetime(df.index.get_level_values("time"))).normalize(),
                    "symbol": df.index.get_level_values("symbol").astype(str).str.upper(),
                }
            )
            grouped = work.groupby("symbol", sort=True)["time"]
            return {
                str(symbol).upper(): (pd.Timestamp(times.min()).normalize(), pd.Timestamp(times.max()).normalize())
                for symbol, times in grouped
            }
        time_index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
        return {
            syms[0]: (pd.Timestamp(time_index.min()).normalize(), pd.Timestamp(time_index.max()).normalize())
        }

    def _ensure_alpaca_auction_data(self, df: pd.DataFrame, syms: list[str], *,
                                    source: str, connector, source_opts: dict) -> dict:
        """Best-effort auction cache backfill for the effective rows being returned.

        The helper is intentionally conservative:
        - it does nothing when the base bar frame is empty
        - it never blocks normal bar reads on auction fetch failure
        - it only advances auction coverage for symbols whose request succeeded
        """
        if df.empty:
            return {}
        if not self._has_api_credentials(source, None):
            log.warning(
                "No API credentials for alpaca auctions. Using local auction cache only. "
                "Set Alpaca credentials to enable auction auto-sync."
            )
            return {}

        from photondata.connectors.alpaca_auctions import (
            apply_auction_state_updates,
            get_auction_symbol_time_bounds,
            read_auction_state,
            upsert_auction_symbol,
        )

        bounds = self._auction_symbol_bounds_from_frame(df, syms)
        if not bounds:
            return {}
        auction_state = read_auction_state(self._store, source)
        fetch_groups: dict[tuple[pd.Timestamp, pd.Timestamp], list[str]] = {}
        complete_from: dict[str, pd.Timestamp] = {}
        for symbol, (symbol_start, symbol_end) in bounds.items():
            entry = auction_state.get(symbol, {}) if isinstance(auction_state, dict) else {}
            _, file_end = get_auction_symbol_time_bounds(self._store, symbol, source)
            first, last = (pd.Timestamp(entry[key]) if file_end is not None and entry.get(key) else None
                           for key in ("complete_from", "complete_through"))
            if first is None or last is None or symbol_start > last + pd.Timedelta(days=90):   # one request's span
                first = fetch_start = symbol_start   # nothing to join: only the days asked for, also on a live read
            elif symbol_start < first:
                first = fetch_start = symbol_start   # older days: ask up to the stored stretch's end, one stretch again
                symbol_end = max(symbol_end, last)
            else:
                fetch_start = last + pd.Timedelta(days=1)
            complete_from[symbol] = first
            if fetch_start <= symbol_end:
                fetch_groups.setdefault((fetch_start, symbol_end), []).append(symbol)

        for (group_start, group_end), group_symbols in sorted(fetch_groups.items(), key=lambda item: (item[0][0], item[0][1], len(item[1]))):
            try:
                result = connector.download_primary_auction_daily(
                    group_symbols,
                    group_start,
                    group_end,
                    asof=group_end,
                    source_opts=source_opts,
                )
            except Exception as exc:
                log.warning(
                    "Alpaca auction backfill failed for %d symbols (%s..%s): %s",
                    len(group_symbols),
                    group_start.date(),
                    group_end.date(),
                    exc,
                )
                continue
            daily_rows = result.get("daily", pd.DataFrame())
            if not daily_rows.empty:
                daily_rows = daily_rows.copy()
                daily_rows["symbol"] = daily_rows["symbol"].astype(str).str.upper()
                for symbol in daily_rows["symbol"].unique():
                    upsert_auction_symbol(self._store, symbol, daily_rows[daily_rows["symbol"] == symbol], source)
            coverage_updates = result.get("coverage_updates") or {}
            processed_symbols = set(result.get("processed_symbols") or [])
            if processed_symbols:
                apply_auction_state_updates(
                    self._store,
                    {symbol: coverage_updates.get(symbol) for symbol in processed_symbols},
                    source,
                    complete_from=complete_from,
                )
        return fetch_groups

    def _join_alpaca_auctions(self, source: str, df: pd.DataFrame, syms: list[str],
                               start, end, adjusted: bool, source_opts: dict, *,
                               requested_columns: Optional[list[str]],
                               swap_enabled: bool,
                               realtime_requested: bool,
                               connector) -> pd.DataFrame:
        """Read local auction cache, optionally adjust it, then left-join onto bars.

        Important behavior:
        - joins never create new rows
        - current-day adjusted realtime rows are intentionally excluded from auction
          adjustment/validation to avoid mixing adjusted auction values into a raw snapshot row
        - final projection uses the caller's requested schema, not the widened internal read set
        """
        if df.empty:
            return df

        from photondata.connectors.alpaca_auctions import (
            AUCTION_CORE_COLUMNS,
            AUCTION_STORAGE_COLUMNS,
            apply_auction_adjustment,
            build_adjustment_ratio,
            join_auction_daily,
            read_auction_symbol,
            read_auction_symbols,
            summarize_auction_validation,
        )

        bounds = self._auction_symbol_bounds_from_frame(df, syms)
        if not bounds:
            return df
        read_start = min(bound[0] for bound in bounds.values())
        read_end = max(bound[1] for bound in bounds.values())

        if isinstance(df.index, pd.MultiIndex):
            auction_df = read_auction_symbols(self._store, syms, read_start, read_end, source=source)
        else:
            auction_df = read_auction_symbol(self._store, syms[0], read_start, read_end, source=source)

        suppressed_index = pd.Index([])
        if adjusted:
            try:
                if isinstance(df.index, pd.MultiIndex):
                    raw_close_df = self._store.read_symbols(source, syms, "1d", False, read_start, read_end, ["close"])
                    raw_close = raw_close_df["close"] if not raw_close_df.empty else pd.Series(dtype=float)
                else:
                    raw_close_df = self._store.read_symbol(source, syms[0], "1d", False, read_start, read_end, ["close"])
                    raw_close = raw_close_df["close"] if not raw_close_df.empty else pd.Series(dtype=float)
            except FileNotFoundError:
                raw_close = pd.Series(dtype=float)
            ratio = build_adjustment_ratio(df["close"], raw_close)
            if realtime_requested:
                today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
                if isinstance(df.index, pd.MultiIndex):
                    trade_dates = pd.DatetimeIndex(pd.to_datetime(df.index.get_level_values("time"))).normalize()
                    suppressed_index = df.index[trade_dates == today]
                else:
                    trade_dates = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
                    suppressed_index = df.index[trade_dates == today]
            auction_df = apply_auction_adjustment(auction_df, ratio, disabled_index=suppressed_index)

        if getattr(connector, "feed", None) not in (None, "", "sip"):
            log.warning(
                "Alpaca auctions use SIP; validation is comparing against %s bars/snapshots.",
                str(connector.feed).upper(),
            )

        include_diagnostics = bool(source_opts.get("auction_include_diagnostics", False))
        strict = bool(source_opts.get("auction_strict", False))
        joined = join_auction_daily(
            df,
            auction_df,
            requested_columns=requested_columns,
            swap_enabled=swap_enabled,
            strict=strict,
            include_diagnostics=True,
        )

        summary_frame = joined.drop(index=suppressed_index, errors="ignore") if len(suppressed_index) else joined
        summary = summarize_auction_validation(
            summary_frame,
            warn_threshold=float(source_opts.get("auction_diff_warn_threshold", 0.01)),
            suppress_same_day_missing_close_until_final=bool(source_opts.get("auction_warn_same_day_missing_after_close_only", True)),
        )
        if any(summary[key] for key in ("missing_open", "missing_close", "warn_open", "warn_close")):
            log.warning(
                "Alpaca auctions: missing_open=%d missing_close=%d warn_open=%d warn_close=%d max_abs_diff_bps=%.2f examples=%s",
                summary["missing_open"],
                summary["missing_close"],
                summary["warn_open"],
                summary["warn_close"],
                summary["max_abs_diff_bps"],
                summary["examples"],
            )

        auction_metadata_columns = [
            column for column in AUCTION_STORAGE_COLUMNS
            if column not in AUCTION_CORE_COLUMNS and column not in {"time", "symbol"}
        ]
        diagnostic_columns = ["open_auction_diff_bps", "close_auction_diff_bps", "missing_adjustment_ratio"]
        if requested_columns is None:
            if not include_diagnostics:
                joined = joined.drop(columns=auction_metadata_columns + diagnostic_columns, errors="ignore")
        else:
            keep = [column for column in requested_columns if column in joined.columns]
            joined = joined[keep]
        return joined

    def _resolve_agg_tf(self, timeframe: str, resolved_source: str,
                        market: Optional[str], auto_aggregate: bool) -> tuple[str, bool]:
        """Determine (source_tf, needs_aggregate) before any data I/O.

        source_tf:       the TF to actually read/download from the store.
        needs_aggregate: True when _aggregate_intraday_df must run after reading.

        Rules:
        - Daily TF or auto_aggregate=False → direct read, no aggregation.
        - Yahoo always uses the requested native timeframe.
        - Futures: always aggregate from "1m" for any non-native intraday TF.
        - Equities/crypto: check list_timeframes; if requested TF is stored → direct read;
          otherwise find the coarsest divisor stored → aggregate; else fall through to
          native download.

        Gotcha: avail_intraday is computed lazily (only for equities/crypto), never for
        futures — futures always use "1m" regardless of what's stored.
        """
        if is_daily_timeframe(timeframe) or not auto_aggregate or resolved_source == "yahoo":
            return timeframe, False
        if market == "futures":
            if timeframe in ("1m", "1d"):
                return timeframe, False
            return "1m", True   # futures always aggregate from 1m
        # equities / crypto
        avail_intraday = [tf for tf in self._store.list_timeframes(resolved_source)
                          if not is_daily_timeframe(tf)]
        if timeframe in avail_intraday:
            return timeframe, False   # native TF stored → direct read
        best = find_best_source_tf(timeframe, avail_intraday)
        return (best if best else timeframe), (best is not None)

    @staticmethod
    def _ranked_chunk_windows(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Split a finite historical window into inclusive yearly chunks."""
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        if end_ts < start_ts:
            return []
        chunks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for year in range(start_ts.year, end_ts.year + 1):
            chunk_start = max(start_ts, pd.Timestamp(year=year, month=1, day=1))
            chunk_end = min(end_ts, pd.Timestamp(year=year, month=12, day=31))
            chunks.append((chunk_start, chunk_end))
        return chunks

    def _ranked_selector_sync_symbols(self, source: str, *, timeframe: str, adjusted: bool) -> list[str]:
        """Return the currently local selector universe eligible for ranked auto-sync.

        Ranked membership stays local-first in v1. When sync is enabled we refresh the
        currently known selector symbols before recomputing membership, but we do not try
        to discover a remote-wide universe implicitly from a ranked read request.
        """
        state = self._store.read_state(source)
        symbols = set(state)
        symbols.update(self._store.list_symbols(source, timeframe, adjusted))
        symbols = exclude_sync_conflict_artifacts(
            symbols, context=f"ranked selector sync for {source}",
        )
        return sorted({str(symbol).upper() for symbol in symbols if str(symbol).strip()})

    @staticmethod
    def _requested_columns_list(columns) -> Optional[list[str]]:
        if columns is None:
            return None
        return [columns] if isinstance(columns, str) else list(columns)

    @staticmethod
    def _ranked_cache_auction_columns(df: pd.DataFrame) -> list[str]:
        return [
            column for column in df.columns
            if str(column).startswith(("open_auction", "close_auction"))
            or str(column) in {"missing_adjustment_ratio", "open_auction_diff_bps", "close_auction_diff_bps"}
        ]

    def _apply_ranked_membership_pairs(self, df: pd.DataFrame, pairs_df: pd.DataFrame, *,
                                       membership_column: str = INTERNAL_RANKED_MEMBERSHIP_COLUMN) -> pd.DataFrame:
        """Map ranked `(date, symbol)` pairs onto a stacked output panel."""
        out = df.copy()
        if membership_column in out.columns:
            out = out.drop(columns=[membership_column])
        if out.empty:
            out[membership_column] = pd.Series(dtype=bool)
            return out
        t = pd.to_datetime(out.index.get_level_values("time"))
        row_dates = pd.DatetimeIndex(t).normalize()
        if pairs_df.empty:
            out[membership_column] = False
            return out
        tmp = pairs_df.copy()
        tmp["date"] = pd.to_datetime(tmp["time"]).dt.normalize()
        tmp["symbol"] = tmp["symbol"].astype(str).str.upper()
        mem_pairs = pd.MultiIndex.from_frame(tmp[["date", "symbol"]], names=["date", "symbol"])
        if len(mem_pairs) == 0:
            out[membership_column] = False
            return out
        mem_dates = pd.DatetimeIndex(mem_pairs.get_level_values("date")).unique().sort_values()
        if mem_dates.empty:
            out[membership_column] = False
            return out
        min_d, max_d = mem_dates.min(), mem_dates.max()
        mapped_dates = row_dates
        try:
            today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        except Exception:
            today = pd.Timestamp.now("UTC").normalize().tz_localize(None)
        if row_dates.max() >= today and max_d < today:
            mapped_dates = row_dates.where(row_dates <= max_d, max_d)
        mapped_dates = mapped_dates.where(mapped_dates >= min_d, pd.NaT)
        # DatetimeIndex.where keeps a stale freq, which breaks factorizing
        # the (now repeated or NaT) dates below; rebuild without freq.
        mapped_dates = pd.DatetimeIndex(mapped_dates.to_numpy())
        keys = pd.MultiIndex.from_arrays(
            [mapped_dates, out.index.get_level_values("symbol").astype(str).str.upper()],
            names=["date", "symbol"],
        )
        out[membership_column] = keys.isin(mem_pairs)
        return out

    def _finalize_ranked_output(self, df: pd.DataFrame, *, membership: Optional[str],
                                membership_column: str, columns, stack: bool) -> pd.DataFrame:
        """Apply presentation controls to a stacked ranked panel with internal membership."""
        work = df.copy()
        internal_present = INTERNAL_RANKED_MEMBERSHIP_COLUMN in work.columns
        if membership in ("column", "filter"):
            if membership_column in work.columns:
                raise ValueError(f"membership_column {membership_column!r} already exists in data")
            if internal_present:
                work[membership_column] = work[INTERNAL_RANKED_MEMBERSHIP_COLUMN].astype(bool)
            else:
                work[membership_column] = False
            if membership == "filter":
                work = work[work[membership_column]].copy()
        work = work.drop(columns=[INTERNAL_RANKED_MEMBERSHIP_COLUMN], errors="ignore")

        requested = self._requested_columns_list(columns)
        if requested is not None:
            if membership in ("column", "filter"):
                keep = list(dict.fromkeys([c for c in requested if c in work.columns] + [membership_column]))
            else:
                keep = [c for c in requested if c in work.columns]
            work = work[keep]

        if not stack:
            if work.empty:
                return pd.DataFrame()
            return self._to_wide(work, requested)
        return work

    def _ranked_output_contract(self, *, source: str, market: Optional[str], timeframe: str,
                                adjusted: bool, session: str, entity: str,
                                bar_offset: int, auto_aggregate: bool,
                                get_true_open_close_auction_prices: bool,
                                swap_open_close_with_true_auction_prices: bool,
                                source_opts: dict) -> dict:
        """Normalize output-affecting request semantics for ranked cache identity."""
        resolved_source = self._resolve_source(source, market)
        source_tf, needs_aggregate = self._resolve_agg_tf(timeframe, resolved_source, market, auto_aggregate)
        return {
            "source": resolved_source,
            "market": market,
            "timeframe": timeframe,
            "adjusted": bool(adjusted),
            "session": session,
            "entity": entity,
            "bar_offset": int(bar_offset),
            "auto_aggregate": bool(auto_aggregate),
            "source_tf": source_tf,
            "needs_aggregate": bool(needs_aggregate),
            "get_true_open_close_auction_prices": bool(get_true_open_close_auction_prices),
            "swap_open_close_with_true_auction_prices": bool(swap_open_close_with_true_auction_prices),
            "source_opts": cache_relevant_source_opts(source_opts),
        }

    def _ranked_state_entries_summary(self, source: str, *, timeframe: str, adjusted: bool,
                                      symbols: Optional[list[str]] = None) -> list[dict]:
        state = self._store.read_state(source)
        adj_key = "adjusted" if adjusted else "raw"
        if symbols is None:
            symbol_iter = sorted(exclude_sync_conflict_artifacts(
                set(state).union(self._store.list_symbols(source, timeframe, adjusted)),
                context=f"ranked dependency state for {source}",
            ))
        else:
            symbol_iter = sorted({str(symbol).upper() for symbol in symbols})
        entries = []
        for symbol in symbol_iter:
            entry = state.get(symbol, {}).get(timeframe, {}).get(adj_key)
            path = self._store._symbol_path(source, timeframe, adjusted, symbol)
            file_summary = None
            if path.exists():
                min_time, max_time = self._store.get_symbol_time_bounds(source, symbol, timeframe, adjusted)
                file_summary = {
                    "start": str(min_time) if min_time is not None else None,
                    "end": str(max_time) if max_time is not None else None,
                    "mtime": pd.Timestamp.fromtimestamp(path.stat().st_mtime).isoformat(),
                }
            if entry is None:
                if file_summary is not None:
                    entries.append({
                        "symbol": symbol,
                        "entry": {
                            "state": None,
                            "file": file_summary,
                        },
                    })
                else:
                    entries.append({"symbol": symbol, "entry": None})
            else:
                entries.append({
                    "symbol": symbol,
                    "entry": {
                        "state": {
                            "start": entry.get("start"),
                            "end": entry.get("end"),
                            "last_updated": entry.get("last_updated"),
                            "download_start": entry.get("download_start"),
                        },
                        "file": file_summary,
                    },
                })
        return entries

    def _ranked_dependency_snapshot(self, *, selector_source: str, rank_tf: str, rank_adj: bool,
                                    output_contract: dict, symbols_union: list[str],
                                    join_alpaca_auctions: bool) -> dict:
        snapshot = {
            "selector_input": {
                "source": selector_source,
                "meta": self._store.read_meta(selector_source),
                "state": self._ranked_state_entries_summary(selector_source, timeframe=rank_tf, adjusted=rank_adj),
            },
            "output": {
                "contract": output_contract,
                "meta": self._store.read_meta(output_contract["source"]),
                "state": [],
            },
        }
        output_dependencies: list[tuple[str, bool]] = []
        if is_daily_timeframe(output_contract["timeframe"]):
            output_dependencies.append((output_contract["source_tf"], bool(output_contract["adjusted"])))
        else:
            output_dependencies.append((output_contract["source_tf"], False))
            if bool(output_contract["adjusted"]):
                output_dependencies.extend([("1d", False), ("1d", True)])
            if (
                output_contract["source_opts"].get("enhanced")
                and output_contract["source"] == self._EQUITIES_DATABENTO_SOURCE
            ):
                output_dependencies.append(("1m_bbo", False))
        seen_deps = set()
        for timeframe, adjusted in output_dependencies:
            dep_key = (timeframe, adjusted)
            if dep_key in seen_deps:
                continue
            seen_deps.add(dep_key)
            snapshot["output"]["state"].append({
                "timeframe": timeframe,
                "adjusted": bool(adjusted),
                "entries": self._ranked_state_entries_summary(
                    output_contract["source"],
                    timeframe=timeframe,
                    adjusted=bool(adjusted),
                    symbols=symbols_union,
                ),
            })
        if join_alpaca_auctions:
            from photondata.connectors.alpaca_auctions import read_auction_state

            auction_state = read_auction_state(self._store, output_contract["source"])
            snapshot["auctions"] = {
                "source": output_contract["source"],
                "state": [
                    {
                        "symbol": symbol,
                        "entry": auction_state.get(symbol),
                        "file": self._ranked_auction_file_summary(output_contract["source"], symbol),
                    }
                    for symbol in sorted({str(symbol).upper() for symbol in symbols_union})
                ],
            }
        return snapshot

    def _ranked_auction_file_summary(self, source: str, symbol: str) -> Optional[dict]:
        path = Path(self.path) / source / "auctions" / "raw" / f"{sanitize_symbol(symbol)}.parquet"
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path, columns=["time"])
        except Exception:
            return {
                "mtime": pd.Timestamp.fromtimestamp(path.stat().st_mtime).isoformat(),
            }
        if df.empty:
            return {
                "mtime": pd.Timestamp.fromtimestamp(path.stat().st_mtime).isoformat(),
                "start": None,
                "end": None,
            }
        time_values = pd.to_datetime(df["time"])
        return {
            "mtime": pd.Timestamp.fromtimestamp(path.stat().st_mtime).isoformat(),
            "start": str(time_values.min()),
            "end": str(time_values.max()),
        }

    def _ranked_cache_key(self, *, spec: dict, output_contract: dict,
                          chunk_start: pd.Timestamp, chunk_end: pd.Timestamp) -> str:
        return stable_hash({
            "kind": RANKED_CACHE_KIND,
            "schema_version": RANKED_CACHE_SCHEMA_VERSION,
            "selector": spec,
            "output": output_contract,
            "chunk": {
                "start": pd.Timestamp(chunk_start).normalize().date().isoformat(),
                "end": pd.Timestamp(chunk_end).normalize().date().isoformat(),
            },
        })

    def _read_ranked_cached_chunk(self, cache_key: str) -> tuple[Optional[pd.DataFrame], Optional[dict]]:
        data_path, manifest_path = ranked_cache_paths(self._store.root, cache_key)
        if not data_path.exists() or not manifest_path.exists():
            return None, None
        try:
            with open(manifest_path) as handle:
                manifest = json.load(handle)
            df = pd.read_parquet(data_path)
            return df, manifest
        except Exception as exc:
            log.warning("Ranked cache read failed for %s: %s", cache_key, exc)
            return None, None

    def _write_ranked_cached_chunk(self, cache_key: str, df: pd.DataFrame, manifest: dict) -> None:
        data_path, manifest_path = ranked_cache_paths(self._store.root, cache_key)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_replace(data_path) as data_tmp:
            df.to_parquet(data_tmp, compression="zstd")
        with atomic_replace(manifest_path) as manifest_tmp:
            with open(manifest_tmp, "w") as handle:
                json.dump(manifest, handle, indent=2, default=str)

    def _build_ranked_cache_manifest(self, *, cache_key: str, spec: dict, output_contract: dict,
                                     chunk_start: pd.Timestamp, chunk_end: pd.Timestamp,
                                     selector_source: str, rank_tf: str, rank_adj: bool,
                                     symbols_union: list[str], join_alpaca_auctions: bool) -> dict:
        dependency_snapshot = self._ranked_dependency_snapshot(
            selector_source=selector_source,
            rank_tf=rank_tf,
            rank_adj=rank_adj,
            output_contract=output_contract,
            symbols_union=symbols_union,
            join_alpaca_auctions=join_alpaca_auctions,
        )
        return {
            "cache_kind": RANKED_CACHE_KIND,
            "schema_version": RANKED_CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "selector_spec": spec,
            "output_contract": output_contract,
            "chunk": {
                "start": pd.Timestamp(chunk_start).normalize().date().isoformat(),
                "end": pd.Timestamp(chunk_end).normalize().date().isoformat(),
            },
            "symbols_union": sorted({str(symbol).upper() for symbol in symbols_union}),
            "dependency_snapshot": dependency_snapshot,
            "dependency_digest": stable_hash(dependency_snapshot),
        }

    def _ranked_cache_is_fresh(self, manifest: dict, *, selector_source: str, rank_tf: str,
                               rank_adj: bool, output_contract: dict, symbols_union: list[str],
                               join_alpaca_auctions: bool) -> bool:
        if not isinstance(manifest, dict):
            return False
        if manifest.get("cache_kind") != RANKED_CACHE_KIND:
            return False
        if int(manifest.get("schema_version") or 0) != RANKED_CACHE_SCHEMA_VERSION:
            return False
        current_digest = stable_hash(self._ranked_dependency_snapshot(
            selector_source=selector_source,
            rank_tf=rank_tf,
            rank_adj=rank_adj,
            output_contract=output_contract,
            symbols_union=symbols_union,
            join_alpaca_auctions=join_alpaca_auctions,
        ))
        return current_digest == manifest.get("dependency_digest")

    def _ranked_build_historical_panel(self, *, symbols_union: list[str], pairs_df: pd.DataFrame,
                                       output_contract: dict, start, end, sync, source: str,
                                       market: Optional[str], timeframe: str, adjusted: bool,
                                       session: str, entity: str, estimate_volume,
                                       auto_aggregate: bool, bar_offset: int,
                                       join_alpaca_auctions: bool,
                                       swap_open_close_with_true_auction_prices: bool,
                                       source_opts: dict) -> pd.DataFrame:
        df = self.get(
            symbols_union,
            # Ranked cache chunks are date windows. Keep them date-only when
            # recursively calling the public API so the final session remains
            # inclusive under the explicit range contract.
            start=pd.Timestamp(start).date().isoformat(),
            end=pd.Timestamp(end).date().isoformat(),
            columns=None,
            timeframe=timeframe,
            adjusted=adjusted,
            stack=True,
            realtime=False,
            estimate_volume=estimate_volume,
            source=source,
            market=market,
            session=session,
            entity=entity,
            sync=sync,
            auto_aggregate=auto_aggregate,
            bar_offset=bar_offset,
            get_true_open_close_auction_prices=False,
            swap_open_close_with_true_auction_prices=False,
            source_opts=source_opts,
        )
        if df.empty:
            return df
        if join_alpaca_auctions:
            connector = self._get_connector(self._resolve_source(source, market))
            if sync is not False:
                self._ensure_alpaca_auction_data(
                    df,
                    symbols_union,
                    source=self._resolve_source(source, market),
                    connector=connector,
                    source_opts=source_opts,
                )
            df = self._join_alpaca_auctions(
                self._resolve_source(source, market),
                df,
                symbols_union,
                start,
                end,
                adjusted,
                source_opts,
                requested_columns=None,
                swap_enabled=swap_open_close_with_true_auction_prices,
                realtime_requested=False,
                connector=connector,
            )
        return self._apply_ranked_membership_pairs(df, pairs_df)

    def _load_ranked_cached_panel(self, *, spec: dict, pairs_df: pd.DataFrame, output_contract: dict,
                                  materialization: dict, selector_source: str, rank_tf: str,
                                  rank_adj: bool, start, end, sync, source: str,
                                  market: Optional[str], timeframe: str, adjusted: bool,
                                  session: str, entity: str, estimate_volume,
                                  auto_aggregate: bool, bar_offset: int,
                                  join_alpaca_auctions: bool,
                                  swap_open_close_with_true_auction_prices: bool,
                                  source_opts: dict) -> pd.DataFrame:
        if start is None or end is None:
            raise ValueError("ranked universe historical cache requires explicit start and end in v1")
        public_start, public_end = _bound_day(start, selector_source), _bound_day(end, selector_source)
        chunk_frames: list[pd.DataFrame] = []
        for chunk_start, chunk_end in self._ranked_chunk_windows(public_start, public_end):
            chunk_pairs = pairs_df.copy()
            chunk_dates = pd.DatetimeIndex(pd.to_datetime(chunk_pairs["time"])).normalize()
            chunk_pairs = chunk_pairs.loc[(chunk_dates >= chunk_start) & (chunk_dates <= chunk_end)].copy()
            if chunk_pairs.empty:
                continue
            chunk_symbols = chunk_pairs["symbol"].astype(str).str.upper().drop_duplicates().tolist()
            cache_key = self._ranked_cache_key(
                spec=spec,
                output_contract=output_contract,
                chunk_start=chunk_start,
                chunk_end=chunk_end,
            )
            cached_df, manifest = self._read_ranked_cached_chunk(cache_key)
            if cached_df is None or not self._ranked_cache_is_fresh(
                manifest,
                selector_source=selector_source,
                rank_tf=rank_tf,
                rank_adj=rank_adj,
                output_contract=output_contract,
                symbols_union=chunk_symbols,
                join_alpaca_auctions=join_alpaca_auctions,
            ):
                cached_df = self._ranked_build_historical_panel(
                    symbols_union=chunk_symbols,
                    pairs_df=chunk_pairs,
                    output_contract=output_contract,
                    start=chunk_start,
                    end=chunk_end,
                    sync=sync,
                    source=source,
                    market=market,
                    timeframe=timeframe,
                    adjusted=adjusted,
                    session=session,
                    entity=entity,
                    estimate_volume=estimate_volume,
                    auto_aggregate=auto_aggregate,
                    bar_offset=bar_offset,
                    join_alpaca_auctions=join_alpaca_auctions,
                    swap_open_close_with_true_auction_prices=swap_open_close_with_true_auction_prices,
                    source_opts=source_opts,
                )
                manifest = self._build_ranked_cache_manifest(
                    cache_key=cache_key,
                    spec=spec,
                    output_contract=output_contract,
                    chunk_start=chunk_start,
                    chunk_end=chunk_end,
                    selector_source=selector_source,
                    rank_tf=rank_tf,
                    rank_adj=rank_adj,
                    symbols_union=chunk_symbols,
                    join_alpaca_auctions=join_alpaca_auctions,
                )
                self._write_ranked_cached_chunk(cache_key, cached_df, manifest)
            if not cached_df.empty:   # a chunk without output bars has no time level
                chunk_frames.append(cached_df)
        if not chunk_frames:
            return pd.DataFrame()
        out = pd.concat(chunk_frames).sort_index()
        # Chunks are whole days; trim to the caller's bounds with get()'s rules.
        t = out.index.get_level_values("time")
        tz = "UTC" if "crypto" in source else "US/Eastern"
        keep = t >= _to_local_tz_naive(parse_date(start), local_tz=tz)
        if _is_date_only_bound(end):
            keep &= t.normalize() <= public_end
        else:
            keep &= t < _to_local_tz_naive(parse_date(end), local_tz=tz)
        return out[keep]

    def get(self, symbols: Union[str, list[str], None] = None, *,
            start=None, end=None, columns=None,
            timeframe: str = "1d", adjusted: bool = True,
            stack: bool = True, realtime: bool = True, strict_realtime: bool = False,
            estimate_volume: Union[bool, pd.Series] = False,
            source: Optional[str] = None,
            market: Optional[str] = None,
            session: str = "rth",
            entity: str = "current",
            sync: Union[bool, str] = True,
            auto_aggregate: bool = True,
            bar_offset: int = 0,
            include_contract: bool = False,
            universe: Union[str, dict, None] = None,
            universe_materialization: Union[dict, None] = None,
            membership: Optional[str] = "column",
            membership_column: str = "is_in_universe",
            universe_provider: Union[str, dict, None] = None,
            universe_explain: bool = False,
            max_symbols_universe: Optional[int] = 5000,
            max_output_rows: Optional[int] = 20_000_000,
            realtime_max_symbols: int = 2000,
            get_true_open_close_auction_prices: bool = False,
            swap_open_close_with_true_auction_prices: bool = False,
            quality: Optional[str] = None,
        source_opts: Optional[dict] = None,
        fundamentals: Union[list, tuple, None] = None,
        fundamentals_opts: Optional[dict] = None,
        stale: Optional[str] = "warn",
        cutoff: Optional[str] = None) -> pd.DataFrame:
        """Read market data from local store, auto-syncing from connectors as needed.

        source: None (default) means "alpaca" for US equities/ETFs and "polygon" when
            the request includes an index ticker (VIX, VVIX, SKEW, VIX3M, "I:"/"^" prefix).
            futures/crypto markets route by `market` as before.
        stale: a synced daily ("1d") US-equity read for current data (end None or on/after
            the last closed session) checks each symbol's last stored bar against the session
            before the last closed one. "warn" (default) logs one WARNING per call and sets
            df.attrs["flexdata_stale"] to a list of {symbol, source, last_bar, expected}
            (the key is absent when nothing is stale). "raise" raises StaleDataError instead.
            None skips the check (universe reads use it for their member reads).
        cutoff: opt-in certified read, the name of a kept dataset (photondata/sync.py). The request is
            clamped to that dataset's recorded cutoff and nothing is downloaded. A request reaching past
            the cutoff, a symbol short of it, a gap inside the span, a retired symbol, or a stored copy
            that moved since the cutoff was published is reported: one WARNING plus
            df.attrs["photondata_cutoff"], or a StaleDataError under stale="raise". The default, None, is
            the read live and paper do; none of their entry points pass this.

        Range bounds follow docs/reference.md#timestamp-conventions: start is
        inclusive, date-only end is inclusive, and timestamp end is exclusive.

        auto_aggregate: when True (default), an intraday timeframe not stored on disk is
            automatically computed from a finer stored TF via _aggregate_intraday_df.
        bar_offset: signed integer minutes — shifts each day's bucket origin. E.g.
            bar_offset=-2 with timeframe="1h" yields candles at 9:28, 10:28, ... (ET).
            Only meaningful when auto_aggregate fires.

        universe: optional first-class universe spec (mutually exclusive with symbols).
            When set, `membership` controls whether a membership column is added
            (`"column"`), the output is filtered to members only (`"filter"`), or no
            membership is computed (`None`).
        universe_materialization: ranked-universe historical materialization policy.
            In v1 this is only supported for ranked universes. `{"cache": True, ...}`
            enables the chunked final_output_panel cache for explicit finite
            historical windows.
        fundamentals: optional list of canonical fields/ratios to compute and
            left-join onto a FULLY finalized daily stacked (Date, symbol) panel.
            v1 support matrix: timeframe="1d", stack=True, equities only. Without
            this kwarg the code path is byte-identical to the pre-fundamentals
            behavior.
        """
        # Fundamentals join wrapper (spec §7). Captured at the very top so the
        # recursive self.get(**params) below hits the default fundamentals=None
        # and stays byte-identical to the pre-fundamentals path.
        if stale not in ("warn", "raise", None):
            raise ValueError("stale must be 'warn', 'raise' or None")
        if cutoff is not None:
            # The opt-in certified read (photondata/sync.py). It clamps the request to the dataset's
            # cutoff, never downloads, and says what is wrong with the copy it got. With cutoff=None,
            # the default that live and paper use, nothing below this block changes.
            import warnings

            from photondata import sync as _fdsync

            params = dict(locals())
            for key in ("self", "cutoff", "warnings", "_fdsync", "params"):
                params.pop(key, None)
            plan = _fdsync.read_plan(self.path, cutoff, requested_end=end,
                                     source=source, timeframe=timeframe, universe=universe)
            # sync=False alone still leaves realtime=True, which can fetch and append a forming bar
            # past the cutoff.
            params.update(end=plan["end"], sync=False, realtime=False, stale=None)
            df = self.get(**params)
            names = [symbols] if isinstance(symbols, str) else list(symbols or ())
            if isinstance(df.index, pd.MultiIndex) and "symbol" in (df.index.names or ()):
                names += df.index.get_level_values("symbol").unique().tolist()
            note = _fdsync.read_notes(plan, names)
            message = _fdsync.read_warning(note)
            if message:
                if stale == "raise":
                    raise StaleDataError(message)
                if stale is not None:
                    warnings.warn(message, UserWarning, stacklevel=2)
            df.attrs["photondata_cutoff"] = note
            return df
        if source is None:
            source = _default_price_source(symbols, market)
        _reject_yahoo_futures_market(source, market)
        _reject_ibkr_intraday(source, timeframe)
        if fundamentals is not None:
            params = dict(locals())
            params.pop("self", None)
            if str(timeframe).lower() != "1d":
                raise ValueError(
                    "fundamentals= requires timeframe='1d' (v1 support matrix)")
            if not stack:
                raise ValueError(
                    "fundamentals= requires stack=True (MultiIndex panel)")
            if market in ("futures", "crypto", "crypto-spot"):
                raise ValueError(
                    "fundamentals= is supported for equities only (v1); not "
                    f"market={market!r}")
            fnd = params.pop("fundamentals")
            fopts = params.pop("fundamentals_opts") or {}
            df = self.get(**params)
            from photondata._fundamentals import api as _fundamentals_api
            # The bars were read from `source`; the raw-close re-read for
            # market_cap must use that same bar source unless bar_source overrides.
            return _fundamentals_api.join_fundamentals(
                self, df, fnd, symbols=symbols, universe=universe,
                source=fopts.get("source", "eodhd"),
                bar_source=fopts.get("bar_source") or source, market=market,
                opts=fopts)

        quality_mode = self._normalize_quality(quality)
        if quality_mode == "strict" and universe is not None:
            raise ValueError("quality='strict' is not supported with universe= in v1")
        if quality_mode == "strict" and market == "futures":
            raise ValueError("quality='strict' is not supported for futures in v1")
        if quality_mode == "strict" and str(timeframe).lower() != "1d":
            raise ValueError("quality='strict' supports daily bars only in v1")
        if swap_open_close_with_true_auction_prices:
            get_true_open_close_auction_prices = True
        join_alpaca_auctions = self._should_join_alpaca_auctions(
            source,
            market,
            timeframe,
            get_true_open_close_auction_prices,
            swap_open_close_with_true_auction_prices,
        )
        source_opts = source_opts or {}
        if universe is not None:
            if symbols not in (None, [], ""):
                raise ValueError("Provide exactly one of symbols= or universe=")
            if market in ("crypto", "crypto-spot"):
                raise ValueError("universe= is not supported for crypto markets (v1)")
            if market == "futures":
                raise ValueError("universe= is for equities-style universes; futures are not supported (v1)")
            if membership not in (None, "column", "filter"):
                raise ValueError("membership must be one of: None, 'column', 'filter'")
            if not stack and membership in ("column", "filter"):
                raise ValueError("universe membership requires stack=True (MultiIndex)")
            if universe_explain and not stack:
                raise ValueError("universe_explain=True requires stack=True (MultiIndex)")
            if universe_explain and membership is None:
                raise ValueError("universe_explain=True requires ranked universe membership output")
            columns_for_bars = columns
            # Today's snapshot belongs only to a daily read whose end reaches today (as for direct symbols).
            rt_end = _to_local_tz_naive(parse_date(end), local_tz="US/Eastern")
            if rt_end is not None and not _is_date_only_bound(end):
                rt_end = rt_end - pd.Timedelta(nanoseconds=1)
            rt_snapshot = bool(realtime) and str(timeframe).lower() == "1d" and self._should_fetch_realtime(rt_end)
            if membership in ("column", "filter") and columns is not None:
                cols = [columns] if isinstance(columns, str) else list(columns)
                cols = [c for c in cols if str(c) != str(membership_column)]
                columns_for_bars = cols
            spec = universe
            if isinstance(spec, str):
                raw = spec.strip()
                key = raw.lower()
                if key in {"sp500", "sp5", "s&p500", "s&p 500"}:
                    spec = {"kind": "index", "index": "GSPC.INDX",
                            "provider": self._sp500_shorthand_provider(universe_provider)}
                elif key.endswith(".indx") or key.endswith(".index"):
                    idx = raw.upper().replace(".INDEX", ".INDX")
                    spec = {"kind": "index", "index": idx, "provider": self._INDEX_PROVIDER_EODHD}
                else:
                    raise ValueError(f"Unknown universe shorthand: {spec!r}")
            if not isinstance(spec, dict):
                raise ValueError("universe must be a string shorthand or a dict spec")
            kind = str(spec.get("kind") or "").lower().strip()
            if kind not in {"index", "ranked"}:
                raise ValueError("universe.kind must be one of: index, ranked")
            if universe_explain and kind != "ranked":
                raise ValueError("universe_explain=True is only supported for kind='ranked'")
            # Resolve provider override for index universes
            if universe_provider is not None and kind == "index":
                spec = dict(spec)
                spec["provider"] = universe_provider
            if universe_materialization is not None and kind != "ranked":
                raise ValueError("universe_materialization= is only supported for kind='ranked'")
            materialization = None
            explain_df = None
            explain_columns = [
                "universe_rank",
                "universe_metric",
                "universe_total_eligible",
                "universe_metric_window_count",
            ]

            # ① Compute union symbols (needed before reading bars)
            if kind == "index":
                idx = str(spec.get("index") or "").strip()
                if not idx:
                    raise ValueError("universe.index is required for kind='index'")
                prov = spec.get("provider", self._INDEX_PROVIDER_EODHD)
                symbols_union = self.index_symbols(idx, start=start, end=end, provider=prov)
                if max_symbols_universe is not None and len(symbols_union) > int(max_symbols_universe):
                    raise ValueError(f"Universe symbol count too large ({len(symbols_union)}). Reduce range or increase max_symbols_universe.")
                # limit realtime to last known members
                members_for_realtime = None
                if rt_snapshot and membership in ("column", "filter"):
                    asof = end if end is not None else pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
                    try:
                        members_for_realtime = self.index_members(idx, as_of=asof, provider=prov)
                    except Exception:
                        members_for_realtime = None
            else:
                spec = validate_ranked_universe_v1(
                    normalize_ranked_universe_spec(spec, default_output_source=source)
                )
                materialization = normalize_universe_materialization(universe_materialization)
                selector = dict(spec.get("selector") or {})
                selector_input = dict(selector.get("input") or {})
                metric = dict(selector.get("metric") or {})
                eligibility = dict(selector.get("eligibility") or {})
                top = int(selector.get("top") or 0)
                window = int(metric.get("lookback") or 63)
                method = str(metric.get("agg") or "median")
                by = ranked_pairs_metric_mode(spec)
                min_price = float(eligibility.get("min_price") or 1.0)
                min_periods = int(metric.get("min_periods") or effective_min_history(spec))
                ewm_alpha = float(metric.get("ewm_alpha") or 0.2)
                lag_sessions = int(selector.get("asof_lag_sessions") or 0)
                rank_source = str(selector_input.get("source") or source)
                rank_tf = str(selector_input.get("timeframe") or "1d")
                rank_adj = bool(selector_input.get("adjusted", False))
                resolved_rank_source = self._resolve_source(rank_source, market)
                metadata_source = self._resolve_asset_metadata_source(
                    eligibility.get("asset_metadata_source"),
                    data_source=resolved_rank_source,
                    market=market,
                )
                allowed_symbols = self._allowed_symbols_from_ticker_metadata(
                    source=metadata_source,
                    asset_types=eligibility.get("asset_types"),
                    exclude_asset_types=eligibility.get("exclude_asset_types"),
                    active_only=bool(eligibility.get("active_only", False)),
                    tradable_only=bool(eligibility.get("tradable_only", False)),
                    primary_exchanges=eligibility.get("primary_exchanges"),
                    currency=eligibility.get("currency"),
                )
                glob = self._store.glob_path(resolved_rank_source, rank_tf, rank_adj)
                # a 09:30 start still reads that day's list
                first_day, last_day = (_bound_day(day, resolved_rank_source) for day in (start, end))
                selector_start = selector_query_start(first_day, spec)
                if materialization.get("cache") and materialization.get("warmup") != "auto" and selector_start is not None:
                    selector_start = pd.Timestamp(selector_start) - pd.offsets.BDay(int(materialization["warmup"]))
                if sync is not False:
                    selector_syms = self._ranked_selector_sync_symbols(
                        resolved_rank_source,
                        timeframe=rank_tf,
                        adjusted=rank_adj,
                    )
                    if selector_syms:
                        try:
                            self._ensure_data(
                                selector_syms,
                                start=selector_start,
                                end=end,
                                timeframe=rank_tf,
                                source=rank_source,
                                market=market,
                                force=(sync == "force"),
                                source_opts=source_opts,
                            )
                        except Exception as exc:
                            log.warning("Ranked selector auto-sync failed: %s. Using local selector data.", exc)
                start_str = str(selector_start) if selector_start is not None else None
                end_str = str(last_day) if last_day is not None else None
                from photondata import query as Q
                self._warn_if_otc_filter_unavailable(
                    glob,
                    exclude_otc=bool(eligibility.get("exclude_otc", False)),
                )
                ranked_on, skip_dates = self._ranking_days(
                    glob, resolved_rank_source, rank_tf, start_str, end_str, allowed_symbols)
                ranked_kwargs = {
                    "top": top,
                    "window": window,
                    "method": method,
                    "by": by,
                    "min_price": min_price,
                    "start": start_str,
                    "end": end_str,
                    "skip_dates": skip_dates,
                    "ewm_alpha": ewm_alpha,
                    "min_periods": min_periods,
                    "allowed_symbols": allowed_symbols,
                    "min_history_sessions": eligibility.get("min_history_sessions"),
                    "min_valid_bars_pct": eligibility.get("min_valid_bars_pct"),
                    "exclude_otc": bool(eligibility.get("exclude_otc", False)),
                }
                if universe_explain:
                    explain_df = Q.ranked_membership(glob, **ranked_kwargs)
                    explain_df = apply_asof_lag_to_pairs(explain_df, lag_sessions, ranked_on=ranked_on)
                    pairs_df = explain_df[["time", "symbol"]].copy() if not explain_df.empty else explain_df
                else:
                    pairs_df = Q.ranked_pairs(glob, **ranked_kwargs)
                    pairs_df = apply_asof_lag_to_pairs(pairs_df, lag_sessions, ranked_on=ranked_on)
                if not pairs_df.empty:
                    pair_dates = pd.DatetimeIndex(pd.to_datetime(pairs_df["time"])).normalize()
                    if start is not None:
                        pairs_df = pairs_df.loc[pair_dates >= first_day].copy()
                        if explain_df is not None and not explain_df.empty:
                            explain_df = explain_df.loc[pair_dates >= first_day].copy()
                        pair_dates = pd.DatetimeIndex(pd.to_datetime(pairs_df["time"])).normalize()
                    if end is not None and not pairs_df.empty:
                        pairs_df = pairs_df.loc[pair_dates <= last_day].copy()
                        if explain_df is not None and not explain_df.empty:
                            explain_df = explain_df.loc[pair_dates <= last_day].copy()
                if pairs_df.empty:
                    raise ValueError("Ranked universe returned empty membership (insufficient local coverage or start too early)")
                symbols_union = pairs_df["symbol"].astype(str).str.upper().drop_duplicates().tolist()
                if max_symbols_universe is not None and len(symbols_union) > int(max_symbols_universe):
                    raise ValueError(f"Universe symbol count too large ({len(symbols_union)}). Reduce range or increase max_symbols_universe.")
                members_for_realtime = None
                if rt_snapshot and membership in ("column", "filter"):
                    last_d = pd.to_datetime(pairs_df["time"]).dt.normalize().max()
                    members_for_realtime = (
                        pairs_df.loc[pd.to_datetime(pairs_df["time"]).dt.normalize() == last_d, "symbol"]
                        .astype(str).str.upper().drop_duplicates().tolist()
                    )

            if not symbols_union:
                return pd.DataFrame()

            if kind == "ranked" and materialization is not None and materialization.get("cache"):
                if universe_explain:
                    raise ValueError("universe_explain=True is not supported with cached ranked universe materialization")
                output_contract = self._ranked_output_contract(
                    source=source,
                    market=market,
                    timeframe=timeframe,
                    adjusted=adjusted,
                    session=session,
                    entity=entity,
                    bar_offset=bar_offset,
                    auto_aggregate=auto_aggregate,
                    get_true_open_close_auction_prices=get_true_open_close_auction_prices,
                    swap_open_close_with_true_auction_prices=swap_open_close_with_true_auction_prices,
                    source_opts=source_opts,
                )
                cached_df = self._load_ranked_cached_panel(
                    spec=spec,
                    pairs_df=pairs_df,
                    output_contract=output_contract,
                    materialization=materialization,
                    selector_source=resolved_rank_source,
                    rank_tf=rank_tf,
                    rank_adj=rank_adj,
                    start=start,
                    end=end,
                    sync=sync,
                    source=source,
                    market=market,
                    timeframe=timeframe,
                    adjusted=adjusted,
                    session=session,
                    entity=entity,
                    estimate_volume=estimate_volume,
                    auto_aggregate=auto_aggregate,
                    bar_offset=bar_offset,
                    join_alpaca_auctions=join_alpaca_auctions,
                    swap_open_close_with_true_auction_prices=swap_open_close_with_true_auction_prices,
                    source_opts=source_opts,
                )
                if cached_df.empty and not realtime:   # no output bars and nothing to merge: same as uncached
                    return cached_df.drop(columns=[INTERNAL_RANKED_MEMBERSHIP_COLUMN], errors="ignore")
                if realtime:
                    cached_df = cached_df.drop(columns=[INTERNAL_RANKED_MEMBERSHIP_COLUMN], errors="ignore")
                    if join_alpaca_auctions and not cached_df.empty:
                        cached_df = cached_df.drop(columns=self._ranked_cache_auction_columns(cached_df), errors="ignore")
                    if not rt_snapshot:
                        rt_syms = []
                    elif membership in ("column", "filter") and members_for_realtime:
                        rt_syms = members_for_realtime
                    else:
                        rt_syms = symbols_union if len(symbols_union) <= int(realtime_max_symbols) else []
                        if not rt_syms:
                            log.warning(
                                "Skipping realtime merge for universe (symbols=%d > realtime_max_symbols=%d)",
                                len(symbols_union), int(realtime_max_symbols)
                            )
                    if rt_syms:
                        columns_for_bars_internal = columns
                        if join_alpaca_auctions and columns_for_bars_internal is not None:
                            from photondata.connectors.alpaca_auctions import expand_auction_base_columns
                            columns_for_bars_internal = expand_auction_base_columns(
                                columns_for_bars_internal,
                                swap_enabled=swap_open_close_with_true_auction_prices,
                                include_diagnostics=True,
                            )
                        rt_cols = None
                        if columns_for_bars_internal is not None:
                            rt_cols = [columns_for_bars_internal] if isinstance(columns_for_bars_internal, str) else list(columns_for_bars_internal)
                        rt = self._fetch_realtime_candle(self._resolve_source(source, market), rt_syms, rt_cols)
                        if strict_realtime and rt.empty:
                            raise RuntimeError(
                                f"Realtime snapshot required but unavailable for source={source} symbols={len(rt_syms)}"
                            )
                        if not rt.empty:
                            if estimate_volume is not False:
                                rt = self._estimate_rt_volume(rt, estimate_volume)
                            cached_df = self._merge_realtime(cached_df, rt, single=False, syms=rt_syms)
                    if join_alpaca_auctions and not cached_df.empty:
                        connector = self._get_connector(self._resolve_source(source, market))
                        cached_df = self._join_alpaca_auctions(
                            self._resolve_source(source, market),
                            cached_df,
                            symbols_union,
                            start,
                            end,
                            adjusted,
                            source_opts,
                            requested_columns=None,
                            swap_enabled=swap_open_close_with_true_auction_prices,
                            realtime_requested=rt_snapshot,
                            connector=connector,
                        )
                    cached_df = self._apply_ranked_membership_pairs(cached_df, pairs_df)
                elif join_alpaca_auctions and source_opts.get("auction_strict") and not cached_df.empty:
                    from photondata.connectors.alpaca_auctions import join_auction_daily

                    cached_df = join_auction_daily(
                        cached_df,
                        pd.DataFrame(),
                        requested_columns=[columns] if isinstance(columns, str) else (list(columns) if columns is not None else None),
                        swap_enabled=swap_open_close_with_true_auction_prices,
                        strict=True,
                        include_diagnostics=False,
                    )

                out = self._finalize_ranked_output(
                    cached_df,
                    membership=membership,
                    membership_column=membership_column,
                    columns=columns,
                    stack=stack,
                )
                if max_output_rows is not None and len(out) > int(max_output_rows):
                    raise ValueError(f"Universe output too large (rows={len(out)}). Reduce range/timeframe or raise max_output_rows.")
                return out

            # Fast path: membership disabled → respect stack=, and (optionally) let
            # the normal get() realtime merge run (bounded by realtime_max_symbols).
            if membership is None and not universe_explain:
                rt_ok = bool(realtime) and (len(symbols_union) <= int(realtime_max_symbols))
                if realtime and not rt_ok:
                    log.warning(
                        "Skipping realtime merge for universe (symbols=%d > realtime_max_symbols=%d)",
                        len(symbols_union), int(realtime_max_symbols),
                    )
                df = self.get(
                    symbols_union,
                    start=start, end=end, columns=columns_for_bars,
                    timeframe=timeframe, adjusted=adjusted,
                    stack=stack, realtime=rt_ok,
                    strict_realtime=strict_realtime,
                    estimate_volume=estimate_volume,
                    source=source, market=market, session=session,
                    entity=entity, sync=sync, auto_aggregate=auto_aggregate,
                    bar_offset=bar_offset,
                    get_true_open_close_auction_prices=get_true_open_close_auction_prices,
                    swap_open_close_with_true_auction_prices=swap_open_close_with_true_auction_prices,
                    source_opts=source_opts,
                    stale=None,
                )
                if max_output_rows is not None and isinstance(df, pd.DataFrame) and len(df) > int(max_output_rows):
                    raise ValueError(
                        f"Universe output too large (rows={len(df)}). Reduce range/timeframe or raise max_output_rows."
                    )
                return df

            # ② Read bars without realtime (we'll merge realtime safely below)
            columns_for_bars_internal = columns_for_bars
            if join_alpaca_auctions and columns_for_bars_internal is not None:
                from photondata.connectors.alpaca_auctions import expand_auction_base_columns
                columns_for_bars_internal = expand_auction_base_columns(
                    columns_for_bars_internal,
                    swap_enabled=swap_open_close_with_true_auction_prices,
                    include_diagnostics=True,
                )
            df = self.get(
                symbols_union,
                start=start, end=end, columns=columns_for_bars_internal,
                timeframe=timeframe, adjusted=adjusted,
                stack=True, realtime=False,
                estimate_volume=estimate_volume,
                source=source, market=market, session=session,
                entity=entity, sync=sync, auto_aggregate=auto_aggregate,
                bar_offset=bar_offset,
                get_true_open_close_auction_prices=False,
                swap_open_close_with_true_auction_prices=False,
                source_opts=source_opts,
                stale=None,
            )
            if df.empty:
                if kind == "index":
                    self._report_unserved_members(df, idx, prov, start, rt_end, [], source)
                return df

            # ③ Merge realtime (bounded)
            if rt_snapshot:
                if membership in ("column", "filter") and members_for_realtime:
                    rt_syms = members_for_realtime
                else:
                    rt_syms = symbols_union if len(symbols_union) <= int(realtime_max_symbols) else []
                    if not rt_syms:
                        log.warning("Skipping realtime merge for universe (symbols=%d > realtime_max_symbols=%d)", len(symbols_union), int(realtime_max_symbols))
                if rt_syms:
                    rt_cols = None
                    if columns_for_bars_internal is not None:
                        rt_cols = [columns_for_bars_internal] if isinstance(columns_for_bars_internal, str) else list(columns_for_bars_internal)
                    rt = self._fetch_realtime_candle(self._resolve_source(source, market), rt_syms, rt_cols)
                    if strict_realtime and rt.empty:
                        raise RuntimeError(
                            f"Realtime snapshot required but unavailable for source={source} symbols={len(rt_syms)}"
                        )
                    if not rt.empty:
                        if estimate_volume is not False:
                            rt = self._estimate_rt_volume(rt, estimate_volume)
                        df = self._merge_realtime(df, rt, single=False, syms=rt_syms)

            if join_alpaca_auctions and not df.empty:
                connector = self._get_connector(self._resolve_source(source, market))
                if sync is not False:
                    self._ensure_alpaca_auction_data(df, symbols_union, source=self._resolve_source(source, market), connector=connector, source_opts=source_opts)
                df = self._join_alpaca_auctions(
                    self._resolve_source(source, market),
                    df,
                    symbols_union,
                    start,
                    end,
                    adjusted,
                    source_opts,
                    requested_columns=[columns_for_bars] if isinstance(columns_for_bars, str) else (list(columns_for_bars) if columns_for_bars is not None else None),
                    swap_enabled=swap_open_close_with_true_auction_prices,
                    realtime_requested=rt_snapshot,
                    connector=connector,
                )

            if universe_explain and explain_df is not None:
                collisions = sorted(set(explain_columns).intersection(df.columns))
                if collisions:
                    raise ValueError(f"universe_explain columns already exist in data: {', '.join(collisions)}")
                if not explain_df.empty:
                    explain_work = explain_df.copy()
                    explain_work["date"] = pd.to_datetime(explain_work["time"]).dt.normalize()
                    explain_work["symbol"] = explain_work["symbol"].astype(str).str.upper()
                    explain_work = (
                        explain_work.drop_duplicates(["date", "symbol"])
                        .set_index(["date", "symbol"])[explain_columns]
                    )
                    explain_keys = pd.MultiIndex.from_arrays(
                        [
                            pd.DatetimeIndex(pd.to_datetime(df.index.get_level_values("time"))).normalize(),
                            df.index.get_level_values("symbol").astype(str).str.upper(),
                        ],
                        names=["date", "symbol"],
                    )
                    aligned_explain = explain_work.reindex(explain_keys)
                    for col in explain_columns:
                        df[col] = aligned_explain[col].to_numpy()
                else:
                    for col in explain_columns:
                        df[col] = np.nan

            # ④ Apply membership column / filter
            if membership in ("column", "filter"):
                if membership_column in df.columns:
                    raise ValueError(f"membership_column {membership_column!r} already exists in data")
                t = pd.to_datetime(df.index.get_level_values("time"))
                row_dates = pd.DatetimeIndex(t).normalize()
                uniq_dates = row_dates.unique().sort_values()
                if kind == "index":
                    idx = str(spec.get("index") or "").strip()
                    prov = spec.get("provider", self._INDEX_PROVIDER_EODHD)
                    mem_pairs = self.index_membership(idx, dates=uniq_dates, provider=prov)
                else:
                    tmp = pairs_df.copy()
                    tmp["date"] = pd.to_datetime(tmp["time"]).dt.normalize()
                    tmp["symbol"] = tmp["symbol"].astype(str).str.upper()
                    mem_pairs = pd.MultiIndex.from_frame(tmp[["date", "symbol"]], names=["date", "symbol"])
                if len(mem_pairs) == 0:
                    df[membership_column] = False
                else:
                    mem_dates = pd.DatetimeIndex(mem_pairs.get_level_values("date")).unique().sort_values()
                    if mem_dates.empty:
                        df[membership_column] = False
                    else:
                        min_d, max_d = mem_dates.min(), mem_dates.max()
                        mapped_dates = row_dates
                        # As-of mapping is intended only for stale membership vs realtime "today" bar.
                        # Never extend historical membership beyond its last known date.
                        try:
                            today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
                        except Exception:
                            today = pd.Timestamp.now("UTC").normalize().tz_localize(None)
                        if row_dates.max() >= today and max_d < today:
                            mapped_dates = row_dates.where(row_dates <= max_d, max_d)
                        mapped_dates = mapped_dates.where(mapped_dates >= min_d, pd.NaT)
                        # DatetimeIndex.where keeps a stale freq, which breaks factorizing
                        # the (now repeated or NaT) dates below; rebuild without freq.
                        mapped_dates = pd.DatetimeIndex(mapped_dates.to_numpy())
                        keys = pd.MultiIndex.from_arrays(
                            [mapped_dates, df.index.get_level_values("symbol").astype(str).str.upper()],
                            names=["date", "symbol"],
                        )
                        df[membership_column] = keys.isin(mem_pairs)
                if adjusted and is_daily_timeframe(timeframe):
                    df = self._drop_member_discontinuities(df, membership_column)
                if kind == "index":
                    served = df.index.get_level_values("symbol")[df[membership_column].to_numpy(dtype=bool)]
                    self._report_unserved_members(df, idx, prov, start, rt_end, served, source)
                if membership == "filter":
                    df = df[df[membership_column]].copy()
                # Final column projection: honor user-specified `columns` while ensuring
                # membership_column is present when membership mode is enabled.
                if columns is not None and not df.empty:
                    req = [columns] if isinstance(columns, str) else list(columns)
                    keep = list(dict.fromkeys(
                        [c for c in req if c in df.columns]
                        + [membership_column]
                        + ([c for c in explain_columns if c in df.columns] if universe_explain else [])
                    ))
                    df = df[keep]
            elif universe_explain and columns is not None and not df.empty:
                req = [columns] if isinstance(columns, str) else list(columns)
                keep = list(dict.fromkeys(
                    [c for c in req if c in df.columns]
                    + [c for c in explain_columns if c in df.columns]
                ))
                df = df[keep]
            if max_output_rows is not None and len(df) > int(max_output_rows):
                raise ValueError(f"Universe output too large (rows={len(df)}). Reduce range/timeframe or raise max_output_rows.")
            return df

        if symbols in (None, [], ""):
            raise ValueError("symbols is required unless universe is provided")
        start_raw, end_raw = start, end
        is_futures = market == "futures"
        _crypto = market in ("crypto", "crypto-spot")

        # ① Resolve source early — needed by list_timeframes before _ensure_data
        resolved_source = self._resolve_source(source, market)

        # ② Determine source_tf and whether aggregation is needed BEFORE _ensure_data.
        #    Critical for futures: download() rejects timeframes other than "1m"/"1d".
        source_tf, needs_aggregate = self._resolve_agg_tf(
            timeframe, resolved_source, market, auto_aggregate)

        yahoo_raw_symbols = set()
        daily_sync_symbols = symbols
        if resolved_source == "yahoo":
            clean, _ = self._parse_entity_symbols(symbols)
            yahoo_kinds = _yahoo_symbol_kinds(resolved_source, normalize_symbols(clean))
            yahoo_raw_symbols = {sym for sym, kind in yahoo_kinds.items() if kind != "equity"}
            if yahoo_raw_symbols:
                daily_sync_symbols = [sym for sym in yahoo_kinds if sym not in yahoo_raw_symbols]
        sync_intraday_adjustments = (
            adjusted and daily_sync_symbols and not is_daily_timeframe(source_tf)
            and not is_futures and not _crypto
        )

        # ③ Auto-sync downloads/updates source_tf (not the user-visible timeframe)
        sync_required = sync == "require"
        required_symbols: list[str] = []
        sync_outcome = None
        capped_by_symbol: dict[str, dict] = {}
        if sync_required:
            clean_sync_symbols, _ = self._parse_entity_symbols(
                [symbols] if isinstance(symbols, str) else symbols)
            required_symbols = normalize_symbols(clean_sync_symbols)
            outcomes = []
            try:
                outcomes.append(self._ensure_data(
                    symbols, start=start, end=end,
                    timeframe=source_tf,
                    source=source, market=market, force=False,
                    source_opts=source_opts,
                    capped=capped_by_symbol,
                    require=True,
                    adjusted=adjusted,
                ))
                if sync_intraday_adjustments:
                    outcomes.append(self._ensure_data(
                        daily_sync_symbols, start=start, end=end,
                        timeframe="1d",
                        source=source, market=market, force=False,
                        source_opts=source_opts,
                        capped=capped_by_symbol,
                        require=True,
                    ))
            except SyncUnavailable:
                raise
            except Exception as e:
                reason = _failure_reason(e)
                outcomes.append(_sync_outcome(
                    required_symbols,
                    {symbol: reason for symbol in required_symbols},
                ))
            sync_outcome = _merge_sync_outcomes(required_symbols, outcomes)
            if sync_outcome["failed"]:
                summary = ", ".join(
                    f"{symbol}: {sync_outcome['failure_reasons'][symbol]}"
                    for symbol in sync_outcome["failed_symbols"]
                )
                log.warning("Required sync completed with partial failures: %s", summary)
        elif sync is not False:
            try:
                self._ensure_data(
                    symbols, start=start, end=end,
                    timeframe=source_tf,
                    source=source, market=market, force=(sync == "force"),
                    source_opts=source_opts,
                    capped=capped_by_symbol,
                    adjusted=adjusted,
                )
                if sync_intraday_adjustments:
                    # Adjusted equity intraday bars depend on the daily adjusted/raw
                    # close ratio. Refresh that required input for the same symbols
                    # and range before reading the intraday panel.
                    self._ensure_data(
                        daily_sync_symbols, start=start, end=end,
                        timeframe="1d",
                        source=source, market=market, force=(sync == "force"),
                        source_opts=source_opts,
                        capped=capped_by_symbol,
                    )
            except _YahooUnavailable:
                raise
            except Exception as e:
                log.warning("Auto-sync failed: %s. Using local data.", e)

        source = resolved_source

        if is_futures:
            df = self._get_futures(
                symbols, start=start_raw, end=end_raw, columns=columns,
                timeframe=timeframe, adjusted=adjusted, stack=stack,
                session=session, source=source,
                source_tf=source_tf, needs_aggregate=needs_aggregate,
                bar_offset=bar_offset, include_contract=include_contract,
            )
            return _attach_sync_outcome(df, sync_outcome, required_symbols, capped_by_symbol)

        _spot = market == "crypto-spot"
        if _crypto:
            adjusted = False
            realtime = realtime and self._should_fetch_realtime_crypto(end_raw)
        single = isinstance(symbols, str)
        clean_syms, entity_overrides = self._parse_entity_symbols(symbols)
        local_tz = "UTC" if _crypto else "US/Eastern"
        start_user = _to_local_tz_naive(parse_date(start_raw), local_tz=local_tz)
        end_user = _to_local_tz_naive(parse_date(end_raw), local_tz=local_tz)
        if end_user is not None and end_raw is not None and not _is_date_only_bound(end_raw):
            end_user = end_user - pd.Timedelta(nanoseconds=1)
        if isinstance(columns, str):
            columns = [columns]
        requested_columns = list(columns) if columns is not None else None
        if join_alpaca_auctions and columns is not None:
            from photondata.connectors.alpaca_auctions import expand_auction_base_columns
            columns = expand_auction_base_columns(
                columns,
                swap_enabled=swap_open_close_with_true_auction_prices,
                include_diagnostics=True,
            )
        syms = normalize_symbols(clean_syms)
        reuse_map = {} if _crypto else {
            **self._store.read_reuse_map(source), **ticker_history.reuse_overrides(source)}
        is_daily = is_daily_timeframe(timeframe)
        storage_adjusted = adjusted if is_daily else False
        if not is_daily and not _crypto:
            self._store.assert_intraday_utc_schema(
                source, allow_legacy_intraday=self._allow_legacy_intraday)
        store_start, store_end = start_user, end_user
        if not is_daily:
            tz = "UTC" if _crypto else "US/Eastern"
            store_start = _bound_to_utc_naive(start_raw, local_tz=tz, is_end=False)
            store_end = _bound_to_utc_naive(end_raw, local_tz=tz, is_end=True)

        # ── AUTO-AGGREGATE PATH (equities / crypto) ────────────────────────────
        if needs_aggregate:
            tz_gb = "UTC" if _crypto else "America/New_York"
            # source_cols ensures aggregation dependencies are read (volume for vwap, close
            # for dropna safety). Computed once and captured by all workers.
            source_cols = _expand_agg_columns(columns)
            if single:
                sym = syms[0]
                sym_entity = entity_overrides.get(sym, entity)
                eff_start, eff_end = self._resolve_entity_filter(
                    sym, sym_entity, start_user, end_user, reuse_map)
                eff_store_start, eff_store_end = eff_start, eff_end
                tz_loc = "UTC" if _crypto else "US/Eastern"
                eff_store_start = (_bound_to_utc_naive(eff_start, local_tz=tz_loc, is_end=False)
                                   if eff_start is not None else store_start)
                if end_raw is not None and _is_date_only_bound(end_raw) and eff_end == end_user:
                    eff_store_end = store_end
                else:
                    eff_store_end = (_bound_to_utc_naive(eff_end, local_tz=tz_loc, is_end=True)
                                     if eff_end is not None else store_end)
                df = self._store.read_symbol(
                    source, sym, source_tf, False,
                    eff_store_start, eff_store_end, source_cols)
                if not df.empty:
                    if not _crypto:
                        from photondata.sessions import filter_equities_session_utc
                        df = filter_equities_session_utc(df, session=session)
                    df = _aggregate_intraday_df(df, timeframe, tz_groupby=tz_gb,
                                               bar_offset=bar_offset, crypto=_crypto)
                    if _crypto and eff_store_start is not None:   # no bucket labelled before the start
                        df = df[df.index >= eff_store_start]
                    if columns is not None:
                        df = df[[c for c in columns if c in df.columns]]
                    if adjusted and not df.empty:
                        df = self._adjust_intraday(
                            source, sym, df, eff_start, eff_end,
                            refresh_missing=bool(realtime and sync is not False),
                        )
                    if not _crypto and not df.empty:
                        df = _utc_naive_index_to_et_naive(df)
                if not entity_overrides and entity == "all" and not df.empty:
                    df = self._add_entity_column(df, reuse_map, single, syms)
                return _attach_sync_outcome(df, sync_outcome, required_symbols, capped_by_symbol)
            else:
                # Per-symbol parallel workers — limits peak memory to
                # max_workers × one_symbol_source_data vs reading all at once.
                per_sym_bounds: dict = {}
                tz_loc = "UTC" if _crypto else "US/Eastern"
                for sym in syms:
                    sym_entity = entity_overrides.get(sym, entity)
                    es, ee = self._resolve_entity_filter(
                        sym, sym_entity, start_user, end_user, reuse_map)
                    sym_ss = (_bound_to_utc_naive(es, local_tz=tz_loc, is_end=False)
                               if es is not None else store_start)
                    if end_raw is not None and _is_date_only_bound(end_raw) and ee == end_user:
                        sym_se = store_end
                    else:
                        sym_se = (_bound_to_utc_naive(ee, local_tz=tz_loc, is_end=True)
                                  if ee is not None else store_end)
                    per_sym_bounds[sym] = (es, ee, sym_ss, sym_se)

                def _worker(sym: str):
                    es, ee, sym_ss, sym_se = per_sym_bounds[sym]
                    try:
                        df_s = self._store.read_symbol(
                            source, sym, source_tf, False, sym_ss, sym_se, source_cols)
                    except FileNotFoundError:
                        log.warning("Symbol %s not found locally (source_tf=%s), skipping", sym, source_tf)
                        failed = pd.DataFrame()
                        failed.attrs["_flexdata_failed_symbols"] = {sym: "symbol not found locally"}
                        return sym, failed
                    except Exception as e:
                        log.warning("Error reading %s (source_tf=%s): %s", sym, source_tf, e)
                        failed = pd.DataFrame()
                        failed.attrs["_flexdata_failed_symbols"] = {sym: _failure_reason(e)}
                        return sym, failed
                    if df_s.empty:
                        return sym, df_s
                    if not _crypto:
                        from photondata.sessions import filter_equities_session_utc
                        df_s = filter_equities_session_utc(df_s, session=session)
                    df_s = _aggregate_intraday_df(df_s, timeframe, tz_groupby=tz_gb,
                                                  bar_offset=bar_offset, crypto=_crypto)
                    if _crypto and sym_ss is not None:   # no bucket labelled before the start
                        df_s = df_s[df_s.index >= sym_ss]
                    if columns is not None:
                        df_s = df_s[[c for c in columns if c in df_s.columns]]
                    if adjusted and not df_s.empty:
                        df_s = self._adjust_intraday(
                            source, sym, df_s, es, ee,
                            refresh_missing=bool(realtime and sync is not False),
                        )
                    if not _crypto and not df_s.empty:
                        df_s = _utc_naive_index_to_et_naive(df_s)
                    return sym, df_s

                parts = []
                read_failures = {}
                max_w = min(8, len(syms))
                with ThreadPoolExecutor(max_workers=max_w) as ex:
                    fmap = {ex.submit(_worker, sym): sym for sym in syms}
                    for f in as_completed(fmap):
                        sym_r, df_sym = f.result()
                        read_failures.update(df_sym.attrs.get("_flexdata_failed_symbols", {}))
                        if not df_sym.empty:
                            df_sym = df_sym.copy()
                            df_sym["symbol"] = sym_r
                            parts.append(df_sym.reset_index().set_index(["time", "symbol"]))
                df = pd.concat(parts).sort_index() if parts else pd.DataFrame()
                if not entity_overrides and entity == "all" and not df.empty:
                    df = self._add_entity_column(df, reuse_map, single, syms)
                if not stack and not df.empty:
                    df = self._to_wide(df, columns)
                if read_failures:
                    df.attrs["_flexdata_failed_symbols"] = read_failures
                return _attach_sync_outcome(df, sync_outcome, required_symbols, capped_by_symbol)

        # ── NORMAL PATH (no aggregation needed) ────────────────────────────────
        if single:
            sym = syms[0]
            sym_entity = entity_overrides.get(sym, entity)
            eff_start, eff_end = self._resolve_entity_filter(
                sym, sym_entity, start_user, end_user, reuse_map)
            eff_store_start, eff_store_end = eff_start, eff_end
            if not is_daily:
                tz = "UTC" if _crypto else "US/Eastern"
                eff_store_start = _bound_to_utc_naive(eff_start, local_tz=tz, is_end=False) if eff_start is not None else store_start
                if end_raw is not None and _is_date_only_bound(end_raw) and eff_end == end_user:
                    eff_store_end = store_end
                else:
                    eff_store_end = _bound_to_utc_naive(eff_end, local_tz=tz, is_end=True) if eff_end is not None else store_end
            df = self._store.read_symbol(source, sym, timeframe, storage_adjusted and sym not in yahoo_raw_symbols,
                                         eff_store_start, eff_store_end, columns)
            if source_opts and source_opts.get("enhanced") and source == self._EQUITIES_DATABENTO_SOURCE and not is_daily:
                df = self._join_enhanced_bbo(source, df, sym, eff_store_start, eff_store_end)
            if not is_daily and adjusted and sym not in yahoo_raw_symbols:
                df = self._adjust_intraday(
                    source, sym, df, eff_start, eff_end,
                    refresh_missing=bool(realtime and sync is not False),
                )
        else:
            if storage_adjusted and yahoo_raw_symbols:
                raw_syms = [sym for sym in syms if sym in yahoo_raw_symbols]
                df = self._store.read_symbols(source, raw_syms, timeframe, False,
                                              store_start, store_end, columns)
                equity_syms = [sym for sym in syms if sym not in yahoo_raw_symbols]
                if equity_syms:
                    equities = self._store.read_symbols(source, equity_syms, timeframe, True,
                                                        store_start, store_end, columns)
                    failed = {**df.attrs.get("_flexdata_failed_symbols", {}),
                              **equities.attrs.get("_flexdata_failed_symbols", {})}
                    df = pd.concat([df, equities]).sort_index()
                    if failed:
                        df.attrs["_flexdata_failed_symbols"] = failed
            else:
                df = self._store.read_symbols(source, syms, timeframe, storage_adjusted,
                                              store_start, store_end, columns)
            if not df.empty and source_opts and source_opts.get("enhanced") and source == self._EQUITIES_DATABENTO_SOURCE and not is_daily:
                df = self._join_enhanced_bbo(source, df, syms, store_start, store_end)
            if not df.empty and not is_daily and adjusted:
                df = self._adjust_intraday_multi(
                    source, df, start_user, end_user,
                    refresh_missing=bool(realtime and sync is not False),
                    unadjusted_symbols=yahoo_raw_symbols,
                )
            if not df.empty:
                df = self._apply_entity_post_filter(
                    df, syms, entity, entity_overrides, reuse_map, start_user, end_user,
                    is_daily=is_daily, end_date_only=_is_date_only_bound(end_raw))
        if (stale is not None and sync is not False and str(timeframe).lower() == "1d"
                and not _crypto and not self._is_non_us_source(source)):
            if source == "yahoo" and "future" in yahoo_kinds.values():
                stale_found = _check_stale_daily(
                    df, syms, single, source, end_user, stale, yahoo_state=self._store.read_state(source))
            else:
                stale_found = _check_stale_daily(df, syms, single, source, end_user, stale)
        else:
            stale_found = []
        if not is_daily and not _crypto and not df.empty:
            from photondata.sessions import filter_equities_session_utc
            if not yahoo_raw_symbols:
                df = filter_equities_session_utc(df, session=session)
            elif not single:
                equities = ~df.index.get_level_values("symbol").isin(yahoo_raw_symbols)
                if equities.any():
                    filtered = filter_equities_session_utc(df[equities], session=session)
                    df = df[~equities | df.index.isin(filtered.index)]
            df = _utc_naive_index_to_et_naive(df)
        # Append realtime current-day candle for crypto
        if realtime and is_daily and _crypto:
            rt = self._fetch_crypto_realtime(syms, timeframe, spot=_spot, limit=2 if timeframe == "1d" else 1)
            if not rt.empty and start_user is not None:
                rt = rt.loc[pd.to_datetime(rt["time"]) >= start_user]
            if not rt.empty:
                df = self._merge_crypto_realtime(df, rt, single, syms)
        elif realtime and is_daily and self._should_fetch_realtime(end_user):
            rt = self._fetch_realtime_candle(source, syms, columns)
            snapshot_error = rt.attrs.get("_flexdata_snapshot_error")
            realtime_failures = rt.attrs.get("_flexdata_failed_symbols", {})
            if sync_required and snapshot_error:
                sync_outcome = dict(sync_outcome)
                sync_outcome["request_failures"] = [
                    {"kind": "snapshot_error", "detail": snapshot_error}
                ]
            if sync_required and realtime_failures:
                prior_request_failures = list(
                    (sync_outcome or {}).get("request_failures") or []
                )
                reasons = dict(
                    (sync_outcome or {}).get("failure_reasons") or {}
                )
                reasons.update({
                    symbol: reason
                    for symbol, reason in realtime_failures.items()
                    if symbol in required_symbols
                })
                sync_outcome = _sync_outcome(required_symbols, reasons)
                if prior_request_failures:
                    sync_outcome["request_failures"] = prior_request_failures
            if strict_realtime and rt.empty:
                raise RuntimeError(
                    f"Realtime snapshot required but unavailable for source={source} symbols={len(syms)}"
                )
            if not rt.empty:
                if estimate_volume is not False:
                    rt = self._estimate_rt_volume(rt, estimate_volume)
                df = self._merge_realtime(df, rt, single, syms)
        # Databento Live is a paid stream: opt-in via source_opts={"live": True}, and only for reads covering today.
        if (realtime and source == self._EQUITIES_DATABENTO_SOURCE
                and (source_opts or {}).get("live") and self._should_fetch_realtime(end_user)):
            keep_alive = (source_opts or {}).get("keep_alive", True)
            if keep_alive:
                df = self._ensure_live_collector(source, syms, source_opts or {}, df, timeframe)
            else:
                df = self._merge_live_buffer(source, df, syms, timeframe)
            collector_error = df.attrs.get("_flexdata_live_collector_error")
            if sync_required and collector_error:
                sync_outcome = dict(sync_outcome)
                request_failures = list(sync_outcome.get("request_failures") or [])
                request_failures.append({
                    "kind": "live_collector_error", "detail": collector_error,
                })
                sync_outcome["request_failures"] = request_failures
        if join_alpaca_auctions and is_daily and not _crypto and not df.empty:
            connector = self._get_connector(source)
            if sync is not False:
                self._ensure_alpaca_auction_data(df, syms, source=source, connector=connector, source_opts=source_opts)
            df = self._join_alpaca_auctions(
                source,
                df,
                syms,
                start_user,
                end_user,
                adjusted,
                source_opts,
                requested_columns=requested_columns,
                swap_enabled=swap_open_close_with_true_auction_prices,
                realtime_requested=bool(realtime),
                connector=connector,
            )
        # Entity column (after realtime merge, before wide)
        if not entity_overrides and entity == "all" and not df.empty:
            df = self._add_entity_column(df, reuse_map, single, syms)
        if quality_mode == "strict":
            df = self._apply_strict_quality(df, source, syms)
        if not single and not stack and not df.empty:
            df = self._to_wide(df, requested_columns if join_alpaca_auctions else columns)
            if quality_mode == "strict":
                df.attrs["quality"] = {"mode": "strict", "source": source,
                                       "exception_fingerprint": self._quality_catalog.fingerprint}
        if stale_found:
            df.attrs["flexdata_stale"] = stale_found
        return _attach_sync_outcome(df, sync_outcome, required_symbols, capped_by_symbol)

    @staticmethod
    def _drop_member_discontinuities(df: pd.DataFrame, membership_column: str) -> pd.DataFrame:
        """Do not serve a member whose adjusted close jumps 10x between member rows.

        The symbol is removed from the panel and reported in
        ``attrs["_flexdata_failed_symbols"]`` (FlexBT consumers degrade it like
        a failed sync). See ``ticker_history.member_discontinuities``.
        """
        reasons = ticker_history.member_discontinuities(df, membership_column)
        if not reasons:
            return df
        for symbol, reason in sorted(reasons.items()):
            log.warning("%s: %s", symbol, reason)
        attrs = dict(df.attrs)
        kept = df[~df.index.get_level_values("symbol").astype(str).isin(set(reasons))].copy()
        kept.attrs = attrs
        failed = dict(attrs.get("_flexdata_failed_symbols") or {})
        failed.update(reasons)
        kept.attrs["_flexdata_failed_symbols"] = failed
        return kept

    def _adjust_intraday(self, source: str, symbol: str,
                         df_intraday: pd.DataFrame,
                         start, end, *, refresh_missing: bool = False) -> pd.DataFrame:
        """Adjust intraday prices and joined quotes by the daily adjusted/raw close ratio. ``volume`` stays as traded."""
        day_start = _bound_day(start, source)   # a 09:30 start must still read that day's factor
        try:
            df_adj = self._store.read_symbol(source, symbol, "1d", True, day_start, end, ["close"])
            df_raw = self._store.read_symbol(source, symbol, "1d", False, day_start, end, ["close"])
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Daily adjusted+raw data required for intraday adjustment of {symbol}. "
                f"Run db.download('{symbol}') first."
            )
        ratio = pd.to_numeric(
            df_adj["close"] / df_raw["close"].replace(0, pd.NA), errors="coerce",
        ).rename("adj_ratio")
        ratio = ratio.where(np.isfinite(ratio) & (ratio > 0))
        ratio.index = ratio.index.normalize()
        df = df_intraday.copy()
        utc = pd.DatetimeIndex(pd.to_datetime(df.index)).tz_localize("UTC")
        et_dates = utc.tz_convert("America/New_York").normalize().tz_localize(None)
        mapped = pd.to_numeric(pd.Index(et_dates).map(ratio), errors="coerce")
        if refresh_missing and pd.isna(mapped).any():
            missing_dates = pd.DatetimeIndex(et_dates[pd.isna(mapped)]).unique()
            try:
                connector = self._get_connector(source)
                fetch_start = str(missing_dates.min().date())
                fetch_end = str(missing_dates.max().date())
                raw_live = connector.download_bars(
                    symbol, "1d", fetch_start, fetch_end, adjusted=False,
                )
                adj_live = connector.download_bars(
                    symbol, "1d", fetch_start, fetch_end, adjusted=True,
                )

                def _close_series(frame: pd.DataFrame) -> pd.Series:
                    if frame.empty or "close" not in frame.columns:
                        return pd.Series(dtype=float)
                    dates = pd.to_datetime(
                        frame["time"] if "time" in frame.columns else frame.index,
                        errors="coerce",
                    )
                    dates = pd.DatetimeIndex(dates)
                    if dates.tz is not None:
                        dates = dates.tz_convert("America/New_York").tz_localize(None)
                    values = pd.to_numeric(frame["close"], errors="coerce").to_numpy()
                    return pd.Series(values, index=dates.normalize()).dropna()

                live_raw = _close_series(raw_live).replace(0, pd.NA)
                live_adj = _close_series(adj_live)
                live_ratio = pd.to_numeric(live_adj / live_raw, errors="coerce")
                live_ratio = live_ratio.where(
                    np.isfinite(live_ratio) & (live_ratio > 0)
                ).dropna()
                if not live_ratio.empty:
                    ratio = pd.concat([ratio, live_ratio]).groupby(level=0).last()
                    mapped = pd.to_numeric(pd.Index(et_dates).map(ratio), errors="coerce")
            except Exception as exc:
                log.warning("Live intraday adjustment ratio refresh failed for %s: %s", symbol, exc)
        mapped = pd.Series(mapped, dtype=float).to_numpy(copy=True)
        # Prints dated on a weekend or holiday (late trades, e.g. SPY at 00:04 ET on a Saturday) have no daily
        # bar of their own; no corporate action falls between them and the last session, so they take its ratio.
        et_index = pd.DatetimeIndex(et_dates)
        off_rows = pd.isna(mapped) & ~et_index.isin(ratio.index)
        if off_rows.any():
            from photondata.sessions import is_us_equity_trading_day
            known = ratio.sort_index()
            for day in et_index[off_rows].unique():
                pos = known.index.searchsorted(day, side="right") - 1
                if pos >= 0 and not is_us_equity_trading_day(day):
                    mapped[off_rows & (et_index == day)] = known.iloc[pos]
        current_session = pd.Timestamp.now("America/New_York").normalize().tz_localize(None)
        current_missing = pd.isna(mapped) & (pd.DatetimeIndex(et_dates) == current_session)
        if current_missing.any():
            mapped[current_missing] = 1.0
        df["_adj_ratio"] = mapped
        missing = int(pd.isna(df["_adj_ratio"]).sum())
        if missing:
            log.warning(
                "Intraday adjustment ratio missing for %s rows of %s (%s); "
                "setting adjusted prices to NaN for those rows",
                missing, len(df), symbol,
            )
        for col in ["open", "high", "low", "close", "vwap", "bid_px", "ask_px", "mid", "spread"]:
            if col in df.columns:
                df[col] = df[col] * df["_adj_ratio"]
        for col in ["bid_sz", "ask_sz"]:
            if col in df.columns:
                df[col] = df[col] / df["_adj_ratio"]
        return df.drop(columns=["_adj_ratio"])

    def _adjust_intraday_futures(self, source: str, symbol: str,
                                 df_intraday: pd.DataFrame) -> pd.DataFrame:
        """Back-adjust raw futures intraday bars (UTC tz-naive index) by contract segment.

        Each bar gets the combined factor of every roll whose ``transition_time``
        (first new-contract bar) is after it, so the factor changes exactly at
        the contract switch, whatever the session or the read's start and end.
        """
        from photondata.futures import read_futures_meta, read_rolls
        if not (self._store._source_dir(source) / "rolls" / f"{symbol}.parquet").exists():
            raise FileNotFoundError(
                f"Roll schedule required for intraday adjustment of {symbol}. "
                f"Run db.download_futures('{symbol}') first."
            )
        rolls = read_rolls(self._store, symbol, source)
        if "transition_time" not in rolls.columns:
            raise ValueError(
                f"Roll schedule for {symbol} has no switch times (built by an older "
                f"FlexData). Run db.rebuild_futures('{symbol}')."
            )
        df = df_intraday.copy()
        if rolls.empty or df.empty:
            return df
        rolls = rolls.sort_values("transition_time", kind="stable")
        switches = pd.DatetimeIndex(pd.to_datetime(rolls["transition_time"])).as_unit("ns")
        bar_times = pd.DatetimeIndex(pd.to_datetime(df.index)).as_unit("ns")
        rolls_after = len(switches) - switches.searchsorted(bar_times, side="right")
        price_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
        if read_futures_meta(self._store, symbol, source).get("adjust_method", "ratio") == "difference":
            # cum[k] = sum of the last k diffs (latest roll first)
            cum = np.concatenate([[0.0], np.cumsum(rolls["diff_factor"].to_numpy(float)[::-1])])
            df[price_cols] = df[price_cols].add(cum[rolls_after], axis=0)
        else:
            cum = np.concatenate([[1.0], np.cumprod(rolls["ratio_factor"].to_numpy(float)[::-1])])
            df[price_cols] = df[price_cols].mul(cum[rolls_after], axis=0)
        return df

    # ── ENHANCED BBO JOIN + ADJUSTMENT ─────────────────────────────

    _BBO_COLS = ["bid_px", "ask_px", "bid_sz", "ask_sz", "bid_ct", "ask_ct",
                 "spread", "mid", "spread_bps"]

    def _join_enhanced_bbo(self, source: str, df: pd.DataFrame,
                            symbols, start, end) -> pd.DataFrame:
        """Left-join raw BBO-1m data onto raw OHLCV-1m; ``_adjust_intraday`` then adjusts both.
        Handles both single-symbol (DatetimeIndex) and multi-symbol (MultiIndex) dfs.
        """
        syms = [symbols] if isinstance(symbols, str) else symbols
        multi = isinstance(df.index, pd.MultiIndex)
        bbo_parts = []
        for sym in syms:
            try:
                bbo = self._store.read_symbol(source, sym, "1m_bbo", False, start, end)
                if not bbo.empty:
                    if multi:
                        bbo["symbol"] = sym
                        bbo = bbo.reset_index().set_index(["time", "symbol"])
                    bbo_parts.append(bbo)
            except FileNotFoundError:
                pass
        if not bbo_parts:
            return df
        bbo_df = pd.concat(bbo_parts) if len(bbo_parts) > 1 else bbo_parts[0]
        bbo_keep = [c for c in self._BBO_COLS if c in bbo_df.columns]
        if not bbo_keep:
            return df
        return df.join(bbo_df[bbo_keep], how="left")

    def _adjust_intraday_multi(self, source, df, start, end, *, refresh_missing: bool = False,
                               unadjusted_symbols=()):
        parts = []
        for sym in df.index.get_level_values("symbol").unique():
            sub = df.xs(sym, level="symbol")
            if sym not in unadjusted_symbols:
                sub = self._adjust_intraday(
                    source, sym, sub, start, end, refresh_missing=refresh_missing,
                )
            sub["symbol"] = sym
            sub = sub.reset_index().set_index(["time", "symbol"])
            parts.append(sub)
        return pd.concat(parts).sort_index()

    @staticmethod
    def _to_wide(df: pd.DataFrame, columns: Optional[list[str]]) -> pd.DataFrame:
        if columns and len(columns) == 1:
            return df[columns[0]].unstack("symbol")
        return df.unstack("symbol").sort_index(axis=1)

    # ── ENTITY / TICKER REUSE ─────────────────────────────────────────

    @staticmethod
    def _parse_entity_symbols(symbols) -> tuple:
        """Parse @ syntax from symbol strings.
        Returns (clean_symbols, entity_overrides).
        clean_symbols preserves input type (str→str, list→list).
        entity_overrides keyed by UPPERCASED clean symbol."""
        def _parse_one(s):
            if "@" not in s:
                return s, None
            sym, ent = s.split("@", 1)
            if not sym or not ent:
                return s, None
            return sym, ent
        if isinstance(symbols, str):
            clean, ent = _parse_one(symbols)
            overrides = {clean.upper(): ent} if ent else {}
            return clean, overrides
        overrides = {}
        cleaned = []
        for s in symbols:
            clean, ent = _parse_one(s)
            cleaned.append(clean)
            if ent:
                overrides[clean.upper()] = ent
        return cleaned, overrides

    @staticmethod
    def _resolve_entity_filter(sym, entity, start, end, reuse_map):
        """Return (effective_start, effective_end) after applying entity cutoff."""
        if entity in ("current", "all"):
            entry = reuse_map.get(sym)
            if entity == "current" and entry:
                cur_start = pd.Timestamp(entry["current"]["start"])
                return _ts_max(start, cur_start), end
            return start, end
        # Named entity or positional index
        entry = reuse_map.get(sym)
        if not entry:
            raise ValueError(f"Entity '{entity}' requested but '{sym}' has no reuse map entry")
        priors = entry.get("prior", [])
        matched = None
        if entity.isdigit():
            idx = int(entity) - 1
            if idx < 0 or idx >= len(priors):
                raise ValueError(
                    f"Entity index '{entity}' out of range for '{sym}' "
                    f"(has {len(priors)} prior(s))")
            matched = priors[idx]
        else:
            ent_upper = entity.upper()
            for p in priors:
                name = (p.get("name") or "").upper()
                if name and ent_upper in name:
                    matched = p
                    break
        if matched is None:
            raise ValueError(f"Entity '{entity}' not found in prior list for '{sym}'")
        p_start = pd.Timestamp(matched["start"]) if matched.get("start") else None
        # Reuse-map entity ends are inclusive dates, independent of the public
        # timestamp-end convention.
        p_end = (
            pd.Timestamp(matched["end"]).normalize()
            + pd.Timedelta(days=1)
            - pd.Timedelta(nanoseconds=1)
        )
        return _ts_max(start, p_start), _ts_min(end, p_end)

    def _apply_entity_post_filter(self, df, syms, entity, entity_overrides,
                                  reuse_map, start, end, *, is_daily: bool,
                                  end_date_only: bool = False):
        """Post-filter multi-symbol DataFrame by per-symbol entity bounds."""
        if not entity_overrides and entity in ("current", "all"):
            if entity == "all":
                return df
            if not any(s in reuse_map for s in syms):
                return df
        per_sym_bounds = {}
        for sym in syms:
            sym_entity = entity_overrides.get(sym, entity)
            if sym_entity == "all":
                continue
            if sym_entity != "current" or sym in reuse_map:
                es, ee = self._resolve_entity_filter(sym, sym_entity, start, end, reuse_map)
                if es != start or ee != end:
                    per_sym_bounds[sym] = (es, ee)
        if not per_sym_bounds:
            return df
        time_vals = df.index.get_level_values("time")
        if is_daily:
            time_cmp = pd.DatetimeIndex(pd.to_datetime(time_vals))
        else:
            utc = pd.DatetimeIndex(pd.to_datetime(time_vals)).tz_localize("UTC")
            time_cmp = utc.tz_convert("America/New_York").tz_localize(None)
        sym_vals = df.index.get_level_values("symbol")
        drop = pd.Series(False, index=df.index)
        for sym, (es, ee) in per_sym_bounds.items():
            sym_mask = sym_vals == sym
            if es is not None:
                drop |= sym_mask & (time_cmp < pd.Timestamp(es))
            if ee is not None:
                ee_inc = (pd.Timestamp(ee) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
                          if end_date_only and ee == end else _inclusive_end_if_date_only(ee))
                drop |= sym_mask & (time_cmp > ee_inc)
        return df[~drop]

    @staticmethod
    def _label_entity_rows(time_index, entry):
        """Build entity label Series from reuse map entry and a time index."""
        if time_index.empty:
            return pd.Series(dtype=object)
        cur_start = pd.Timestamp(entry["current"]["start"])
        cur_name = entry["current"].get("name") or "current"
        labels = pd.Series(pd.NA, index=time_index)
        labels[time_index >= cur_start] = cur_name
        priors = entry.get("prior", [])
        for p in reversed(priors):
            p_end = _inclusive_end_if_date_only(p["end"])
            p_start = pd.Timestamp(p["start"]) if p.get("start") else time_index.min()
            p_name = p.get("name") or "prior"
            mask = (time_index >= p_start) & (time_index <= p_end)
            labels[mask] = p_name
        return labels

    @staticmethod
    def _add_entity_column(df, reuse_map, single, syms):
        """Add 'entity' column labeling rows by entity name for reuse symbols."""
        if not reuse_map:
            return df
        if single:
            sym = syms[0]
            entry = reuse_map.get(sym)
            if not entry:
                return df
            df = df.copy()
            df["entity"] = FlexData._label_entity_rows(df.index, entry)
            return df
        # Multi-symbol stacked
        df = df.copy()
        df["entity"] = pd.NA
        for sym in syms:
            entry = reuse_map.get(sym)
            if not entry:
                continue
            sym_mask = df.index.get_level_values("symbol") == sym
            time_vals = df.index.get_level_values("time")
            sub_times = time_vals[sym_mask]
            labels = FlexData._label_entity_rows(sub_times, entry)
            df.loc[sym_mask, "entity"] = labels.values
        return df

    # ── REALTIME ──────────────────────────────────────────────────────

    @staticmethod
    def _should_fetch_realtime(end) -> bool:
        """Only fetch realtime if end covers today and today could be a trading day."""
        from photondata.sessions import is_us_equity_trading_day

        now_et = pd.Timestamp.now("US/Eastern")
        if not is_us_equity_trading_day(now_et):
            return False
        today = now_et.normalize().tz_localize(None)
        if end is None:
            return True
        return end.normalize() >= today

    @staticmethod
    def _should_fetch_realtime_crypto(end) -> bool:
        """Check if crypto realtime should be fetched (UTC-based, no weekday gate)."""
        from datetime import datetime as _dt, timezone as _tz
        today_utc = pd.Timestamp(_dt.now(_tz.utc).date())
        if end is None:
            return True
        # UTC-naive inclusive bound: aware ends convert, a timestamp end stays exclusive.
        return _bound_to_utc_naive(end, local_tz="UTC", is_end=True).normalize() >= today_utc

    def _fetch_realtime_candle(self, source: str, syms: list[str],
                               columns: Optional[list[str]]) -> pd.DataFrame:
        """Get today's partial candle from connector snapshot, filtered to requested columns."""
        if self._is_non_us_source(source):
            return pd.DataFrame()
        try:
            connector = self._get_connector(source)
            if not hasattr(connector, "snapshot"):
                return pd.DataFrame()
            df = connector.snapshot(syms)
            if df.empty:
                return df
            df = df.drop(columns=[c for c in df.columns if c.startswith("_")], errors="ignore")
            if columns:
                keep = list(dict.fromkeys(["time", "symbol"] + [c for c in columns if c in df.columns]))
                df = df[keep]
            return df
        except Exception as e:
            detail = _failure_reason(e)
            log.warning("Realtime snapshot failed: %s", detail)
            empty = pd.DataFrame()
            if source == "alpaca":
                empty.attrs["_flexdata_snapshot_error"] = detail
            return empty

    def _merge_realtime(self, historical: pd.DataFrame, rt: pd.DataFrame,
                        single: bool, syms: list[str]) -> pd.DataFrame:
        """Merge historical data with realtime candle, replacing any existing row for today.

        Realtime rows always win over historical rows for the same (time, symbol) key.
        A final dedup guards against race conditions where sync downloads today's
        completed bar right before the realtime snapshot is appended.
        """
        today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        if single:
            sym = syms[0]
            rt_row = rt.loc[rt["symbol"] == sym].drop(columns=["symbol"], errors="ignore")
            if rt_row.empty:
                return historical
            rt_row = rt_row.set_index("time")
            if not historical.empty:
                historical = historical[historical.index.normalize() < today]
            for c in historical.columns:
                if c not in rt_row.columns:
                    rt_row[c] = pd.NA
            rt_row = rt_row.reindex(columns=historical.columns if not historical.empty else rt_row.columns)
            merged = pd.concat([historical, rt_row]).sort_index()
            if merged.index.duplicated().any():
                merged = merged[~merged.index.duplicated(keep="last")]
            merged.attrs = dict(historical.attrs)  # concat drops the read's failure notes
            return merged
        # Multi-symbol stacked
        rt = rt.set_index(["time", "symbol"])
        if not historical.empty:
            idx = historical.index
            time_lvl = idx.get_level_values("time")
            # Replace today's rows ONLY for symbols the realtime frame actually
            # covers: a partial snapshot must never delete other symbols'
            # same-day historical rows (they would silently go stale).
            rt_symbols = set(rt.index.get_level_values("symbol").astype(str))
            sym_lvl = idx.get_level_values("symbol").astype(str)
            drop = (time_lvl.normalize() >= today) & sym_lvl.isin(rt_symbols)
            historical = historical[~drop]
        for c in historical.columns:
            if c not in rt.columns:
                rt[c] = pd.NA
        rt = rt.reindex(columns=historical.columns if not historical.empty else rt.columns)
        merged = pd.concat([historical, rt]).sort_index()
        if merged.index.duplicated().any():
            merged = merged[~merged.index.duplicated(keep="last")]
        merged.attrs = dict(historical.attrs)  # concat drops the read's failure notes
        return merged

    @staticmethod
    def _estimate_rt_volume(rt: pd.DataFrame,
                            estimate_volume: Union[bool, pd.Series]) -> pd.DataFrame:
        from photondata.volume import estimate_volumes
        profile = estimate_volume if isinstance(estimate_volume, pd.Series) else None
        now_et = pd.Timestamp.now("US/Eastern")
        return estimate_volumes(rt, now_et, profile)

    def build_volume_profile(self, symbols=None, *, lookback_days: int = 20,
                             intraday_tf: str = "5m", method: str = "median",
                             source: str = "polygon") -> pd.Series:
        """Build intraday volume curve from stored bars (provider-agnostic)."""
        from photondata.volume import build_volume_profile as _build
        syms = symbols or self.symbols(timeframe=intraday_tf, source=source)
        if not syms:
            return pd.Series(dtype=float)
        # Only load recent data — no need to scan years of bars
        start = pd.Timestamp.now("US/Eastern").tz_localize(None) - pd.Timedelta(days=lookback_days * 2)
        df = self.get(syms, timeframe=intraday_tf, adjusted=False,
                      realtime=False, start=start, source=source)
        if isinstance(df.index, pd.MultiIndex):
            df = df.droplevel("symbol")
        return _build(df, lookback_days=lookback_days, method=method)

    # ── DOWNLOAD ──────────────────────────────────────────────────────

    def download(self, symbols: Union[str, list[str]], *,
                 start=None, end=None, timeframe: str = "1d",
                 extended_hours: bool = False,
                 max_workers: int = 8, source: str = "polygon",
                 market: Optional[str] = None,
                 build: bool = True, method: str = "ratio",
                 chunk_days: int = 90,
                 retries: int = 5,
                 backoff_base_seconds: float = 1.0,
                 backoff_max_seconds: float = 32.0,
                 resume: bool = True,
                 source_opts: Optional[dict] = None,
                 detailed: bool = False) -> dict:
        """Download data using the public bounds in docs/reference.md.

        Start is inclusive; date-only end is inclusive; timestamp end is
        exclusive. Naive US-equity timestamps are interpreted in New York time.
        """
        _reject_yahoo_futures_market(source, market)
        _reject_ibkr_intraday(source, timeframe)
        if market in ("crypto", "crypto-spot"):
            from photondata.crypto import DEFAULT_CRYPTO_START
            result = self.download_crypto(
                symbols, start=start or DEFAULT_CRYPTO_START, end=end,
                timeframe=timeframe, max_workers=max_workers,
                retries=retries, resume=resume,
                market_type="spot" if market == "crypto-spot" else "um",
            )
            if detailed:
                result = dict(result)
                existing_reasons = result.get("failure_reasons") or {}
                result["failure_reasons"] = {
                    symbol: existing_reasons.get(symbol, "Download failed")
                    for symbol in result.get("failed_symbols", [])
                }
            return result
        if market == "futures":
            if timeframe not in (None, "1m", "1d"):
                raise ValueError("Futures download supports only timeframe '1m'/'1d' (downloads 1m and rebuilds daily).")
            fut_source = "databento" if source == "polygon" else source
            start_str = _format_bound_for_connector(start, default="2015-01-01")
            end_str = _format_bound_for_connector(end, default=str(pd.Timestamp.now("UTC").date()))
            result = self.download_futures(
                symbols,
                start=start_str,
                end=end_str,
                build=build,
                method=method,
                chunk_days=chunk_days,
                max_workers=max_workers if max_workers else 2,
                retries=retries,
                backoff_base_seconds=backoff_base_seconds,
                backoff_max_seconds=backoff_max_seconds,
                resume=resume,
                source=fut_source,
            )
            if detailed:
                result = dict(result)
                result["failure_reasons"] = {
                    symbol: "Download failed"
                    for symbol in result.get("failed_symbols", [])
                }
            return result
        if market == "equities" and source == "databento":
            result = self._download_equities_databento(
                symbols, start=start, end=end, timeframe=timeframe,
                max_workers=max_workers, source_opts=source_opts or {},
            )
            return result
        source = self._resolve_source(source, market)
        syms = normalize_symbols(symbols)
        if not syms:
            raise ValueError("symbols must contain at least one symbol")
        # Warn if any symbol is in the rename map (download overwrites stitched data)
        try:
            rmap = self._store.read_rename_map(source)
            mapped = [s for s in syms if s in rmap
                          and not ticker_history.is_provider_entry(rmap[s])]
            if mapped:
                log.warning(
                    "Symbols %s are in rename map; run stitch_renames() after download "
                    "to restore full history", mapped,
                )
        except Exception:
            pass
        is_daily = is_daily_timeframe(timeframe)
        end_default = str(pd.Timestamp.now("US/Eastern").date())
        start_str = _format_bound_for_connector(start, default=_DEFAULT_START)
        end_str = _format_bound_for_connector(end, default=end_default)
        yahoo_intraday = source == "yahoo" and not is_daily
        outside_yahoo_retention = False
        if yahoo_intraday:
            from photondata.connectors.yahoo import yahoo_intraday_available_start

            requested_end = _bound_to_utc_naive(end_str, local_tz="US/Eastern", is_end=True)
            available = yahoo_intraday_available_start(timeframe, pd.Timestamp.now("UTC").tz_convert("UTC"))
            if available is not None:
                outside_yahoo_retention = requested_end < available.tz_localize(None)
        else:
            start_str, end_str = self._window_joining_stored(
                source, syms, timeframe, is_daily, start_str, end_str)
        if not is_daily:
            if self._is_non_us_source(source):
                raise ValueError(
                    f"Intraday downloads are not supported for non-US source {source!r}. "
                    "Use daily timeframe until exchange calendar/timezone handling is implemented."
                )
            self._store.assert_can_write_intraday_utc(source)
            if extended_hours:
                log.info("download(..., extended_hours=True) is deprecated; intraday is always stored full-session. Use get(..., session=...).")
        if is_daily or source == "yahoo":
            connector = self._get_connector(source)
        else:
            spec, opts = self._connector_kwargs(source)
            opts = {**opts, "filter_us_regular_hours": False}
            connector = get_connector(spec.provider, **opts)
        success, failed, failed_syms = 0, 0, []
        failure_reasons: dict[str, str] = {}
        state_updates: list[tuple] = []
        start_caps: dict = {}  # One worker per symbol.
        # ── Alpaca bulk fast-path ──
        bulk_opts = self._connector_options.get(source, {})
        use_bulk = bulk_opts.get("use_bulk_bars", True)
        bulk_min = bulk_opts.get("bulk_min_symbols", 20)
        if use_bulk and _can_use_alpaca_bulk(connector, source, market, len(syms), bulk_min):
            bulk_args = (connector, syms, timeframe, start_str, end_str, source, is_daily)
            if detailed:
                bulk_res, remaining = self._download_via_alpaca_bulk(
                    *bulk_args, detailed=True)
            else:
                bulk_res, remaining = self._download_via_alpaca_bulk(*bulk_args)
            success += bulk_res["success"]
            failed += bulk_res["failed"]
            failed_syms.extend(bulk_res["failed_symbols"])
            failure_reasons.update(bulk_res.get("failure_reasons", {}))
            state_updates.extend(bulk_res["_state_updates"])
            if not remaining:
                self._apply_state_updates(source, state_updates, download_start=start_str)
                if not is_daily and state_updates:
                    self._store.set_intraday_time_basis_utc(source)
                result = {"success": success, "failed": failed, "failed_symbols": failed_syms}
                if detailed:
                    result["failure_reasons"] = {
                        symbol: failure_reasons.get(symbol, "Download failed")
                        for symbol in failed_syms
                    }
                log.info("Download complete (bulk): %s", result)
                return result
            syms = remaining

        def _download_one(sym):
            try:
                lane_failures = []
                local_updates: list[tuple] = []
                if is_daily:
                    for adj in [True, False]:
                        df = connector.download_bars(sym, timeframe, start_str, end_str, adj)
                        connector_failures = df.attrs.get(
                            "_flexdata_failed_symbols", {}
                        )
                        if sym.upper() in connector_failures:
                            lane_failures.append(
                                f"{timeframe}/{'adjusted' if adj else 'raw'}: "
                                f"{connector_failures[sym.upper()]}"
                            )
                            continue
                        if df.empty:
                            # Yahoo futures: a date held back as not final yet is no failure.
                            if not df.attrs.get("flexdata_not_final") and _has_expected_equity_session(
                                start_str, end_str, start_exclusive=False
                            ):
                                lane_failures.append(
                                    f"No data returned for {sym}/{timeframe}/"
                                    f"{'adjusted' if adj else 'raw'}"
                                )
                            if not detailed:
                                log.warning("No data for %s (%s, adjusted=%s)", sym, timeframe, adj)
                            continue
                        df = _drop_unfinished_daily(df, source, sym)
                        if df.empty:
                            continue
                        cap = df.attrs.pop("flexdata_capped", None)
                        actual_start, actual_end = self._store.replace_span(
                            source, sym, df, timeframe, adj)
                        if cap:
                            start_caps[sym, timeframe, adj] = cap
                        local_updates.append((sym, timeframe, adj, str(actual_start), str(actual_end)))
                else:
                    sym_start, sym_end = start_str, end_str
                    if yahoo_intraday:
                        if outside_yahoo_retention:
                            return False, [], f"Outside Yahoo retention for {timeframe}"
                        sym_start, sym_end = self._window_joining_stored(
                            source, [sym], timeframe, False, start_str, end_str)
                    df = connector.download_bars(sym, timeframe, sym_start, sym_end, False)
                    connector_failures = df.attrs.get(
                        "_flexdata_failed_symbols", {}
                    )
                    if sym.upper() in connector_failures:
                        lane_failures.append(
                            f"{timeframe}/raw: {connector_failures[sym.upper()]}"
                        )
                    if not df.empty:
                        cap = df.attrs.pop("flexdata_capped", None)
                        if yahoo_intraday and cap and (
                                pd.Timestamp(cap["available_start"]).tz_convert("UTC").tz_localize(None) > requested_end):
                            return False, [], f"Outside Yahoo retention for {timeframe}"
                        actual_start, actual_end = self._store.replace_span(
                            source, sym, df, timeframe, False)
                        if cap:
                            start_caps[sym, timeframe, False] = cap
                        local_updates.append((sym, timeframe, False, str(actual_start), str(actual_end)))
                    elif sym.upper() not in connector_failures:
                        if _has_expected_equity_session(
                            start_str, end_str, start_exclusive=False
                        ):
                            lane_failures.append(
                                f"No data returned for {sym}/{timeframe}/raw"
                            )
                        if not detailed:
                            log.warning("No data for %s (%s)", sym, timeframe)
                reason = "; ".join(dict.fromkeys(lane_failures)) \
                    if lane_failures else None
                return not lane_failures, local_updates, reason
            except Exception as e:
                if not detailed:
                    log.warning("Download failed for %s: %s", sym, e)
                return False, [], _failure_reason(e)

        workers = min(max_workers, len(syms))
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {pool.submit(_download_one, s): s for s in syms}
            for f in _tqdm(as_completed(futures), total=len(futures), desc="Downloading", disable=not self._show_progress):
                sym = futures[f]
                try:
                    ok, updates, reason = f.result()
                    state_updates.extend(updates)
                    if ok:
                        success += 1
                    else:
                        failed += 1
                        failed_syms.append(sym)
                        failure_reasons[sym] = reason or "Download failed"
                except Exception as e:
                    if not detailed:
                        log.warning("Download error for %s: %s", sym, e)
                    failed += 1
                    failed_syms.append(sym)
                    failure_reasons[sym] = _failure_reason(e)
        self._apply_state_updates(
            source, state_updates, download_start=start_str, start_caps=start_caps, requested_end=end_str)
        if not is_daily and state_updates:
            self._store.set_intraday_time_basis_utc(source)
        result = {"success": success, "failed": failed, "failed_symbols": failed_syms}
        if start_caps:
            reported_caps = _start_caps_by_symbol(start_caps)
            if yahoo_intraday:
                requested_start = _bound_to_utc_naive(start_str, local_tz="US/Eastern", is_end=False)
                requested_start = requested_start.tz_localize("UTC").tz_convert("US/Eastern")
                reported_caps = {
                    sym: {**cap, "requested_start": requested_start.isoformat()}
                    for sym, cap in reported_caps.items()
                    if pd.Timestamp(cap["available_start"]) > requested_start
                }
            if reported_caps:
                result["capped"] = reported_caps
        if detailed:
            result["failure_reasons"] = {
                symbol: failure_reasons.get(symbol, "Download failed")
                for symbol in failed_syms
            }
        log.info("Download complete: %s", result)
        return result

    def _window_joining_stored(self, source, syms, timeframe, is_daily, start_str, end_str):
        """Stretch a download window so it joins the bars already stored for ``syms``.

        Downloads never remove stored bars (``ParquetStore.replace_span``), so a window that
        does not reach the stored bars would leave a gap. A daily window covers every stored
        day, which keeps an adjusted lane on one adjustment basis; an intraday window only
        stretches to overlap the stored bars.
        """
        lanes = (True, False) if is_daily else (False,)
        bounds = [self._store.get_symbol_time_bounds(source, sym, timeframe, adjusted)
                  for sym in syms for adjusted in lanes]
        bounds = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in bounds if a is not None and b is not None]
        if not bounds:
            return start_str, end_str
        if is_daily:   # daily bars are stamped at midnight; date-only bounds cover whole days
            def day(x):
                t = pd.Timestamp(x)
                return (t.tz_localize(None) if t.tzinfo is not None else t).normalize()

            first = min(a for a, _ in bounds).normalize()
            last = max(b for _, b in bounds).normalize()
            if day(start_str) >= first:
                start_str = str(first.date())
            if day(end_str) <= last:
                end_str = str(last.date())
        else:          # intraday bars are stored as UTC; compare exact instants
            latest_first = max(a for a, _ in bounds)
            earliest_last = min(b for _, b in bounds)
            if _bound_to_utc_naive(end_str, local_tz="US/Eastern", is_end=True) < latest_first:
                end_str = str((latest_first + pd.Timedelta(seconds=1)).tz_localize("UTC"))
            if _bound_to_utc_naive(start_str, local_tz="US/Eastern", is_end=False) > earliest_last:
                start_str = str(earliest_last.tz_localize("UTC"))
        return start_str, end_str

    def _download_via_alpaca_bulk(self, connector, syms, timeframe, start_str, end_str,
                                  source, is_daily, *,
                                  detailed: bool = False) -> tuple[dict, list[str]]:
        """Bulk-download via AlpacaConnector.download_bars_multi, write per-symbol parquet."""
        state_updates: list[tuple] = []
        expected_lanes = {True, False} if is_daily else {False}
        completed_lanes = {sym: set() for sym in syms}
        lane_failures: dict[str, list[str]] = {}

        def _record_lane_failure(sym: str, adj: bool, reason: str) -> None:
            lane = "adjusted" if adj else "raw"
            lane_failures.setdefault(sym, []).append(
                f"{timeframe}/{lane}: {reason}"
            )

        adj_passes = [(True,), (False,)] if is_daily else [(False,)]
        for (adj,) in adj_passes:
            try:
                stacked = connector.download_bars_multi(syms, timeframe, start_str, end_str, adjusted=adj)
            except Exception as e:
                if not detailed:
                    log.warning("Alpaca bulk download failed (adjusted=%s): %s", adj, e)
                reason = _failure_reason(e)
                for sym in syms:
                    _record_lane_failure(sym, adj, reason)
                continue
            connector_failures = (
                stacked.attrs.get("_flexdata_failed_symbols", {})
                if isinstance(stacked, pd.DataFrame)
                else {}
            )
            for failed_sym, reason in connector_failures.items():
                normalized = str(failed_sym).upper()
                if normalized in completed_lanes:
                    _record_lane_failure(normalized, adj, str(reason))
            if stacked is None or stacked.empty:
                continue
            for sym, grp in stacked.groupby("symbol"):
                sym = str(sym).upper()
                df = grp.reset_index(drop=True)
                if is_daily:
                    df = _drop_unfinished_daily(df, source)
                if df.empty:   # only the unfinished session came back
                    completed_lanes[sym].add(adj)
                    continue
                try:
                    actual_start, actual_end = self._store.replace_span(source, sym, df, timeframe, adj)
                    state_updates.append((sym, timeframe, adj, str(actual_start), str(actual_end)))
                    completed_lanes[sym].add(adj)
                except Exception as e:
                    if not detailed:
                        log.warning("Bulk write failed for %s (adj=%s): %s", sym, adj, e)
                    _record_lane_failure(sym, adj, _failure_reason(e))
        failed_syms = [sym for sym in syms if sym in lane_failures]
        complete_syms = [
            sym for sym in syms
            if sym not in lane_failures and completed_lanes[sym] == expected_lanes
        ]
        remaining = [
            sym for sym in syms
            if sym not in lane_failures and completed_lanes[sym] != expected_lanes
        ]
        result = {
            "success": len(complete_syms),
            "failed": len(failed_syms),
            "failed_symbols": failed_syms,
            "failure_reasons": {
                sym: "; ".join(dict.fromkeys(lane_failures[sym]))
                for sym in failed_syms
            },
            "_state_updates": state_updates,
        }
        return result, remaining

    def download_all(self, *, market: str = "stocks", type: str = "CS",
                     start=None, end=None, timeframe: str = "1d",
                     max_workers: int = 16, source: str = "polygon",
                     symbol_status: str = "active") -> dict:
        source = self._resolve_source(source, None)
        connector = self._get_connector(source)
        log.info("Fetching ticker list from %s...", source)
        spec = resolve_source_spec(source)
        if spec.provider == "eodhd":
            tickers_data = connector.list_symbols(
                market=market, type=type, symbol_status=symbol_status)
        else:
            if symbol_status != "active":
                raise ValueError("symbol_status is supported only for source='eodhd[...]'")
            tickers_data = connector.list_symbols(market=market, type=type)
        log.info("Found %d tickers", len(tickers_data))
        # Save ticker metadata
        if tickers_data:
            tickers_df = pd.DataFrame(tickers_data)
            self._store.write_tickers(source, tickers_df)
        # Filter out already-downloaded symbols
        state = self._store.read_state(source)
        if is_daily_timeframe(timeframe):
            existing = {
                s for s, tf_data in state.items()
                if timeframe in tf_data
                and "adjusted" in tf_data[timeframe]
                and "raw" in tf_data[timeframe]
            }
        else:
            existing = {
                s for s, tf_data in state.items()
                if timeframe in tf_data and "raw" in tf_data[timeframe]
            }
        all_syms_raw = [t.get("ticker") for t in tickers_data if isinstance(t, dict)]
        all_syms = normalize_symbols([s for s in all_syms_raw if isinstance(s, str) and s])
        to_download = [s for s in all_syms if s not in existing]
        log.info("%d already downloaded, %d to download", len(existing), len(to_download))
        if not to_download:
            return {"success": 0, "failed": 0, "failed_symbols": []}
        # Process in chunks to manage memory
        chunk_size = 50
        total_result = {"success": 0, "failed": 0, "failed_symbols": []}
        for i in range(0, len(to_download), chunk_size):
            chunk = to_download[i:i + chunk_size]
            r = self.download(chunk, start=start, end=end, timeframe=timeframe,
                              max_workers=max_workers, source=source)
            total_result["success"] += r["success"]
            total_result["failed"] += r["failed"]
            total_result["failed_symbols"].extend(r["failed_symbols"])
            gc.collect()
        return total_result

    # ── DATABENTO EQUITIES DOWNLOAD ──────────────────────────────────

    def _resolve_adjustment_source(self, source_opts: dict) -> str:
        """Determine adjustment data source: explicit > auto-detect > error."""
        from photondata.connectors.databento import DatabentoConnector
        explicit = source_opts.get("adjustment_source")
        if explicit:
            if explicit not in ("polygon", "databento"):
                raise ValueError(f"Unknown adjustment_source={explicit!r}. Use 'polygon' or 'databento'.")
            if explicit == "databento":
                db_conn = self._get_connector("databento")
                if not (isinstance(db_conn, DatabentoConnector) and db_conn.has_reference_api()):
                    raise ValueError(
                        "Databento Reference Data API not available with current API key. "
                        "Subscribe at databento.com or use adjustment_source='polygon'.")
            return explicit
        try:
            poly = self._get_connector("polygon")
            if poly and getattr(poly, "api_key", None):
                return "polygon"
        except Exception:
            pass
        try:
            db_conn = self._get_connector("databento")
            if isinstance(db_conn, DatabentoConnector) and db_conn.has_reference_api():
                return "databento"
        except Exception:
            pass
        raise ValueError(
            "No adjustment source available. Configure DATABENTO_API_KEY with Reference Data "
            "subscription, or set POLYGON_API_KEY, or pass "
            "source_opts={'adjustment_source': 'polygon'|'databento'}."
        )

    def _download_equities_databento(self, symbols, *, start, end, timeframe,
                                      max_workers, source_opts) -> dict:
        """Download equities via Databento (1m raw) + Polygon (daily adj/raw)."""
        from photondata.sessions import DATABENTO_EQUITIES_DATASET
        from photondata.connectors.databento import DatabentoConnector
        syms = normalize_symbols(symbols)
        source = self._EQUITIES_DATABENTO_SOURCE
        dataset = source_opts.get("dataset", DATABENTO_EQUITIES_DATASET)
        adjustment_source = self._resolve_adjustment_source(source_opts)
        end_default = str(pd.Timestamp.now("US/Eastern").date())
        start_str = _format_bound_for_connector(start, default=_DEFAULT_START)
        end_str = _format_bound_for_connector(end, default=end_default)
        self._store.assert_can_write_intraday_utc(source)
        db_conn = self._get_connector("databento")
        if not isinstance(db_conn, DatabentoConnector):
            db_conn = DatabentoConnector()
        failure_reasons: dict[str, str] = {}
        capped: dict[str, dict] = {}
        state_updates: list[tuple] = []
        is_daily = is_daily_timeframe(timeframe)

        def _frame_bounds(df):
            t = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
            return str(t.min()), str(t.max())

        def _fetch_to_available_end(fetch, sym, start, end, **kw):
            # Databento rejects an end past the dataset's available end; re-ask up to one bar before it.
            try:
                return fetch([sym], start, end, **kw)
            except Exception as exc:
                available_end = _databento_available_end_from_error(exc)
                if available_end is None:
                    raise
                capped_end = available_end - pd.Timedelta(minutes=1)
                df = (pd.DataFrame() if capped_end <= pd.Timestamp(start, tz="UTC")
                      else fetch([sym], start, capped_end.isoformat(), **kw))
                capped[sym] = _cap_record(end, available_end)
                return df

        def _stored_daily_start(sym, adjusted, start_value):
            try:
                stored = self._store.read_symbol(source, sym, "1d", adjusted, columns=["close"])
            except FileNotFoundError:
                return start_value
            if stored.empty:
                return start_value
            return min(start_value, str(pd.Timestamp(stored.index.min()).date()))

        def _download_one(sym):
            local_updates = []
            failure_reason = None
            try:
                any_data = False
                if is_daily or timeframe is None:
                    if adjustment_source == "polygon":
                        poly = self._get_connector("polygon")
                        for adj in [True, False]:
                            # Adjusted bars carry today's basis: refetch the whole stored span with them.
                            adj_start = _stored_daily_start(sym, True, start_str) if adj else start_str
                            df = poly.download_bars(sym, "1d", adj_start, end_str, adj)
                            df = _drop_unfinished_daily(df, source)
                            if not df.empty:
                                s, e = self._store.replace_span(source, sym, df, "1d", adj)
                                local_updates.append((sym, "1d", adj, s, e))
                                any_data = True
                            elif adj:
                                failure_reason = "No adjusted daily data returned"
                    elif adjustment_source == "databento":
                        df = _fetch_to_available_end(
                            db_conn.download_equities_bars, sym, start_str, end_str,
                            schema="ohlcv-1d", dataset=dataset,
                        )
                        df = _drop_unfinished_daily(df, source)
                        if not df.empty:
                            s, e = self._store.replace_span(source, sym, df, "1d", False)
                            local_updates.append((sym, "1d", False, s, e))
                            adj_type = source_opts.get("adjustment_type", "split")
                            evt_types = None
                            if adj_type == "split":
                                evt_types = ["split", "reverse_split"]
                            try:
                                # Rebuild adjusted over all stored raw bars so one basis covers every bar.
                                raw_all = self._store.read_symbol(source, sym, "1d", False).reset_index()
                                days = pd.to_datetime(raw_all["time"]).dt.normalize()
                                first, last = str(days.min().date()), str(days.max().date())
                                factors = db_conn.download_adjustment_factors(   # the request's end is exclusive
                                    [sym], first, str((days.max() + pd.Timedelta(days=1)).date()), event_types=evt_types)
                                factors_for_cum = factors.rename(columns={"time": "ex_date"})
                                cum = _compute_cum_factors(factors_for_cum, first, last)
                                df_adj = raw_all.copy()
                                mapped = days.map(cum)
                                for col in ("open", "high", "low", "close"):
                                    df_adj[col] = raw_all[col] * mapped.values
                                self._store.write_symbol(source, sym, df_adj, "1d", True)
                                s_adj, e_adj = _frame_bounds(df_adj)
                                local_updates.append((sym, "1d", True, s_adj, e_adj))
                                if not factors.empty:
                                    self._store.write_reference(
                                        source, "adjustment_factors", factors, symbol=sym)
                            except Exception as exc:
                                failure_reason = _failure_reason(exc)
                                log.warning("Adjustment factors failed for %s: %s (raw daily stored, no adjusted)", sym, exc)
                            any_data = True
                    else:
                        raise ValueError(f"Unknown adjustment_source={adjustment_source!r}")
                if not is_daily or timeframe is None:
                    tf = "1m" if timeframe is None else timeframe
                    df = _fetch_to_available_end(
                        db_conn.download_equities_bars, sym, start_str, end_str,
                        schema=f"ohlcv-{tf}", dataset=dataset,
                    )
                    if not df.empty:
                        s, e = self._store.replace_span(source, sym, df, tf, False)
                        local_updates.append((sym, tf, False, s, e))
                        any_data = True
                    if source_opts.get("enhanced", False):
                        try:
                            bbo_df = _fetch_to_available_end(
                                db_conn.download_bbo, sym, start_str, end_str, dataset=dataset,
                            )
                            if not bbo_df.empty:
                                s, e = self._store.replace_span(source, sym, bbo_df, "1m_bbo", False)
                                local_updates.append((sym, "1m_bbo", False, s, e))
                        except Exception as exc:
                            log.warning("BBO download failed for %s: %s (continuing with OHLCV only)", sym, exc)
                if not any_data and failure_reason is None:
                    failure_reason = "No data returned"
                return failure_reason, local_updates
            except Exception as exc:
                log.warning("Databento equities download failed for %s: %s", sym, exc)
                return _failure_reason(exc), local_updates

        workers = min(max_workers, len(syms))
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futs = {pool.submit(_download_one, s): s for s in syms}
            for f in _tqdm(as_completed(futs), total=len(futs),
                           desc="Downloading equities", disable=not self._show_progress):
                sym = futs[f]
                try:
                    reason, updates = f.result()
                    state_updates.extend(updates)
                    if reason:
                        failure_reasons[sym] = reason
                except Exception as exc:
                    log.warning("Download error for %s: %s", sym, exc)
                    failure_reasons[sym] = _failure_reason(exc)
        self._apply_state_updates(source, state_updates, download_start=start_str)
        self._store.set_intraday_time_basis_utc(source)
        with self._store.file_lock(source, self._store._meta_path(source)):
            meta = self._store.read_meta(source)
            prev_src = meta.get("adjustment_source")
            if prev_src and prev_src != adjustment_source:
                log.warning("Adjustment source changed from %s to %s. Consider re-downloading daily data.",
                            prev_src, adjustment_source)
            meta["adjustment_source"] = adjustment_source
            # Remember explicit choices so updates rebuild on the same basis and feed.
            for key in ("adjustment_type", "dataset"):
                if key in source_opts:
                    meta[key] = source_opts[key]
            self._store.write_meta(source, meta)
        outcome = _sync_outcome(syms, failure_reasons)
        if capped:
            outcome["capped"] = capped
        return outcome

    # ── REFERENCE DATA PUBLIC API ──────────────────────────────────────

    def list_symbols(self, source: str = "polygon", market: str = "equities",
                     symbol_status: str = "active") -> list[dict]:
        """List available symbols from a remote data source.

        For Databento equities, uses security_master.get_last() via Reference API
        (falls back to local disk listing if Reference API unavailable).
        For other sources, delegates to connector.list_symbols().
        EODHD sources support symbol_status="active"|"delisted"|"all".

        Returns list[dict] with at minimum {"ticker": str}.
        """
        from photondata.connectors.databento import DatabentoConnector
        requested_source = source
        source = self._resolve_source(source, market)
        conn_source = "databento" if requested_source == "databento" and market == "equities" else source
        conn = self._get_connector(conn_source)
        spec = resolve_source_spec(source)
        if requested_source == "databento" and market == "equities" and isinstance(conn, DatabentoConnector):
            if symbol_status != "active":
                raise ValueError("symbol_status is supported only for source='eodhd[...]'")
            try:
                return conn.list_equities_symbols()
            except Exception:
                log.warning("Databento Reference API unavailable, falling back to local disk listing")
                source_key = self._resolve_source(source, market)
                return [{"ticker": t} for t in self._store.list_symbols(source_key, "1d")]
        if spec.provider == "eodhd":
            return conn.list_symbols(market=market, symbol_status=symbol_status)
        if symbol_status != "active":
            raise ValueError("symbol_status is supported only for source='eodhd[...]'")
        return conn.list_symbols(market=market)

    def get_corporate_actions(self, symbols: Union[str, list[str]],
                              *, source: str = "databento",
                              start: str = "2020-01-01",
                              end: Optional[str] = None) -> pd.DataFrame:
        """Fetch corporate actions for symbol(s). Delegates to connector."""
        from photondata.connectors.databento import DatabentoConnector
        syms = normalize_symbols(symbols if isinstance(symbols, list) else [symbols])
        end = end or str(pd.Timestamp.now("US/Eastern").date())
        conn = self._get_connector("databento")
        if not isinstance(conn, DatabentoConnector):
            raise ValueError("Corporate actions require Databento connector with Reference Data subscription.")
        return conn.download_corporate_actions(syms, start, end)

    def get_adjustment_factors(self, symbols: Union[str, list[str]],
                               *, source: str = "databento",
                               start: str = "2020-01-01",
                               end: Optional[str] = None) -> pd.DataFrame:
        """Fetch adjustment factors for symbol(s). Delegates to connector."""
        from photondata.connectors.databento import DatabentoConnector
        syms = normalize_symbols(symbols if isinstance(symbols, list) else [symbols])
        end = end or str(pd.Timestamp.now("US/Eastern").date())
        conn = self._get_connector("databento")
        if not isinstance(conn, DatabentoConnector):
            raise ValueError("Adjustment factors require Databento connector with Reference Data subscription.")
        return conn.download_adjustment_factors(syms, start, end)

    # ── LIVE COLLECTOR ────────────────────────────────────────────────

    def stop_live(self, source: Optional[str] = None):
        """Stop live data collectors. If source is None, stop all."""
        if source is not None:
            collector = self._live_collectors.pop(source, None)
            if collector is not None:
                collector.stop()
        else:
            for key in list(self._live_collectors):
                collector = self._live_collectors.pop(key, None)
                if collector is not None:
                    collector.stop()

    def _ensure_live_collector(self, source: str, symbols: list[str],
                                source_opts: dict, df: pd.DataFrame,
                                timeframe: str) -> pd.DataFrame:
        """Auto-start LiveCollector if needed, then merge its buffer into df."""
        from photondata.live_collector import LiveCollector
        from photondata.sessions import DATABENTO_EQUITIES_DATASET, is_us_equity_trading_day
        if not is_us_equity_trading_day():
            return df
        collector = self._live_collectors.get(source)
        if collector is not None and collector.is_stale():
            collector.stop()
            collector.clear()
            self._live_collectors.pop(source, None)
            collector = None
        if collector is None:
            dataset = source_opts.get("dataset", DATABENTO_EQUITIES_DATASET)
            api_key = self._get_connector("databento").api_key
            collector = LiveCollector(api_key=api_key, dataset=dataset)
            self._live_collectors[source] = collector
        new_syms = [s.upper() for s in symbols if s.upper() not in collector.symbols]
        if new_syms or not (collector._thread and collector._thread.is_alive()):
            all_syms = sorted(collector.symbols | set(s.upper() for s in symbols))
            if not (collector._thread and collector._thread.is_alive()):
                collector.start(all_syms)
        return self._merge_live_buffer(source, df, symbols, timeframe)

    def _merge_live_buffer(self, source: str, df: pd.DataFrame,
                            symbols, timeframe: str) -> pd.DataFrame:
        """Merge stored historical data with LiveCollector buffer for today."""
        collector = self._live_collectors.get(source)
        if collector is None or collector.is_stale():
            return df
        collector_error = collector.failure_reason()

        def _attach_collector_error(frame: pd.DataFrame) -> pd.DataFrame:
            if collector_error:
                frame.attrs["_flexdata_live_collector_error"] = collector_error
            return frame

        live_df = collector.get_all_buffers()
        if live_df.empty:
            return _attach_collector_error(df)
        if symbols:
            syms = [s.upper() for s in (symbols if isinstance(symbols, list) else [symbols])]
            live_df = live_df[live_df["symbol"].isin(syms)]
        if live_df.empty:
            return _attach_collector_error(df)
        is_daily = is_daily_timeframe(timeframe)
        if is_daily:
            today_candle = live_df.groupby("symbol").agg(
                open=("open", "first"), high=("high", "max"),
                low=("low", "min"), close=("close", "last"),
                volume=("volume", "sum"),
            ).reset_index()
            today = pd.Timestamp(collector._buffer_date)
            today_candle["time"] = today
            today_candle = today_candle.set_index("time")
            if not df.empty:
                # Ensure tz-consistency before concat
                if hasattr(df.index, 'tz') and df.index.tz is not None:
                    today_candle.index = today_candle.index.tz_localize(df.index.tz)
                elif hasattr(today_candle.index, 'tz') and today_candle.index.tz is not None:
                    today_candle.index = today_candle.index.tz_localize(None)
                df = pd.concat([df, today_candle]).sort_index()
                df = df[~df.index.duplicated(keep="last")]
            else:
                df = today_candle
        else:
            live_indexed = live_df.set_index("time").drop(columns=["symbol"], errors="ignore")
            if not df.empty:
                if hasattr(df.index, 'tz') and df.index.tz is not None and live_indexed.index.tz is None:
                    live_indexed.index = live_indexed.index.tz_localize(df.index.tz)
                elif (live_indexed.index.tz is not None and
                      (not hasattr(df.index, 'tz') or df.index.tz is None)):
                    live_indexed.index = live_indexed.index.tz_localize(None)
                df = pd.concat([df, live_indexed]).sort_index()
                df = df[~df.index.duplicated(keep="last")]
            else:
                df = live_indexed
        return _attach_collector_error(df)

    # ── ADJUSTED DATA REFRESH ─────────────────────────────────────────

    _ADJ_EARLIEST_REFRESH_HOUR_ET = 6
    _DIFF_DETECT_MAX_COMPARE_LAG_BDAYS = 5
    _DIFF_DETECT_OLDER_BAR_BDAYS = (250, 60, 5)

    @staticmethod
    def _adj_refresh_target() -> pd.Timestamp:
        """Return the business day that adjusted data should be current for.
        Before 6 AM ET, providers haven't finished processing overnight
        adjustments, so we treat it as "still yesterday".
        """
        now_et = pd.Timestamp.now("US/Eastern")
        if now_et.hour < FlexData._ADJ_EARLIEST_REFRESH_HOUR_ET:
            effective = (now_et - pd.Timedelta(days=1)).normalize()
        else:
            effective = now_et.normalize()
        effective = effective.tz_localize(None)
        return pd.Timestamp(pd.tseries.offsets.BDay().rollback(effective))

    def _adj_refresh_needed(self, source: str, symbols=None) -> bool:
        """A stale or missing stamp needs the refresh. Under a current stamp, a read of named symbols still
        needs it for any symbol that day's source-wide pass could not refresh."""
        meta = self._store.read_meta(source)
        stamp = meta.get("adj_refreshed_date")
        if not stamp:
            return True
        target = self._adj_refresh_target()
        if pd.Timestamp(stamp) < target:
            return True
        if symbols is None:
            return False
        pending = set(meta.get("adj_refresh_failed_symbols") or ())
        return bool(pending & {str(symbol).strip().upper() for symbol in symbols})

    def _diff_detect_changed_symbols(
        self, source: str, connector, syms: list[str], state: dict,
    ) -> list[str]:
        """Compare cached adjusted close for a recent date against the
        provider's current adjusted close. Returns symbols where the
        values differ (= had a corporate action applied retroactively).
        Falls back to returning all symbols if detection fails.

        Uses the preceding XNYS session before the refresh target because
        today's bar may not exist yet if market hasn't opened.

        Threshold is connector-specific: Polygon and Alpaca use exact (1e-6)
        since cached and remote come from the same feed (measured 2026-10-05:
        Alpaca cached vs fresh adjusted closes match exactly when no new
        corporate action applies). Others use 1e-3 to tolerate feed drift.
        """
        target = self._adj_refresh_target()
        from photondata.sessions import is_us_equity_trading_day

        check_session = target - pd.Timedelta(days=1)
        while not is_us_equity_trading_day(check_session):
            check_session -= pd.Timedelta(days=1)
        check_date = str(check_session.date())

        def adjusted_end(sym):
            ends = [parse_date(entry.get("adjusted", {}).get("end"))
                    for tf, entry in state.get(sym, {}).items() if is_daily_timeframe(tf)]
            ends = [pd.Timestamp(e).normalize() for e in ends if e is not None]
            return max(ends) if ends else None

        # When the comparison itself fails, refresh the names still trading when the store was last updated
        # (newest stored bar), not every delisted name in it: those have no new corporate action to pick up.
        def newest_end(sym):  # either lane: an adjusted lane behind raw belongs to a trading name
            ends = [parse_date(lane.get("end")) for tf, entry in state.get(sym, {}).items()
                    if is_daily_timeframe(tf) for lane in entry.values() if isinstance(lane, dict)]
            ends = [pd.Timestamp(e).normalize() for e in ends if e is not None]
            return max(ends) if ends else None

        ends = {s: adjusted_end(s) for s in syms}
        newest = {s: newest_end(s) for s in syms}
        known = [e for e in newest.values() if e is not None]
        living_since = (max(known) - pd.tseries.offsets.BDay(self._DIFF_DETECT_MAX_COMPARE_LAG_BDAYS)
                        if known else None)
        living = [s for s in syms if living_since is None or newest[s] is None or newest[s] >= living_since]
        from photondata.connectors.alpaca import AlpacaConnector
        from photondata.connectors.polygon import PolygonConnector
        is_polygon = isinstance(connector, PolygonConnector)
        try:
            if is_polygon:
                remote = connector.grouped_daily(check_date, adjusted=True)
            elif (
                str(source).split("/", 1)[0] == "eodhd"
                and hasattr(connector, "download_daily_snapshot_multi")
            ):
                remote = connector.download_daily_snapshot_multi(
                    syms, check_date, adjusted=True)
            elif hasattr(connector, "download_bars_multi"):
                remote = connector.download_bars_multi(
                    syms, "1d", start=check_date, end=check_date, adjusted=True)
            else:
                return living
        except Exception as exc:
            log.warning("diff-detect fetch failed: %s — refreshing all", exc)
            return living
        if remote.empty:
            return living
        check_ts = pd.Timestamp(check_date).normalize()
        compare_ts = check_ts
        if "time" in remote.columns:
            parsed_times = pd.to_datetime(remote["time"], errors="coerce")
            norm_dates = []
            for ts in parsed_times.dropna():
                t = pd.Timestamp(ts)
                if t.tzinfo is not None:
                    t = t.tz_localize(None)
                norm_dates.append(t.normalize())
            if not norm_dates:
                log.warning("diff-detect: remote payload lacks valid time values — refreshing all")
                return living
            unique_dates = sorted(set(norm_dates))
            if len(unique_dates) != 1:
                log.warning("diff-detect: remote payload spans multiple dates (%s..%s) — refreshing all",
                            unique_dates[0].date(), unique_dates[-1].date())
                return living
            compare_ts = unique_dates[0]
            max_lag_ts = check_ts - pd.tseries.offsets.BDay(
                self._DIFF_DETECT_MAX_COMPARE_LAG_BDAYS
            )
            if compare_ts > check_ts:
                log.warning("diff-detect: remote compare date %s is after expected %s — refreshing all",
                            compare_ts.date(), check_ts.date())
                return living
            if compare_ts < max_lag_ts:
                log.warning("diff-detect: remote compare date %s is too stale vs expected %s (> %d BDays) — refreshing all",
                            compare_ts.date(), check_ts.date(), self._DIFF_DETECT_MAX_COMPARE_LAG_BDAYS)
                return living
            if compare_ts != check_ts:
                log.info("diff-detect: aligning compare date from %s to %s",
                         check_ts.date(), compare_ts.date())
        compare_date = str(compare_ts.date())
        remote_close = {}
        for _, row in remote.iterrows():
            s = str(row.get("symbol", "")).upper().strip()
            if not s:
                continue
            if "time" in remote.columns:
                t = pd.to_datetime(row.get("time"), errors="coerce")
                if pd.isna(t):
                    continue
                t = pd.Timestamp(t)
                if t.tzinfo is not None:
                    t = t.tz_localize(None)
                if t.normalize() != compare_ts:
                    continue
            c = row.get("close")
            try:
                c_val = float(c)
            except Exception:
                continue
            if not np.isfinite(c_val):
                continue
            remote_close[s] = c_val
        if not remote_close:
            return living
        # Polygon and Alpaca: same feed, exact comparison. Others: tolerate feed drift.
        threshold = 1e-6 if is_polygon or isinstance(connector, AlpacaConnector) else 1e-3
        changed = []
        for sym in syms:
            stored_end = ends[sym]
            cached_close = None
            if stored_end is None or stored_end >= compare_ts:
                try:
                    cached = self._store.read_symbol(source, sym, "1d", True,
                                                      compare_date, compare_date, ["close"])
                except Exception:
                    changed.append(sym)
                    continue
                if not cached.empty:
                    cached_close = float(cached["close"].iloc[-1])
            remote_val = remote_close.get(sym.upper())
            if cached_close is None or remote_val is None:
                # Neither side has a bar on the compare date: the name stopped trading (delisted, halted) or
                # did not trade that day. There is nothing to compare and no evidence of a corporate action,
                # so it is not refreshed (thousands of delisted names were redownloaded every night). A bar on
                # one side only stays unresolved and is refreshed.
                if cached_close is not None or remote_val is not None:
                    changed.append(sym)
                continue
            rel_diff = abs(cached_close - remote_val) / max(abs(cached_close), 1e-8)
            if rel_diff > threshold:
                changed.append(sym)
        if is_polygon or isinstance(connector, AlpacaConnector):
            seen = set(changed)
            changed += self._older_bar_changed(
                source, connector, [s for s in living if s not in seen], compare_ts)
        if changed:
            log.info("diff-detect: %d/%d symbols need adjusted refresh: %s",
                     len(changed), len(syms),
                     changed[:10] if len(changed) > 10 else changed)
        else:
            log.info("diff-detect: all %d symbols have current adjustments", len(syms))
        return changed

    def _older_bar_changed(self, source: str, connector, syms: list[str], compare_ts) -> list[str]:
        """The last bar alone misses a payout or split: once an update has appended it with the new factor in it, it
        matches for good while every older bar stays unadjusted. One bar a year back moves with every ex-date since
        then, also with one the provider adds or corrects late. A name without that bar (listed since) is compared
        a quarter back, then a week back; so is a hand-joined name whose bar there is from before its rename."""
        from photondata.connectors.polygon import PolygonConnector
        from photondata.sessions import is_us_equity_trading_day
        changed, left = [], list(syms)
        for days_back in self._DIFF_DETECT_OLDER_BAR_BDAYS:
            if not left:
                break
            day = compare_ts - pd.tseries.offsets.BDay(days_back)
            while not is_us_equity_trading_day(day):
                day -= pd.Timedelta(days=1)
            date = str(day.date())
            try:
                remote = (connector.grouped_daily(date, adjusted=True) if isinstance(connector, PolygonConnector) else
                          connector.download_bars_multi(left, "1d", start=date, end=date, adjusted=True))
            except Exception as exc:
                log.warning("diff-detect: older bar %s not compared: %s", date, exc)
                break
            fresh = {} if remote.empty else dict(
                zip(remote["symbol"].astype(str).str.upper(), remote["close"].astype(float)))
            compared = set()
            for sym in left:
                if sym.upper() not in fresh:
                    continue
                try:
                    stored = self._store.read_symbol(source, sym, "1d", True, date, date, ["close"])
                except Exception:
                    continue   # the last-bar check has already named an unreadable file
                if stored.empty:
                    continue
                close = float(stored["close"].iloc[-1])
                if abs(close - fresh[sym.upper()]) > 1e-6 * max(abs(close), 1e-8):
                    if date < (self._rename_guard_start(source, sym) or ""):
                        continue
                    changed.append(sym)
                compared.add(sym)
            left = [s for s in left if s not in compared]
        return changed

    def _keep_or_take(self, source, symbol, timeframe, fresh, connector, yahoo_down: list):
        """Second-source check of one refreshed adjusted history (see ``_adjusted_check``).

        Returns (note, updates). An empty note: the fresh history may be written. Otherwise the stored history is
        kept, with only today's step applied when there is one, and the note says which step disagreed.
        """
        from photondata import _adjusted_check as check
        path = self._store._symbol_path(source, timeframe, True, symbol)
        if not path.exists():
            return "", []
        fresh = self._store._prepare_for_write(fresh, symbol)
        stored = pd.read_parquet(path)
        old, new = check.closes(stored), check.closes(fresh)
        raw = connector.download_bars(symbol, timeframe, str(new.index[0].date()), str(new.index[-1].date()), False)
        if raw.empty:
            raise ValueError("raw bars for the ex-date check are not available")   # failed: the next read retries
        raw = check.closes(raw)
        dates, shift = check.compare(old, new, raw)
        if not len(dates):
            return "", []
        if yahoo_down:
            note = f"{dates[-1].date()} not checked: Yahoo not reachable"
        else:
            yahoo = self._get_connector("yahoo")
            try:
                second = yahoo.adjustment_factor(symbol, dates[0])
            except Exception as exc:
                if isinstance(exc, yahoo._transient_errors):
                    yahoo_down.append(symbol)   # five tries failed: do not repeat them for every symbol
                note = f"{dates[-1].date()} not checked: {_failure_reason(exc)}"
            else:
                wrong = check.disagreements(dates, (new / raw).dropna(), second, new)
                if not wrong:
                    return "", []
                note = check.describe(wrong, source)
        if shift is None or abs(shift - 1) <= check.TOLERANCE / 10:
            return note, []
        with self._store.file_lock(source, path):
            if not pd.read_parquet(path).equals(stored):
                return f"{note}; today's step not applied, the file was written meanwhile", []
            out = check.shifted(stored, fresh, shift)
            self._store.write_symbol(source, symbol, out, timeframe, True)
        return f"{note}; today's step {1 - shift:.2%} applied", [
            (symbol, timeframe, True, str(out["time"].min()), str(out["time"].max()))]

    def check_adjusted(self, symbols, source: str = "alpaca", sessions: int = 10) -> dict:
        """Read-only: compare every ex-date step of the last ``sessions`` stored daily bars with Yahoo.

        Finds what a refresh cannot see: a payout the provider never had, or had only in part. Run it after the
        open, when Yahoo lists the day's ex-dates. Also names a last stored bar whose raw high or low lies more than
        3% outside Yahoo's (a false print the provider may still correct). Logs one line and returns
        {"checked", "wrong", "outside", "unchecked"}.
        """
        from photondata import _adjusted_check as check
        yahoo = self._get_connector("yahoo")
        symbols = normalize_symbols(symbols)
        wrong, outside, unchecked = {}, {}, {}
        for symbol in symbols:
            try:
                bars = {lane: pd.read_parquet(self._store._symbol_path(source, "1d", lane, symbol))
                        for lane in (True, False)}
                adjusted, raw = check.closes(bars[True]), check.closes(bars[False])
                factor = (adjusted / raw).dropna().iloc[-(sessions + 1):]
                reference = yahoo.reference_bars(symbol, factor.index[0])
                if note := check.outside_range(bars[False].iloc[-1], reference):
                    outside[symbol] = note
                second = reference["factor"]
                factor = factor[factor.index.isin(second.index)]
                if len(factor) < 2:
                    raise ValueError("fewer than 2 days shared with Yahoo")
                bad = check.disagreements(factor.index[1:], factor, second, adjusted)
                if bad:
                    wrong[symbol] = check.describe(bad, "stored")
            except Exception as exc:
                unchecked[symbol] = _failure_reason(exc)
        def listed(found):
            return "; ".join(f"{s} {text}" for s, text in found.items()) or "none"
        (log.warning if wrong or outside or unchecked else log.info)(
            "adjusted check %s: %d names, %d differ from Yahoo: %s; last high/low outside Yahoo's: %s; not checked: %s",
            source, len(symbols), len(wrong), listed(wrong), listed(outside), sorted(unchecked) or "none")
        return {"checked": len(symbols) - len(unchecked), "wrong": wrong, "outside": outside, "unchecked": unchecked}

    def _rename_guard_start(self, source, symbol):
        """The last rename day of a hand-joined history; the refresh leaves the bars before it alone.

        Not for Alpaca: it mostly serves the whole history under the new ticker, and a refresh from the rename on would
        leave every later payout and split out of the bars before it."""
        if source == "alpaca":
            return None
        # read_rename_map drops an invalid chain with a warning, so that symbol refreshes without the guard.
        try:
            segments = self._store.read_rename_map(source).get(symbol, [])
        except ValueError as exc:  # the whole file is unreadable: refresh without the guard
            log.warning("%s rename map is invalid (%s); refreshing %s without the rename guard", source, exc, symbol)
            return None
        if not segments or not segments[-1].get("start"):
            return None
        return segments[-1]["start"]

    def _rename_refresh_start(self, source, symbol, connector):
        """``_rename_guard_start``, with a warning when a later split needs the history joined again."""
        start = self._rename_guard_start(source, symbol)
        if start is None:
            return None
        from photondata.connectors.polygon import PolygonConnector
        try:
            if isinstance(connector, PolygonConnector):
                splits = connector._request_json("/stocks/v1/splits", params={
                    "ticker": symbol, "execution_date.gt": start, "limit": 1,
                }).get("results", [])
            elif callable(getattr(type(connector), "download_splits", None)):
                splits = connector.download_splits(symbol)
            else:
                splits = []
            if any(pd.Timestamp(row.get("execution_date", row.get("date"))) > pd.Timestamp(start)
                   for row in splits):
                log.warning("%s has splits after rename on %s; manually re-stitch with stitch_renames()", symbol, start)
        except Exception as exc:
            log.warning("Could not check post-rename splits for %s: %s", symbol, exc)
        return start

    def _with_older_sessions(self, source, symbol, timeframe, fresh):
        """A refreshed adjusted history plus the stored sessions from before its first bar (Alpaca's history of a
        ticker can start later, a Polygon plan serves only its last years), moved by the change of the first session
        both have.

        An ex-date exactly on that session cannot be seen. A reply that ends before the stored history is refused;
        the next refresh asks again."""
        path = self._store._symbol_path(source, timeframe, True, symbol)
        if not path.exists():
            return fresh
        stored = pd.read_parquet(path)
        last, stored_last = fresh["time"].max(), stored["time"].max()
        if last < stored_last:
            raise ValueError(f"{symbol}/{timeframe}: the adjusted reply ends {last.date()}, before the stored "
                             f"{stored_last.date()}; the stored history is kept")
        older = stored[stored["time"] < fresh["time"].min()].copy()
        if older.empty:
            return fresh
        both = fresh.merge(stored, on="time", suffixes=("", "_stored")).head(1)
        for col in older.columns.intersection(["open", "high", "low", "close", "vwap", "volume"]):
            by = "volume" if col == "volume" else "close"   # volume moves with splits only, prices also with payouts
            change = (both[by] / both[f"{by}_stored"]).max()
            older[col] = older[col] * (change if np.isfinite(change) and change > 0 else 1.0)
        return pd.concat([older, fresh], ignore_index=True)

    def _write_yahoo_daily_refresh(self, symbol, timeframe, df, *, paired=False):
        source = "yahoo"
        times = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
        first, last = times.min(), times.max()
        lanes = (False, True) if paired else (True,)
        with ExitStack() as locks:
            for adjusted in lanes:
                path = self._store._symbol_path(source, timeframe, adjusted, symbol)
                locks.enter_context(self._store.file_lock(source, path))
            for adjusted in lanes:
                stored_first, stored_last = self._store.get_symbol_time_bounds(
                    source, symbol, timeframe, adjusted)
                if stored_first is not None and (first > stored_first or last < stored_last):
                    raise ValueError(f"Yahoo refresh for {symbol}/{timeframe} returned {first} to {last}, "
                                     f"shorter than stored history {stored_first} to {stored_last}")
            for adjusted in lanes:
                self._store.write_symbol(source, symbol, df, timeframe, adjusted)
        return [(symbol, timeframe, adj, str(first), str(last)) for adj in lanes]

    def refresh_adjusted(self, sources: Union[str, list[str], None] = None,
                         *, symbols: Union[str, list[str], None] = None,
                         max_workers: int = 8, force: bool = False,
                         second_source: str | None = None) -> dict:
        """Re-download adjusted daily data to reflect overnight corporate actions.
        Uses diff-detect to only re-download symbols whose adjustments actually
        changed. Skips if already refreshed today (override with force=True).

        ``symbols=None`` is explicit source-wide maintenance and advances the
        source-wide daily stamp. A symbol subset checks and refreshes only that
        subset and does not claim that the rest of the source was refreshed.

        ``second_source="yahoo"`` (needs the optional ``yahoo`` extra; ``"none"`` turns it off) is remembered in
        the store for every later refresh. A changed history is then written only when each past ex-date step that
        moved agrees with Yahoo within 0.2%; otherwise the stored history stays (today's step is still applied)
        and the symbol is in the result's ``kept``, with one warning line for all of them.

        Alpaca, source-wide only: the last three stored sessions are asked again first and bars the provider
        corrected are rewritten, raw and adjusted (see ``_recent_bars``; the result's ``recent_bars``).
        """
        if second_source not in (None, "yahoo", "none"):
            raise ValueError("second_source must be 'yahoo' or 'none'")
        requested_symbols = None
        if symbols is not None:
            raw_symbols = [symbols] if isinstance(symbols, str) else list(symbols)
            requested_symbols = {
                str(symbol).strip().upper() for symbol in raw_symbols
                if str(symbol).strip()
            }
        if isinstance(sources, str):
            sources = [sources]
        if sources is None:
            sources = []
            for d in self.path.iterdir():
                if not d.is_dir() or d.name.startswith(".") or d.name in {"yahoo", "ibkr"}:
                    continue
                if (d / "state.json").exists():
                    sources.append(d.name)
                for sub in d.iterdir():
                    if sub.is_dir() and (sub / "state.json").exists():
                        sources.append(f"{d.name}/{sub.name}")
        results = {}
        for source in sources:
            source = self._resolve_source(source, None)
            if source == self._EQUITIES_DATABENTO_SOURCE:
                reason = ("every databento/equities daily update rebuilds the adjusted lane over the "
                          "whole stored span; there is no separate refresh connector")
                log.debug("refresh_adjusted(%s): skipped: %s", source, reason)
                results[source] = {"status": "skipped", "refreshed": 0, "reason": reason}
                continue
            if second_source is not None:
                with self._store.file_lock(source, self._store._meta_path(source)):
                    meta = self._store.read_meta(source)
                    meta["adjusted_second_source"] = second_source
                    self._store.write_meta(source, meta)
            checked_by_yahoo = (source != "yahoo"
                                and self._store.read_meta(source).get("adjusted_second_source") == "yahoo")
            if not force and not self._adj_refresh_needed(source, requested_symbols):
                log.info("refresh_adjusted(%s): already current, skipping", source)
                results[source] = {"status": "skipped", "refreshed": 0}
                pending = sorted(self._store.read_meta(source).get("adj_refresh_failed_symbols") or ())
                if requested_symbols is None and pending:
                    # Callers that degrade unrefreshed symbols still see the day's failures.
                    results[source].update({
                        "failed": len(pending), "failed_symbols": pending,
                        "failure_reasons": {
                            symbol: "Adjusted refresh failed earlier today" for symbol in pending
                        },
                    })
                continue
            state = self._store.read_state(source)
            adj_syms = []
            state_symbols = exclude_sync_conflict_artifacts(
                state.keys(), context=f"adjusted refresh state for {source}",
            )
            for sym in state_symbols:
                tf_data = state[sym]
                if requested_symbols is not None and str(sym).upper() not in requested_symbols:
                    continue
                for tf, adj_data in tf_data.items():
                    if is_daily_timeframe(tf) and "adjusted" in adj_data:
                        adj_syms.append(sym)
                        break
            if not adj_syms:
                log.info("refresh_adjusted(%s): no adjusted data found", source)
                if requested_symbols:
                    unresolved = sorted(requested_symbols)
                    results[source] = {
                        "status": "incomplete", "refreshed": 0,
                        "failed": len(unresolved),
                        "failed_symbols": unresolved,
                        "failure_reasons": {
                            symbol: "No adjusted local state found"
                            for symbol in unresolved
                        },
                    }
                else:
                    results[source] = {"status": "no_data", "refreshed": 0}
                continue
            unresolved = sorted(
                requested_symbols - {str(sym).upper() for sym in adj_syms}
            ) if requested_symbols is not None else []
            try:
                connector = self._get_connector(source)
            except _YahooUnavailable:
                raise
            except Exception as exc:
                log.warning("refresh_adjusted(%s): connector failed: %s", source, exc)
                reason = _failure_reason(exc)
                failed_symbols = sorted(set(adj_syms) | set(unresolved))
                results[source] = {
                    "status": "error", "error": str(exc),
                    "failed": len(failed_symbols),
                    "failed_symbols": failed_symbols,
                    "failure_reasons": {
                        symbol: reason for symbol in failed_symbols
                    },
                }
                continue
            ticker_note = None
            if requested_symbols is None and callable(
                    getattr(type(connector), "fetch_ticker_actions", None)):
                try:
                    ticker_note = self.sync_ticker_changes(source)
                except Exception as exc:  # advisory: keep the adjusted refresh going
                    log.warning("refresh_adjusted(%s): ticker change sync failed: %s", source, exc)
                    ticker_note = {"status": "error", "error": _failure_reason(exc)}
            recent_note = None
            if requested_symbols is None:
                from photondata.connectors.alpaca import AlpacaConnector
                if isinstance(connector, AlpacaConnector):
                    from photondata import _recent_bars
                    try:
                        recent_note = _recent_bars.reask(self._store, source, connector,
                                                         {s: state[s] for s in state_symbols})
                    except Exception as exc:  # advisory: keep the adjusted refresh going
                        log.warning("refresh_adjusted(%s): stored bars not re-checked: %s", source, exc)
                        recent_note = {"stopped": _failure_reason(exc)}
            target = self._adj_refresh_target()
            unchecked = [s for s in adj_syms if force or
                         (source, target, s) not in self._adj_diff_checked]
            changed = (self._diff_detect_changed_symbols(
                source, connector, unchecked, state) if unchecked else [])
            self._adj_diff_checked.update(
                (source, target, s) for s in unchecked if s not in changed)
            if not changed and not unresolved:
                if requested_symbols is None:
                    self._stamp_adj_refreshed(source)
                else:
                    self._clear_adj_refresh_failures(source, adj_syms)
                results[source] = {"status": "ok", "refreshed": 0,
                                   "checked": len(adj_syms)}
                if ticker_note is not None:
                    results[source]["ticker_changes"] = ticker_note
                if recent_note is not None:
                    results[source]["recent_bars"] = recent_note
                continue
            end_str = str(pd.Timestamp.now("US/Eastern").date())
            success, failed, failed_syms = 0, len(unresolved), list(unresolved)
            failure_reasons = {
                symbol: "No adjusted local state found" for symbol in unresolved
            }
            state_updates: list[tuple] = []
            yahoo_kinds = _yahoo_symbol_kinds(source, changed)
            kept: dict[str, str] = {}
            yahoo_down: list[str] = []

            def _refresh_one(sym):
                local_updates = []
                reasons = []
                sym_state = state.get(sym, {})
                paired = yahoo_kinds.get(sym, "equity") != "equity"
                rename_start = None if paired else self._rename_refresh_start(source, sym, connector)
                for tf, adj_data in sym_state.items():
                    if not is_daily_timeframe(tf):
                        continue
                    entry = adj_data.get("adjusted")
                    if entry is None:
                        continue
                    start_str = _format_bound_for_connector(
                        entry.get("start"), default=_DEFAULT_START)
                    if paired:
                        raw_start = adj_data.get("raw", {}).get("start")
                        if raw_start and pd.Timestamp(raw_start) < pd.Timestamp(start_str):
                            start_str = _format_bound_for_connector(raw_start, default=_DEFAULT_START)
                    if rename_start:
                        start_str = rename_start
                    try:
                        df = connector.download_bars(
                            sym, tf, start_str, end_str, True)
                        connector_failures = df.attrs.get(
                            "_flexdata_failed_symbols", {}
                        )
                        if sym.upper() in connector_failures:
                            reasons.append(connector_failures[sym.upper()])
                            continue
                        if not df.empty:
                            df = _drop_unfinished_daily(df, source, sym)
                            if rename_start:
                                t = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
                                df = df.loc[t >= pd.Timestamp(rename_start)]
                            if df.empty:
                                reasons.append(f"No adjusted data in refresh span for {sym}/{tf}")
                                continue
                            if source == "yahoo" and not rename_start:
                                local_updates.extend(self._write_yahoo_daily_refresh(sym, tf, df, paired=paired))
                                continue
                            if source in ("alpaca", "polygon") and not rename_start:
                                df = self._with_older_sessions(source, sym, tf, df)
                            if checked_by_yahoo:
                                note, updates = self._keep_or_take(source, sym, tf, df, connector, yahoo_down)
                                if note:
                                    kept[sym] = note
                                    local_updates.extend(updates)
                                    continue
                            if rename_start:
                                actual_start, actual_end = self._store.replace_span(source, sym, df, tf, True)
                            else:
                                self._store.write_symbol(source, sym, df, tf, True)
                                t = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
                                actual_start, actual_end = t.min(), t.max()
                            local_updates.append(
                                (sym, tf, True, str(actual_start), str(actual_end)))
                        else:
                            reasons.append(
                                f"No adjusted data returned for {sym}/{tf}"
                            )
                    except Exception as exc:
                        log.warning("refresh_adjusted %s/%s: %s", sym, tf, exc)
                        reasons.append(_failure_reason(exc))
                reason = "; ".join(dict.fromkeys(reasons)) if reasons else None
                return not reasons, local_updates, reason

            workers = min(max_workers, len(changed))
            with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
                futures = {pool.submit(_refresh_one, s): s for s in changed}
                for f in _tqdm(as_completed(futures), total=len(futures),
                               desc=f"Refreshing {source}", disable=not self._show_progress):
                    sym = futures[f]
                    try:
                        ok, updates, reason = f.result()
                        state_updates.extend(updates)
                        if ok:
                            success += 1
                            self._adj_diff_checked.add((source, target, sym))
                        else:
                            failed += 1
                            failed_syms.append(sym)
                            failure_reasons[sym] = reason or "Adjusted refresh failed"
                    except Exception as exc:
                        failed += 1
                        failed_syms.append(sym)
                        failure_reasons[sym] = _failure_reason(exc)
            if state_updates:
                self._apply_state_updates(source, state_updates, requested_end=end_str)
            # A finished source-wide pass stamps the day even when some symbols failed (a delisted name the
            # provider no longer serves fails every day); reads of a failed symbol still retry it.
            if requested_symbols is None:
                self._stamp_adj_refreshed(source, failed_syms)
            else:
                failed_upper = {str(symbol).upper() for symbol in failed_syms}
                self._clear_adj_refresh_failures(
                    source, [s for s in adj_syms if str(s).upper() not in failed_upper])
            results[source] = {
                "status": "ok" if failed == 0 else "incomplete",
                "checked": len(adj_syms),
                "refreshed": success, "failed": failed,
                "failed_symbols": failed_syms,
            }
            if ticker_note is not None:
                results[source]["ticker_changes"] = ticker_note
            if recent_note is not None:
                results[source]["recent_bars"] = recent_note
            if kept:
                results[source]["kept"] = dict(sorted(kept.items()))
                log.warning("refresh_adjusted(%s): kept the stored history of %d names, Yahoo does not confirm the "
                            "new one: %s", source, len(kept), "; ".join(f"{s} {n}" for s, n in sorted(kept.items())))
            if failed_syms:
                results[source]["failure_reasons"] = {
                    symbol: failure_reasons[symbol] for symbol in failed_syms
                }
            log.info("refresh_adjusted(%s): refreshed=%d failed=%d (of %d checked)",
                     source, success, failed, len(adj_syms))
        return results

    def _stamp_adj_refreshed(self, source: str, failed_symbols=()):
        target = self._adj_refresh_target()
        failed = sorted({str(symbol).strip().upper() for symbol in failed_symbols})
        with self._store.file_lock(source, self._store._meta_path(source)):
            meta = self._store.read_meta(source)
            meta["adj_refreshed_date"] = str(target.date())
            if failed:
                meta["adj_refresh_failed_symbols"] = failed
            else:
                meta.pop("adj_refresh_failed_symbols", None)
            self._store.write_meta(source, meta)

    def _clear_adj_refresh_failures(self, source: str, symbols):
        done = {str(symbol).strip().upper() for symbol in symbols}
        if not done:
            return
        with self._store.file_lock(source, self._store._meta_path(source)):
            meta = self._store.read_meta(source)
            pending = meta.get("adj_refresh_failed_symbols")
            if not pending:
                return
            remaining = sorted(set(pending) - done)
            if remaining == sorted(pending):
                return
            if remaining:
                meta["adj_refresh_failed_symbols"] = remaining
            else:
                meta.pop("adj_refresh_failed_symbols", None)
            self._store.write_meta(source, meta)

    # ── UPDATE ────────────────────────────────────────────────────────

    _GROUPED_MAX_GAP_DAYS = 5
    _ALPACA_BULK_MAX_GAP_DAYS = 90
    _INACTIVE_DAYS = 90  # daily update: no stored bar for this long = candidate dead name (see _dead_daily_names)
    _GROUPED_MIN_SYMBOLS = 20

    def _stored_bar_differs(self, source, sym, tf, adj, day, rows) -> bool:
        """True when a provider bar for a stored session differs from the stored one (or cannot be read)."""
        try:
            stored = self._store.read_symbol(source, sym, tf, adj, str(day.date()), str(day.date()))
        except Exception:
            return True
        if stored.empty:
            return True
        try:
            new, old = rows.iloc[-1], stored.iloc[-1]
            return any(not abs(float(old[col]) - float(new[col])) <= 1e-9 * max(1.0, abs(float(new[col])))
                       for col in ("open", "high", "low", "close", "volume"))
        except Exception:
            return True

    def _update_daily_via_grouped(self, syms, state, connector, daily_tfs,
                                  end_str, source, *, detailed: bool = False):
        """Fast-path: fetch recent daily bars via Polygon grouped endpoint.
        Returns (result_dict, fallback_syms) or (None, syms) if not applicable.
        """
        from photondata.connectors.polygon import PolygonConnector
        if not isinstance(connector, PolygonConnector):
            return None, syms
        today = pd.Timestamp(end_str)
        cutoff = today - pd.Timedelta(days=self._GROUPED_MAX_GAP_DAYS)
        # Collect per-symbol metadata: which (tf, adj) combos + end dates
        sym_meta = {}  # sym -> [(tf, adj, adj_key, entry_dict, end_ts)]
        for sym in syms:
            sym_state = state.get(sym, {})
            entries = []
            for tf in daily_tfs:
                for adj in (True, False):
                    adj_key = "adjusted" if adj else "raw"
                    entry = sym_state.get(tf, {}).get(adj_key)
                    if entry is None:
                        continue
                    end_val = parse_date(entry.get("end"))
                    if end_val is None:
                        continue
                    entries.append((tf, adj, adj_key, entry, pd.Timestamp(end_val).normalize()))
            if entries:
                sym_meta[sym] = entries
        if not sym_meta:
            return None, syms
        # Split: symbols with small gap → grouped, large gap → per-symbol
        grouped_syms = [s for s, ents in sym_meta.items()
                        if all(e[4] >= cutoff for e in ents)]
        fallback_syms = [s for s in syms if s not in set(grouped_syms)]
        if len(grouped_syms) < self._GROUPED_MIN_SYMBOLS:
            return None, syms
        # Date range to fetch
        earliest_end = min(e[4] for s in grouped_syms for e in sym_meta[s])
        # A session's grouped bars stay preliminary for some hours after the close (2026-11-12: bars fetched at
        # 20:00 New York differed from the final ones for ~95% of names), so the newest stored session is fetched
        # again and a stored raw bar the provider now reports differently is rewritten.
        # Only closed sessions: before the close (or after midnight New York) today's session has no final bar
        # yet, and counting it as expected failed every name (2026-11-13, a 00:30 New York run: 9,860 failures).
        from photondata.sessions import last_closed_us_equity_session
        dates_to_fetch = pd.bdate_range(earliest_end, min(today, last_closed_us_equity_session()))
        if len(dates_to_fetch) == 0:
            result = {"success": len(grouped_syms), "failed": 0, "failed_symbols": []}
            if detailed:
                result["failure_reasons"] = {}
            return result, fallback_syms
        # Determine which adj variants are needed
        need_adj = any(adj for s in grouped_syms for (_, adj, *_) in sym_meta[s])
        need_raw = any(not adj for s in grouped_syms for (_, adj, *_) in sym_meta[s])
        adj_flags = ([True] if need_adj else []) + ([False] if need_raw else [])
        n_calls = len(dates_to_fetch) * len(adj_flags)
        log.info("Grouped daily update: %d symbols, %d API calls (%s..%s), "
                 "%d symbols per-symbol fallback",
                 len(grouped_syms), n_calls,
                 dates_to_fetch[0].date(), dates_to_fetch[-1].date(), len(fallback_syms))
        # Fetch grouped data for all dates
        sym_set_upper = {s.upper() for s in grouped_syms}
        grouped_cache = {}  # (date_str, adj_bool) -> DataFrame
        fetch_failures: dict[tuple[str, bool], str] = {}
        for dt in dates_to_fetch:
            ds = str(dt.date())
            for adj in adj_flags:
                try:
                    gdf = connector.grouped_daily(ds, adjusted=adj)
                    if not gdf.empty:
                        gdf = gdf[gdf["symbol"].isin(sym_set_upper)]
                    grouped_cache[(ds, adj)] = gdf if not gdf.empty else pd.DataFrame()
                except Exception as exc:
                    if not detailed:
                        log.warning("Grouped daily %s adj=%s failed: %s", ds, adj, exc)
                    fetch_failures[(ds, adj)] = _failure_reason(exc)
                    grouped_cache[(ds, adj)] = pd.DataFrame()
        # Distribute to symbols and upsert (parallelized for disk I/O)
        state_updates, success, failed, failed_syms_out = [], 0, 0, []
        failure_reasons: dict[str, str] = {}
        held_gaps, accepted_gaps = [], []

        def _upsert_sym(sym):
            local_updates, ok, reasons = [], True, []
            for tf, adj, adj_key, entry, sym_end_ts in sym_meta[sym]:
                frames = []
                missing = []
                for dt in dates_to_fetch:
                    if dt < sym_end_ts or (dt == sym_end_ts and adj):
                        # The adjusted lane keeps its stored bar: the adjusted refresh compares it with the
                        # provider's to find corporate actions, and a rewritten bar would hide a split.
                        continue
                    if dt == sym_end_ts:  # the stored raw session again: rewrite it only where it changed
                        if (str(dt.date()), adj) in fetch_failures:
                            log.warning("Grouped refetch of %s for %s failed; its stored bar stays", dt.date(), sym)
                            continue
                        gdf = grouped_cache.get((str(dt.date()), adj))
                        rows = gdf[gdf["symbol"] == sym.upper()] if gdf is not None and not gdf.empty else gdf
                        if rows is not None and not rows.empty and self._stored_bar_differs(
                                source, sym, tf, adj, dt, rows):
                            frames.append(rows)
                        continue
                    if not _has_expected_equity_session(
                        dt, dt, start_exclusive=False
                    ):
                        continue
                    fetch_reason = fetch_failures.get((str(dt.date()), adj))
                    if fetch_reason is not None:
                        reasons.append(
                            f"{tf}/{adj_key} {dt.date()}: {fetch_reason}"
                        )
                        ok = False
                        missing.append(dt)
                        continue
                    gdf = grouped_cache.get((str(dt.date()), adj))
                    if gdf is None or gdf.empty:
                        reasons.append(
                            f"No data returned for {sym}/{tf}/{adj_key} "
                            f"on expected session {dt.date()}"
                        )
                        ok = False
                        missing.append(dt)
                        continue
                    sym_rows = gdf[gdf["symbol"] == sym.upper()]
                    if not sym_rows.empty:
                        frames.append(sym_rows)
                    else:
                        reasons.append(
                            f"No data returned for {sym}/{tf}/{adj_key} "
                            f"on expected session {dt.date()}"
                        )
                        ok = False
                        missing.append(dt)
                if not frames:
                    continue
                df = _drop_unfinished_daily(pd.concat(frames, ignore_index=True), source)
                if df.empty:
                    continue
                covered = _state_covered_times(pd.to_datetime(df["time"]), missing,
                                               f"{sym}/{tf}/{adj_key}", held_gaps, accepted_gaps)
                try:
                    self._store.upsert_symbol(source, sym, df, tf, adj)
                    if not covered.empty:
                        local_updates.append((sym, tf, adj, entry.get("start", _DEFAULT_START),
                                              str(covered.max())))
                except Exception as exc:
                    if not detailed:
                        log.warning("Grouped upsert %s/%s/%s: %s", sym, tf, adj_key, exc)
                    reasons.append(_failure_reason(exc))
                    ok = False
            reason = "; ".join(dict.fromkeys(reasons)) if reasons else None
            return ok, local_updates, reason

        workers = min(8, len(grouped_syms))
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {pool.submit(_upsert_sym, s): s for s in grouped_syms}
            for f in as_completed(futures):
                sym = futures[f]
                try:
                    ok, updates, reason = f.result()
                    state_updates.extend(updates)
                    if ok:
                        success += 1
                    else:
                        failed += 1
                        failed_syms_out.append(sym)
                        failure_reasons[sym] = reason or "Update failed"
                except Exception as exc:
                    failed += 1
                    failed_syms_out.append(sym)
                    failure_reasons[sym] = _failure_reason(exc)
        self._apply_state_updates(source, state_updates)
        _log_daily_gaps("Grouped daily update", held_gaps, accepted_gaps)
        result = {"success": success, "failed": failed, "failed_symbols": failed_syms_out}
        if detailed:
            result["failure_reasons"] = {
                symbol: failure_reasons.get(symbol, "Update failed")
                for symbol in failed_syms_out
            }
        return result, fallback_syms

    def _update_daily_via_alpaca_bulk(self, syms, state, connector, daily_tfs,
                                      end_str, source, *, detailed: bool = False):
        """Alpaca bulk fast-path for daily updates via download_bars_multi.
        Returns (result_dict, fallback_syms, inactive_syms), or
        (None, syms, []) if not applicable.
        """
        if not hasattr(connector, "download_bars_multi"):
            return None, syms, []
        today = pd.Timestamp(end_str)
        cutoff = today - pd.Timedelta(days=self._ALPACA_BULK_MAX_GAP_DAYS)
        from photondata.sessions import last_closed_us_equity_session
        closed_end = min(today, last_closed_us_equity_session())  # today's session is expected only once closed
        sym_meta = {}
        for sym in syms:
            sym_state = state.get(sym, {})
            entries = []
            for tf in daily_tfs:
                for adj in (True, False):
                    adj_key = "adjusted" if adj else "raw"
                    entry = sym_state.get(tf, {}).get(adj_key)
                    if entry is None:
                        continue
                    end_val = parse_date(entry.get("end"))
                    if end_val is None:
                        continue
                    entries.append((tf, adj, adj_key, entry, pd.Timestamp(end_val).normalize()))
            if entries:
                sym_meta[sym] = entries
        if not sym_meta:
            return None, syms, []
        grouped_syms = [s for s, ents in sym_meta.items()
                        if all(e[4] >= cutoff for e in ents)]
        inactive_syms = [s for s, ents in sym_meta.items()
                         if all(e[4] < cutoff for e in ents)]
        handled_syms = set(grouped_syms) | set(inactive_syms)
        fallback_syms = [s for s in syms if s not in handled_syms]
        if len(grouped_syms) < self._GROUPED_MIN_SYMBOLS:
            if not inactive_syms:
                return None, syms, []
            result = {"success": 0, "failed": 0, "failed_symbols": []}
            if detailed:
                result["failure_reasons"] = {}
            fallback_syms = [s for s in syms if s not in set(inactive_syms)]
            return result, fallback_syms, inactive_syms
        need_adj = any(adj for s in grouped_syms for (_, adj, *_) in sym_meta[s])
        need_raw = any(not adj for s in grouped_syms for (_, adj, *_) in sym_meta[s])
        adj_flags = ([True] if need_adj else []) + ([False] if need_raw else [])
        bulk_cache = {}  # adj_bool -> DataFrame
        bulk_failures: dict[str, list[str]] = {}
        for adj in adj_flags:
            symbols_by_start = {}
            for sym in grouped_syms:
                end_dates = [e[4] for e in sym_meta[sym] if e[1] == adj]
                if not end_dates:
                    continue
                start_str = str((min(end_dates) + pd.Timedelta(days=1)).date())
                if pd.Timestamp(start_str) <= today:
                    symbols_by_start.setdefault(start_str, []).append(sym)
            groups = sorted(symbols_by_start.items())
            group_summary = ", ".join(
                f"{start}:{len(group_syms)}" for start, group_syms in groups)
            log.info("Alpaca bulk daily adj=%s: %d symbols in %d groups (%s), "
                     "%d symbols per-symbol fallback",
                     adj, sum(len(group_syms) for _, group_syms in groups),
                     len(groups), group_summary, len(fallback_syms))
            frames = []
            for start_str, group_syms in groups:
                try:
                    df = connector.download_bars_multi(
                        group_syms, daily_tfs[0],
                        start=start_str, end=end_str, adjusted=adj)
                    connector_failures = df.attrs.get(
                        "_flexdata_failed_symbols", {}
                    )
                    for symbol, reason in connector_failures.items():
                        if symbol in {s.upper() for s in group_syms}:
                            bulk_failures.setdefault(symbol, []).append(
                                f"{daily_tfs[0]}/"
                                f"{'adjusted' if adj else 'raw'}: {reason}"
                            )
                    if not df.empty:
                        frames.append(df)
                except Exception as exc:
                    if not detailed:
                        log.warning("Alpaca bulk daily adj=%s start=%s failed: %s",
                                    adj, start_str, exc)
                    reason = _failure_reason(exc)
                    for symbol in group_syms:
                        bulk_failures.setdefault(symbol, []).append(
                            f"{daily_tfs[0]}/"
                            f"{'adjusted' if adj else 'raw'}: {reason}"
                        )
            bulk_cache[adj] = (pd.concat(frames, ignore_index=True)
                               if frames else pd.DataFrame())
        state_updates, success, failed, failed_syms_out = [], 0, 0, []
        failure_reasons: dict[str, str] = {}
        held_gaps, accepted_gaps = [], []

        def _upsert_sym(sym):
            reasons = list(bulk_failures.get(sym, []))
            local_updates, ok = [], not reasons
            for tf, adj, adj_key, entry, sym_end_ts in sym_meta[sym]:
                bdf = bulk_cache.get(adj)
                if bdf is None or bdf.empty:
                    if _has_expected_equity_session(
                        sym_end_ts, closed_end, start_exclusive=True
                    ):
                        reasons.append(
                            f"No data returned for {sym}/{tf}/{adj_key} "
                            "in expected session window"
                        )
                        ok = False
                    continue
                sym_rows = bdf[bdf["symbol"] == sym.upper()]
                if sym_rows.empty:
                    if _has_expected_equity_session(
                        sym_end_ts, closed_end, start_exclusive=True
                    ):
                        reasons.append(
                            f"No data returned for {sym}/{tf}/{adj_key} "
                            "in expected session window"
                        )
                        ok = False
                    continue
                sym_time = pd.to_datetime(sym_rows["time"])
                new_rows = _drop_unfinished_daily(sym_rows[sym_time > sym_end_ts], source)
                if new_rows.empty:
                    continue
                times = pd.to_datetime(new_rows["time"])
                # A session omitted before the last returned one would be skipped for good:
                # keep state before a recent one so the next syncs ask for it again.
                covered = _state_covered_times(times, _missing_equity_sessions(sym_end_ts, times),
                                               f"{sym}/{tf}/{adj_key}", held_gaps, accepted_gaps)
                try:
                    self._store.upsert_symbol(source, sym, new_rows, tf, adj)
                    if not covered.empty:
                        local_updates.append((sym, tf, adj, entry.get("start", _DEFAULT_START),
                                              str(covered.max())))
                except Exception as exc:
                    if not detailed:
                        log.warning("Alpaca bulk upsert %s/%s/%s: %s", sym, tf, adj_key, exc)
                    reasons.append(_failure_reason(exc))
                    ok = False
            reason = "; ".join(dict.fromkeys(reasons)) if reasons else None
            return ok, local_updates, reason

        workers = min(8, len(grouped_syms))
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {pool.submit(_upsert_sym, s): s for s in grouped_syms}
            for f in as_completed(futures):
                sym = futures[f]
                try:
                    ok, updates, reason = f.result()
                    state_updates.extend(updates)
                    if ok:
                        success += 1
                    else:
                        failed += 1
                        failed_syms_out.append(sym)
                        failure_reasons[sym] = reason or "Update failed"
                except Exception as exc:
                    failed += 1
                    failed_syms_out.append(sym)
                    failure_reasons[sym] = _failure_reason(exc)
        self._apply_state_updates(source, state_updates)
        _log_daily_gaps("Alpaca bulk daily update", held_gaps, accepted_gaps)
        result = {"success": success, "failed": failed, "failed_symbols": failed_syms_out}
        if detailed:
            result["failure_reasons"] = {
                symbol: failure_reasons.get(symbol, "Update failed")
                for symbol in failed_syms_out
            }
        return result, fallback_syms, inactive_syms

    def _update_equities_databento(self, syms, state, timeframe, max_workers,
                                   source_opts: Optional[dict] = None) -> dict:
        """Refetch databento/equities lanes from their stored end; replace_span keeps older bars.

        Uses the store's recorded adjustment source, adjustment type and dataset; caller opts override them.
        """
        meta = self._store.read_meta(self._EQUITIES_DATABENTO_SOURCE)
        source_opts = {**{k: meta[k] for k in ("adjustment_source", "adjustment_type", "dataset")
                          if meta.get(k)},
                       **(source_opts or {})}
        ends_by_tf: dict[str, dict[str, str]] = {}
        failure_reasons: dict[str, str] = {}
        for sym in syms:
            # BBO lanes need source_opts={"enhanced": True}; a plain update leaves them alone.
            tfs = [timeframe] if timeframe else [tf for tf in state.get(sym, {}) if tf != "1m_bbo"]
            found = False
            for tf in tfs:
                lanes = state.get(sym, {}).get(tf, {})
                end = (lanes.get("raw") or lanes.get("adjusted") or {}).get("end")
                if end:
                    ends_by_tf.setdefault(tf, {})[sym] = end
                    found = True
            if not found:
                failure_reasons[sym] = "No existing local state"
        outcomes = [{"failure_reasons": failure_reasons}]
        for tf, ends in ends_by_tf.items():
            start = str(min(pd.Timestamp(e) for e in ends.values()).date())
            outcomes.append(self._download_equities_databento(
                sorted(ends), start=start, end=None, timeframe=tf,
                max_workers=max_workers, source_opts=source_opts))
        return _merge_sync_outcomes(syms, outcomes)

    def _dead_daily_names(self, connector, state, syms, daily_tfs, end_str):
        """Split long-stale names for a source-wide daily update into (dead, trading_again).

        Long-stale: the newest stored daily bar (any lane) is older than _INACTIVE_DAYS. Such a name is dead unless
        the provider's whole-market data for the last closed session has a bar for it: Polygon's grouped daily,
        EODHD's bulk last day, Alpaca's multi-symbol bars. A per-symbol request for a dead name finds nothing new
        (2026-11-14: ~7,600 delisted Polygon names asked one by one every night, 1 h 40 min). A name that trades
        again keeps its update. When the provider has no such call or the call fails, nothing is skipped.
        """
        cut = pd.Timestamp(end_str) - pd.Timedelta(days=self._INACTIVE_DAYS)
        stale = []
        for sym in syms:
            ends = [parse_date(lane.get("end")) for tf in daily_tfs
                    for lane in state.get(sym, {}).get(tf, {}).values() if isinstance(lane, dict)]
            ends = [pd.Timestamp(e).normalize() for e in ends if e is not None]
            if ends and max(ends) < cut:
                stale.append(sym)
        if not stale:
            return [], set()
        from photondata.connectors.polygon import PolygonConnector
        from photondata.sessions import last_closed_us_equity_session
        session = str(pd.Timestamp(last_closed_us_equity_session()).date())
        try:
            if isinstance(connector, PolygonConnector):
                traded = connector.grouped_daily(session, adjusted=False)
            elif hasattr(connector, "download_daily_snapshot_multi"):
                traded = connector.download_daily_snapshot_multi(stale, session, adjusted=False)
            elif hasattr(connector, "download_bars_multi"):
                traded = connector.download_bars_multi(stale, "1d", start=session, end=session, adjusted=False)
            else:
                return [], set()
        except Exception as exc:
            log.warning("Daily update: whole-market check for %d long-stale names failed, none skipped: %s",
                        len(stale), _failure_reason(exc))
            return [], set()
        if isinstance(connector, PolygonConnector) and (traded is None or traded.empty):
            return [], set()  # an empty whole-market answer (holiday, not yet published) says nothing
        seen = set() if traded is None or traded.empty or "symbol" not in traded.columns else \
            set(traded["symbol"].astype(str).str.upper())
        back = {s for s in stale if s.upper() in seen}
        return [s for s in stale if s not in back], back

    def update(self, symbols=None, *, timeframe=None,
               adjusted_mode: str = "redownload",
               max_workers: int = 8, source: Optional[str] = None,
               use_grouped: bool = True,
               detailed: bool = False, market: Optional[str] = None) -> dict:
        """Update existing local data with latest bars.
        When use_grouped=True (default) and source is Polygon, uses the grouped daily
        endpoint for recent gaps (≤5 days). This upserts new bars instead of full
        redownload, even for adjusted data. Pass use_grouped=False to force per-symbol
        behaviour (needed for periodic full adjusted recalculation).
        """
        _reject_yahoo_futures_market(source, market)
        _reject_ibkr_intraday(source, timeframe)
        if market is not None:
            raise TypeError("update() got an unexpected keyword argument 'market'")
        if adjusted_mode not in {"redownload", "upsert"}:
            raise ValueError("adjusted_mode must be 'redownload' or 'upsert'")
        if source is None:
            source = _default_price_source(symbols)
        source = self._resolve_source(source, None)
        state = self._store.read_state(source)
        if symbols is not None:
            syms = normalize_symbols(symbols)
        else:
            syms = exclude_sync_conflict_artifacts(
                state.keys(), context=f"automatic update state for {source}",
            )
        if not syms:
            log.info("No symbols to update")
            result = {"success": 0, "failed": 0, "failed_symbols": []}
            if detailed:
                result["failure_reasons"] = {}
            return result
        if source == self._EQUITIES_DATABENTO_SOURCE:
            return self._update_equities_databento(syms, state, timeframe, max_workers)
        timeframes = [timeframe] if timeframe else list({
            tf for sym in syms for tf in state.get(sym, {})
        })
        has_intraday = any(not is_daily_timeframe(tf) for tf in timeframes)
        if has_intraday:
            if self._is_non_us_source(source):
                raise ValueError(
                    f"Intraday updates are not supported for non-US source {source!r}. "
                    "Use daily timeframe until exchange calendar/timezone handling is implemented."
                )
            self._store.assert_can_write_intraday_utc(source)
        if not has_intraday or source == "yahoo":
            connector = self._get_connector(source)
        else:
            spec, opts = self._connector_kwargs(source)
            opts = {**opts, "filter_us_regular_hours": False}
            connector = get_connector(spec.provider, **opts)
        success, failed, failed_syms = 0, 0, []
        failure_reasons: dict[str, str] = {}
        skipped_inactive: list[str] = []
        state_updates: list[tuple] = []
        start_caps: dict = {}  # One worker per symbol.
        end_str = str(pd.Timestamp.now("US/Eastern").date())

        # ── Grouped fast-path for daily Polygon updates ──
        # Only used when ALL timeframes are daily; mixed daily+intraday
        # falls through to per-symbol to avoid skipping intraday updates.
        all_daily = not has_intraday
        daily_tfs = timeframes if all_daily else []
        # source-wide passes only: a name asked for by name is always fetched
        dead, trading_again = (self._dead_daily_names(connector, state, syms, daily_tfs, end_str)
                               if all_daily and symbols is None else ([], set()))
        if dead:
            log.info("%s update: skipped %d inactive symbols (stale >%dd)", source, len(dead), self._INACTIVE_DAYS)
            skip = set(dead)
            syms = [s for s in syms if s not in skip]
        remaining_syms = list(syms)
        if (use_grouped and all_daily
                and len(syms) >= self._GROUPED_MIN_SYMBOLS):
            if source == "polygon":
                grouped_args = (syms, state, connector, daily_tfs, end_str, source)
                if detailed:
                    grouped_res, fallback = self._update_daily_via_grouped(
                        *grouped_args, detailed=True)
                else:
                    grouped_res, fallback = self._update_daily_via_grouped(*grouped_args)
            elif source == "alpaca" and hasattr(connector, "download_bars_multi"):
                grouped_args = (syms, state, connector, daily_tfs, end_str, source)
                if detailed:
                    grouped_res, fallback, skipped_inactive = self._update_daily_via_alpaca_bulk(
                        *grouped_args, detailed=True)
                else:
                    grouped_res, fallback, skipped_inactive = self._update_daily_via_alpaca_bulk(
                        *grouped_args)
            else:
                grouped_res, fallback = None, list(syms)
            if grouped_res is not None:
                # the Alpaca bulk path skips every name stale >90d; one that trades again goes per-symbol
                fallback = list(fallback) + [s for s in skipped_inactive if s in trading_again]
                skipped_inactive = [s for s in skipped_inactive if s not in trading_again]
                if skipped_inactive:
                    log.info("alpaca update: skipped %d inactive symbols (stale >90d)",
                             len(skipped_inactive))
                success += grouped_res["success"]
                failed += grouped_res["failed"]
                failed_syms.extend(grouped_res["failed_symbols"])
                failure_reasons.update(grouped_res.get("failure_reasons") or {})
                remaining_syms = fallback
                if not remaining_syms and not has_intraday:
                    result = {"success": success, "failed": failed, "failed_symbols": failed_syms}
                    if detailed:
                        result["failure_reasons"] = {
                            symbol: failure_reasons.get(symbol, "Update failed")
                            for symbol in failed_syms
                        }
                        if dead or skipped_inactive:
                            result["skipped_inactive"] = dead + skipped_inactive
                    return result

        # ── Per-symbol path (original behaviour, for remaining/fallback) ──
        def _df_bounds(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
            t = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
            return pd.Timestamp(t.min()), pd.Timestamp(t.max())

        held_gaps, accepted_gaps = [], []
        ibkr = resolve_source_spec(source).provider == "ibkr"
        yahoo_kinds = _yahoo_symbol_kinds(source, remaining_syms)
        yahoo_sessions = (_get_yahoo_futures_calendar().sessions
                          if any(kind in _YAHOO_FUTURE_KINDS for kind in yahoo_kinds.values())
                          and any(is_daily_timeframe(tf) for tf in timeframes) else None)

        def _update_one(sym):
            ok = True
            attempted = False
            local_updates: list[tuple] = []
            reasons = []
            yahoo_kind = yahoo_kinds.get(sym, "equity")
            sessions = yahoo_sessions if yahoo_kind in _YAHOO_FUTURE_KINDS else None
            # IBKR always rewrites both daily lanes: its raw bars are on today's split basis too.
            redownload = (adjusted_mode == "redownload" or ibkr) and yahoo_kind == "equity"
            rename_start = (self._rename_refresh_start(source, sym, connector)
                            if redownload and
                            any(is_daily_timeframe(tf) for tf in timeframes) else None)
            for tf in timeframes:
                is_daily = is_daily_timeframe(tf)
                lanes = state.get(sym, {}).get(tf, {})
                paired = is_daily and yahoo_kind != "equity"
                paired_payload = None
                if paired and lanes:
                    raw = lanes.get("raw", {})
                    adjusted = lanes.get("adjusted", {})
                    if any(raw.get(bound) != adjusted.get(bound) for bound in ("start", "end")):
                        attempted = True
                        starts = [lane["start"] for lane in (raw, adjusted) if lane.get("start")]
                        first = min(starts, key=pd.Timestamp) if starts else _DEFAULT_START
                        try:
                            df = connector.download_bars(sym, tf, first, end_str, True)
                            reason = df.attrs.get("_flexdata_failed_symbols", {}).get(sym.upper())
                            if reason or (df.empty and not df.attrs.get("flexdata_not_final")):
                                raise ValueError(reason or f"No data returned for {sym}/{tf}")
                            if not df.empty:
                                local_updates.extend(self._write_yahoo_daily_refresh(sym, tf, df, paired=True))
                        except Exception as exc:
                            reasons.append(_failure_reason(exc))
                            ok = False
                        continue
                # A daily adjusted redownload rewrites the whole history. With a raw lane, update raw first
                # and redownload adjusted only when raw got new bars or adjusted is behind raw: a delisted
                # or halted name then costs one small request instead of a full history every run.
                # IBKR raw history is also on today's split basis, so both lanes are rewritten.
                gate = is_daily and redownload and not ibkr and "raw" in lanes and "adjusted" in lanes
                adj_variants = ([False, True] if gate else [True, False]) if is_daily else [False]
                raw_new = False
                for adj in adj_variants:
                    adj_key = "adjusted" if adj else "raw"
                    sym_state = lanes.get(adj_key)
                    if sym_state is None:
                        continue
                    attempted = True
                    if adj and gate and not raw_new:
                        raw_end, adj_end = parse_date(lanes["raw"].get("end")), parse_date(sym_state.get("end"))
                        if raw_end is not None and adj_end is not None and adj_end >= raw_end:
                            continue
                    try:
                        if redownload and (adj or (is_daily and ibkr)):
                            start_str = _format_bound_for_connector(sym_state.get("start"), default=_DEFAULT_START)
                            if rename_start:
                                start_str = rename_start
                            df = connector.download_bars(sym, tf, start_str, end_str, adj)
                            connector_failures = df.attrs.get(
                                "_flexdata_failed_symbols", {}
                            )
                            if sym.upper() in connector_failures:
                                reasons.append(connector_failures[sym.upper()])
                                ok = False
                                continue
                            if not df.empty:
                                df = _drop_unfinished_daily(df, source, sym)
                                if rename_start:
                                    t = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
                                    df = df.loc[t >= pd.Timestamp(rename_start)]
                                if not df.empty and ibkr and not rename_start:
                                    # A whole-lane rewrite from a short reply would drop stored history.
                                    first, last = (t.normalize() for t in _df_bounds(df))
                                    stored_first = pd.Timestamp(sym_state["start"]).normalize()
                                    stored_last = pd.Timestamp(sym_state["end"]).normalize()
                                    if first > stored_first or last < stored_last:
                                        reasons.append(f"{sym}/{tf}/{adj_key}: IBKR reply covers {first.date()} to "
                                                       f"{last.date()}, less than the stored {stored_first.date()} to "
                                                       f"{stored_last.date()}; stored lane kept")
                                        ok = False
                                        continue
                                if not df.empty:
                                    if source in ("alpaca", "polygon") and not rename_start:
                                        df = self._with_older_sessions(source, sym, tf, df)
                                    cap = df.attrs.pop("flexdata_capped", None)
                                    if source == "yahoo" and not rename_start:
                                        local_updates.extend(self._write_yahoo_daily_refresh(sym, tf, df))
                                        continue
                                    if rename_start:
                                        actual_start, actual_end = self._store.replace_span(source, sym, df, tf, adj)
                                    else:
                                        self._store.write_symbol(source, sym, df, tf, adj)
                                        actual_start, actual_end = _df_bounds(df)
                                    if cap:
                                        start_caps[sym, tf, adj] = cap
                                    local_updates.append((sym, tf, adj, str(actual_start), str(actual_end)))
                            elif _has_expected_equity_session(
                                sym_state.get("start", _DEFAULT_START), end_str,
                                start_exclusive=False,
                            ):
                                reasons.append(
                                    f"No data returned for {sym}/{tf}/{adj_key}"
                                )
                                ok = False
                        else:
                            last_end = sym_state.get("end", _DEFAULT_START)
                            if not is_daily:
                                try:
                                    last_end_utc = pd.Timestamp(last_end).tz_localize("UTC")
                                    last_end = (last_end_utc if source == "yahoo" else
                                                last_end_utc.tz_convert("US/Eastern").date().isoformat())
                                except Exception:
                                    last_end = _DEFAULT_START
                            if paired_payload is None:
                                df = connector.download_bars(sym, tf, _format_bound_for_connector(last_end, default=_DEFAULT_START), end_str, adj)
                                if paired:
                                    paired_payload = df
                            else:
                                df = paired_payload
                            connector_failures = df.attrs.get(
                                "_flexdata_failed_symbols", {}
                            )
                            if sym.upper() in connector_failures:
                                reasons.append(connector_failures[sym.upper()])
                                ok = False
                                continue
                            if not df.empty and is_daily:
                                df = _drop_unfinished_daily(df, source, sym)
                                if rename_start:
                                    t = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
                                    df = df.loc[t >= pd.Timestamp(rename_start)]
                                if df.empty:   # only the unfinished session came back
                                    continue
                            if not df.empty:
                                old_start = parse_date(sym_state.get("start", _DEFAULT_START))
                                old_end = parse_date(sym_state.get("end", _DEFAULT_START))
                                if gate and not adj and old_end is not None:
                                    # The request starts at the last stored bar: new raw data is a later bar or
                                    # a correction of that one, and either needs the adjusted history again.
                                    t = pd.DatetimeIndex(pd.to_datetime(df["time"] if "time" in df.columns else df.index))
                                    later = t.normalize() > pd.Timestamp(old_end).normalize()
                                    at_end = df[t.normalize() == pd.Timestamp(old_end).normalize()]
                                    raw_new = raw_new or bool(later.any()) or (
                                        not at_end.empty and self._stored_bar_differs(
                                            source, sym, tf, False, pd.Timestamp(old_end), at_end))
                                cap = df.attrs.pop("flexdata_capped", None)
                                self._store.upsert_symbol(source, sym, df, tf, adj)
                                actual_start, actual_end = _df_bounds(df)
                                if is_daily and not self._is_non_us_source(source):
                                    times = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
                                    covered = _state_covered_times(
                                        times, _missing_equity_sessions(last_end, times, sessions),
                                        f"{sym}/{tf}/{adj_key}", held_gaps, accepted_gaps, sessions)
                                    actual_end = covered.max() if not covered.empty else None
                                merged_start = min(x for x in [old_start, actual_start] if x is not None)
                                merged_end = max(x for x in [old_end, actual_end] if x is not None)
                                local_updates.append((
                                    sym, tf, adj, str(merged_start), str(merged_end)
                                ))
                                if cap:
                                    start_caps[sym, tf, adj] = cap
                            elif not df.attrs.get("flexdata_not_final") and _has_expected_equity_session(
                                last_end, end_str, start_exclusive=True
                            ):
                                reasons.append(
                                    f"No data returned for {sym}/{tf}/{adj_key} "
                                    "in expected session window"
                                )
                                ok = False
                    except Exception as e:
                        if not detailed:
                            log.warning("Update failed for %s/%s/%s: %s", sym, tf, adj_key, e)
                        reasons.append(_failure_reason(e))
                        ok = False
            if not attempted:
                if not detailed:
                    log.warning("No existing local state to update for symbol %s", sym)
                reasons.append("No existing local state")
                ok = False
            reason = "; ".join(dict.fromkeys(reasons)) if reasons else None
            return ok, local_updates, reason

        if remaining_syms:
            workers = min(max_workers, len(remaining_syms))
            with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
                futures = {pool.submit(_update_one, s): s for s in remaining_syms}
                for f in _tqdm(as_completed(futures), total=len(futures), desc="Updating", disable=not self._show_progress):
                    sym = futures[f]
                    try:
                        ok, updates, reason = f.result()
                        state_updates.extend(updates)
                        if ok:
                            success += 1
                        else:
                            failed += 1
                            failed_syms.append(sym)
                            failure_reasons[sym] = reason or "Update failed"
                    except Exception as exc:
                        failed += 1
                        failed_syms.append(sym)
                        failure_reasons[sym] = _failure_reason(exc)
            self._apply_state_updates(source, state_updates, start_caps=start_caps, requested_end=end_str)
            _log_daily_gaps("Daily update", held_gaps, accepted_gaps)
            if any(not is_daily_timeframe(tf) for _, tf, *_ in state_updates):
                self._store.set_intraday_time_basis_utc(source)
        result = {"success": success, "failed": failed, "failed_symbols": failed_syms}
        if start_caps:
            result["capped"] = _start_caps_by_symbol(start_caps)
        if detailed:
            result["failure_reasons"] = {
                symbol: failure_reasons.get(symbol, "Update failed")
                for symbol in failed_syms
            }
            if dead or skipped_inactive:
                result["skipped_inactive"] = dead + skipped_inactive
        return result

    # ── TICKER STITCHING ───────────────────────────────────────────────

    def download_aliases(self, symbols=None, *, source: str = "polygon",
                         start=None, end=None, timeframe: str = "1d",
                         max_workers: int = 8) -> dict:
        """Download historical alias tickers from the rename map."""
        rmap = self._store.read_rename_map(source)
        if symbols:
            entries = {s: rmap[s] for s in normalize_symbols(symbols) if s in rmap}
        else:
            entries = rmap
        alias_tickers: set[str] = set()
        for canonical, segments in entries.items():
            for seg in segments:
                if seg["ticker"] != canonical:
                    alias_tickers.add(seg["ticker"])
        if not alias_tickers:
            log.info("No alias tickers to download")
            return {"downloaded": [], "skipped": [], "failed": []}
        downloaded, skipped, failed = [], [], []
        for alias in sorted(alias_tickers):
            path = self._store._symbol_path(source, timeframe, False, alias)
            if path.exists():
                skipped.append(alias)
                continue
            try:
                result = self.download(alias, start=start, end=end, timeframe=timeframe,
                                       max_workers=1, source=source)
                if result.get("success", 0) > 0:
                    downloaded.append(alias)
                else:
                    failed.append(alias)
            except Exception as e:
                log.warning("download_aliases: failed for %s: %s", alias, e)
                failed.append(alias)
        log.info("download_aliases: downloaded=%s skipped=%s failed=%s",
                 downloaded, skipped, failed)
        return {"downloaded": downloaded, "skipped": skipped, "failed": failed}

    def stitch_renames(self, symbols=None, *, source: str = "polygon") -> dict:
        """Physically merge alias data into canonical parquets per the rename map."""
        rmap = self._store.read_rename_map(source)
        if symbols:
            entries = {s: rmap[s] for s in normalize_symbols(symbols) if s in rmap}
        else:
            entries = rmap
        if not entries:
            log.info("stitch_renames: no entries in rename map")
            return {"stitched": [], "skipped": [], "warnings": []}
        # Discover timeframe+adj pairs on disk
        bars_root = self._store._source_dir(source) / "bars"
        tf_adj_pairs: list[tuple[str, bool]] = []
        if bars_root.exists():
            for tf_dir in sorted(bars_root.iterdir()):
                if not tf_dir.is_dir():
                    continue
                for adj_name in ("raw", "adjusted"):
                    if (tf_dir / adj_name).exists():
                        tf_adj_pairs.append((tf_dir.name, adj_name == "adjusted"))
        if not tf_adj_pairs:
            log.info("stitch_renames: no timeframe dirs found")
            return {"stitched": [], "skipped": [], "warnings": []}
        # Ensure raw is processed before adjusted within each timeframe
        tf_adj_pairs.sort(key=lambda x: (x[0], x[1]))
        stitched, skipped_list, warnings = [], [], []
        for canonical, segments in entries.items():
            alias_tickers = {seg["ticker"] for seg in segments} - {canonical}
            if not alias_tickers:
                skipped_list.append(canonical)
                continue
            # Idempotency guard: only stitch if alias parquets exist on disk
            any_alias_on_disk = any(
                self._store._symbol_path(source, tf, adj, alias).exists()
                for alias in alias_tickers
                for tf, adj in tf_adj_pairs
            )
            if not any_alias_on_disk:
                log.info("%s: no alias parquets found, skipping (already stitched or not downloaded)",
                         canonical)
                skipped_list.append(canonical)
                continue
            log.info("Stitching %s (aliases: %s)", canonical, sorted(alias_tickers))
            succeeded_pairs: list[tuple[str, bool]] = []
            for tf, adj in tf_adj_pairs:
                try:
                    self._stitch_one(source, canonical, segments, tf, adj)
                    succeeded_pairs.append((tf, adj))
                except Exception as e:
                    msg = f"{canonical}/{tf}/{'adjusted' if adj else 'raw'}: {e}"
                    log.warning("stitch_renames: %s", msg)
                    warnings.append(msg)
            # Update state.json
            self._stitch_update_state(source, canonical, segments, succeeded_pairs)
            # Delete alias parquets only for succeeded pairs
            for alias in alias_tickers:
                for tf, adj in succeeded_pairs:
                    p = self._store._symbol_path(source, tf, adj, alias)
                    if p.exists():
                        p.unlink()
                        log.info("Deleted alias parquet: %s", p)
            stitched.append(canonical)
        result = {"stitched": stitched, "skipped": skipped_list, "warnings": warnings}
        log.info("stitch_renames complete: %s", result)
        return result

    def _stitch_one(self, source: str, canonical: str, segments: list[dict],
                    timeframe: str, adjusted: bool):
        """Stitch segments for one canonical symbol / timeframe / adj variant."""
        with self._store.file_lock(source, self._store._symbol_path(source, timeframe, adjusted, canonical)):
            parts: list[pd.DataFrame] = []
            for seg in segments:
                ticker = seg["ticker"]
                path = self._store._symbol_path(source, timeframe, adjusted, ticker)
                if not path.exists():
                    adj_label = "adjusted" if adjusted else "raw"
                    if ticker == canonical:
                        log.warning("Stitch %s: canonical parquet missing for %s/%s, skipping segment",
                                    canonical, timeframe, adj_label)
                    else:
                        log.warning("Stitch %s: alias %s parquet missing for %s/%s, skipping segment",
                                    canonical, ticker, timeframe, adj_label)
                    continue
                df = pd.read_parquet(path)
                df["time"] = pd.to_datetime(df["time"])
                # Filter to segment date range using normalized dates
                if seg["start"]:
                    df = df[df["time"].dt.normalize() >= pd.Timestamp(seg["start"])]
                if seg["end"]:
                    df = df[df["time"].dt.normalize() <= pd.Timestamp(seg["end"])]
                if df.empty:
                    continue
                df["symbol"] = canonical
                parts.append(df)
            if not parts:
                log.warning("Stitch %s: no data for %s/%s", canonical, timeframe,
                            "adjusted" if adjusted else "raw")
                return
            # Boundary alignment for adjusted daily data
            if adjusted and is_daily_timeframe(timeframe) and len(parts) > 1:
                parts = self._align_adjusted_boundaries(source, canonical, parts, timeframe)
            merged = pd.concat(parts, ignore_index=True)
            merged = merged.sort_values("time").drop_duplicates(subset=["time"], keep="last")
            self._store.write_symbol(source, canonical, merged, timeframe, adjusted)
            log.info("Stitched %s %s/%s: %d rows, %s to %s", canonical, timeframe,
                     "adjusted" if adjusted else "raw", len(merged),
                     merged["time"].min(), merged["time"].max())

    def _align_adjusted_boundaries(self, source: str, canonical: str,
                                   parts: list[pd.DataFrame],
                                   timeframe: str) -> list[pd.DataFrame]:
        """Scale older adjusted segments to align with newer segment's adjustment basis."""
        raw_path = self._store._symbol_path(source, timeframe, False, canonical)
        if not raw_path.exists():
            log.warning("Stitch %s: stitched raw not found for boundary alignment, "
                        "adjusted series may have discontinuities", canonical)
            return parts
        raw_df = pd.read_parquet(raw_path)
        raw_df["time"] = pd.to_datetime(raw_df["time"])
        raw_df = raw_df.drop_duplicates(subset=["time"], keep="last").set_index("time").sort_index()
        price_cols = [c for c in ("open", "high", "low", "close", "vwap") if c in parts[0].columns]
        vol_col = "volume" if "volume" in parts[0].columns else None
        # Process from newest (last) to oldest (first)
        for i in range(len(parts) - 1, 0, -1):
            newer = parts[i]
            older = parts[i - 1]
            if newer.empty or older.empty:
                continue
            new_date = newer["time"].iloc[0]
            old_date = older["time"].iloc[-1]
            try:
                new_raw = raw_df.loc[new_date, "close"]
                old_raw = raw_df.loc[old_date, "close"]
            except KeyError:
                log.warning("Stitch %s: raw close not found at boundary dates %s/%s, "
                            "skipping alignment", canonical, old_date, new_date)
                continue
            new_adj = newer.iloc[0]["close"]
            old_adj = older.iloc[-1]["close"]
            if any(v == 0 or pd.isna(v) for v in (new_raw, old_raw, new_adj, old_adj)):
                log.warning("Stitch %s: zero/NaN at boundary %s/%s, skipping alignment",
                            canonical, old_date, new_date)
                continue
            scale = (new_adj / new_raw) / (old_adj / old_raw)
            if abs(scale - 1.0) < 1e-8:
                continue
            log.info("Stitch %s: boundary %s→%s scale=%.6f", canonical, old_date, new_date, scale)
            older = older.copy()
            for col in price_cols:
                if col in older.columns:
                    older[col] = older[col] * scale
            if vol_col and vol_col in older.columns:
                older[vol_col] = older[vol_col] / scale
            parts[i - 1] = older
        return parts

    def _stitch_update_state(self, source: str, canonical: str,
                             segments: list[dict], tf_adj_pairs: list[tuple]):
        """Update state.json after stitching: extend canonical range, remove aliases."""
        alias_tickers = {seg["ticker"] for seg in segments} - {canonical}
        def _mutate(state: dict):
            # Remove alias entries
            for alias in alias_tickers:
                state.pop(alias, None)
            # Update canonical entry from actual parquet bounds
            for tf, adj in tf_adj_pairs:
                bounds = self._store.get_symbol_time_bounds(source, canonical, tf, adj)
                if bounds[0] is not None:
                    adj_key = "adjusted" if adj else "raw"
                    state.setdefault(canonical, {}).setdefault(tf, {})[adj_key] = {
                        "last_updated": str(pd.Timestamp.now("UTC").date()),
                        "start": str(bounds[0]),
                        "end": str(bounds[1]),
                    }
        self._store.mutate_state(source, _mutate)

    def discover_renames(self, symbols: Union[str, list[str]], *,
                         source: str = "polygon", merge: bool = True) -> dict:
        """Discover ticker renames via Polygon API and update the rename map.

        Uses fetch_ticker_details (for composite_figi) → fetch_ticker_events to
        find ticker_change events. Returns the discovered mapping dict.
        """
        syms = normalize_symbols(symbols)
        connector = self._get_connector(source)
        if not hasattr(connector, "fetch_ticker_details"):
            raise RuntimeError(f"Connector {source} does not support ticker events API")
        discovered: dict[str, list[dict]] = {}
        for sym in syms:
            try:
                details = connector.fetch_ticker_details(sym)
                figi = details.get("composite_figi")
                if not figi:
                    log.info("discover_renames: %s has no composite_figi, skipping", sym)
                    continue
                events = connector.fetch_ticker_events(figi)
                if not events:
                    continue
                segments = self._events_to_segments(sym, events)
                if segments and len(segments) > 1:
                    discovered[sym] = segments
                    log.info("discover_renames: %s → %d segments", sym, len(segments))
            except Exception as e:
                log.warning("discover_renames: failed for %s: %s", sym, e)
        if not discovered:
            log.info("discover_renames: no renames found for %s", syms)
            return {}
        # Validate before persisting (reject malformed API results)
        from photondata.storage import _validate_rename_map
        try:
            _validate_rename_map(discovered)
        except ValueError as e:
            log.warning("discover_renames: validation failed, not persisting: %s", e)
            return discovered
        if merge:
            with self._store.file_lock(source, self._store._rename_map_path(source)):
                existing = self._store.read_rename_map(source)
                existing.update(discovered)
                self._store.write_rename_map(source, existing)
            log.info("discover_renames: merged %d entries into rename map", len(discovered))
        return discovered

    def sync_ticker_changes(self, source: str = "alpaca", *,
                            start: str = "2015-01-01") -> dict:
        """Refresh provider-derived ticker renames for ``source``.

        Reads the provider's name changes, mergers and worthless removals
        (Alpaca), derives one rename chain per company and stores the chains
        that mention a locally relevant ticker (stored symbols or cached index
        members) in ``<source>/symbol_renames.json`` with ``"origin": source``.
        Hand-written entries are kept. Index membership uses these chains to
        relabel tickers the vendor still lists after a rename.

        Runs inside source-wide ``refresh_adjusted()``; call it directly to
        refresh outside that daily maintenance.
        """
        source = self._resolve_source(source, None)
        connector = self._get_connector(source)
        if not hasattr(connector, "fetch_ticker_actions"):
            return {"status": "unsupported"}
        end = str(pd.Timestamp.now("US/Eastern").date())
        actions = connector.fetch_ticker_actions(start=start, end=end)
        relevant = {str(sym).upper() for sym in self._store.read_state(source)}
        for cached in sorted((self.path / "indices").glob("*/*.parquet")):
            try:
                relevant.update(pd.read_parquet(cached, columns=["symbol"])["symbol"].astype(str))
            except Exception as e:
                log.warning("sync_ticker_changes: cannot read %s: %s", cached, e)
        derived = ticker_history.derive_provider_renames(actions, symbols=relevant, origin=source)
        path = self._store._rename_map_path(source)
        with self._store.file_lock(source, path):
            existing = self._store.read_rename_map(source)
            merged = ticker_history.merge_provider_entries(existing, derived, source)
            changed = merged != existing
            if changed:
                self._store.write_rename_map(source, merged)
        added = sorted(set(merged) - set(existing))
        if added:
            log.info("sync_ticker_changes(%s): new rename chains for %s", source, added[:50])
        return {"status": "ok", "chains": len(derived), "added": added, "changed": changed}

    @staticmethod
    def _events_to_segments(canonical: str, events: list[dict]) -> list[dict]:
        """Convert Polygon ticker_change events into rename map segments.

        Each ticker_change event has date + old ticker. The old ticker was active
        before the change date; from the change date onward, the next ticker is active.
        """
        changes: list[tuple[str, str]] = []  # (change_date, old_ticker)
        for ev in events:
            if ev.get("type") != "ticker_change":
                continue
            tc = ev.get("ticker_change", {})
            old = tc.get("ticker")
            date = ev.get("date")
            if not old or not date:
                continue
            changes.append((date, old))
        if not changes:
            return []
        changes.sort(key=lambda x: x[0])
        segments: list[dict] = []
        # First segment: oldest ticker, from beginning to day before first change
        segments.append({
            "ticker": changes[0][1],
            "start": None,
            "end": str((pd.Timestamp(changes[0][0]) - pd.Timedelta(days=1)).date()),
        })
        # Middle segments (for 3+ ticker chains): each old_ticker from next change
        for i in range(1, len(changes)):
            segments.append({
                "ticker": changes[i][1],
                "start": changes[i - 1][0],
                "end": str((pd.Timestamp(changes[i][0]) - pd.Timedelta(days=1)).date()),
            })
        # Last segment: canonical ticker from the last change date onward
        segments.append({
            "ticker": canonical,
            "start": changes[-1][0],
            "end": None,
        })
        if len(segments) < 2:
            return []
        return segments

    # ── TICKER REUSE DETECTION ─────────────────────────────────────────

    def detect_reuse(self, symbols=None, *, source: str = "polygon",
                     gap_threshold_days: int = 30, min_rows: int = 300,
                     merge: bool = True) -> dict:
        """Detect ticker reuse by comparing Polygon point-in-time reference data
        on both sides of the largest gap in each symbol's daily data."""
        connector = self._get_connector(source)
        # Build exclusion sets
        rename_aliases = self._store.rename_map_aliases(source)
        rename_map = self._store.read_rename_map(source)
        rename_syms = set(rename_map.keys()) | rename_aliases
        existing_reuse = self._store.read_reuse_map(source)
        # Candidate symbols
        if symbols is None:
            all_syms = self._store.list_symbols(source, "1d", adjusted=True)
        else:
            all_syms = normalize_symbols(symbols)
        candidates = [s for s in all_syms
                      if s not in rename_syms and s not in existing_reuse]
        # Find symbols with large gaps
        gap_candidates = []
        for sym in _tqdm(candidates, desc="Scanning gaps", disable=not self._show_progress):
            path = self._store._symbol_path(source, "1d", True, sym)
            if not path.exists():
                continue
            try:
                df = pd.read_parquet(path, columns=["time"])
                if len(df) < min_rows:
                    continue
                times = pd.to_datetime(df["time"]).sort_values().reset_index(drop=True)
                gaps = times.diff().dt.days
                max_gap = gaps.max()
                if pd.isna(max_gap) or max_gap < gap_threshold_days:
                    continue
                gap_idx = gaps.idxmax()
                pre_date = str(times.iloc[gap_idx - 1].date()) if gap_idx > 0 else None
                post_date = str(times.iloc[gap_idx].date())
                if pre_date:
                    gap_candidates.append((sym, pre_date, post_date))
            except Exception as e:
                log.warning("detect_reuse: error scanning %s: %s", sym, e)
        log.info("detect_reuse: %d candidates with gaps >= %d days", len(gap_candidates), gap_threshold_days)
        # Query Polygon for each candidate
        discovered = {}
        for sym, pre_date, post_date in _tqdm(gap_candidates, desc="Detecting reuse",
                                               disable=not self._show_progress):
            try:
                pre_info = connector.fetch_ticker_details(sym, date=pre_date)
                post_info = connector.fetch_ticker_details(sym, date=post_date)
                if not pre_info or not post_info:
                    continue
                pre_figi = pre_info.get("composite_figi")
                post_figi = post_info.get("composite_figi")
                is_reuse = False
                if pre_figi and post_figi and pre_figi != post_figi:
                    is_reuse = True
                elif (not pre_figi or not post_figi):
                    pre_name = (pre_info.get("name") or "").strip().upper()
                    post_name = (post_info.get("name") or "").strip().upper()
                    if pre_name and post_name and pre_name != post_name:
                        is_reuse = True
                if is_reuse:
                    discovered[sym] = {
                        "current": {
                            "name": post_info.get("name"),
                            "figi": post_figi,
                            "start": post_date,
                        },
                        "prior": [{
                            "name": pre_info.get("name"),
                            "figi": pre_figi,
                            "end": pre_date,
                        }],
                    }
                    log.info("detect_reuse: %s confirmed (pre=%s, post=%s)",
                             sym, pre_info.get("name"), post_info.get("name"))
                time.sleep(0.3)
            except Exception as e:
                log.warning("detect_reuse: error for %s: %s", sym, e)
        if not discovered:
            log.info("detect_reuse: no ticker reuse detected")
            return {}
        if merge:
            with self._store.file_lock(source, self._store._reuse_map_path(source)):
                # The candidate scan may have used a cached map before another
                # process committed new discoveries. Merge from disk under lock.
                self._store._reuse_map_cache.pop(source, None)
                existing_reuse = self._store.read_reuse_map(source)
                merged = {**existing_reuse, **{k: v for k, v in discovered.items()
                                                if k not in existing_reuse}}
                self._store.write_reuse_map(source, merged)
            log.info("detect_reuse: merged %d new entries into reuse map", len(discovered))
        return discovered

    # ── FUTURES ─────────────────────────────────────────────────────────

    def _get_futures(self, symbols, *, start=None, end=None, columns=None,
                     timeframe="1d", adjusted=True, stack=True,
                     session="rth", source=None,
                     source_tf=None, needs_aggregate=False, bar_offset=0,
                     include_contract: bool = False):
        """Read futures data with session filtering and on-the-fly adjustment.

        source_tf / needs_aggregate / bar_offset are passed from get() after
        _resolve_agg_tf — do not compute them here.

        Gotcha: instrument_id column (futures-specific) must be dropped before
        filter_session, NOT after. Use _adjust_intraday_futures (NOT _adjust_intraday)
        for futures: it adjusts by contract switch time from the rolls file.
        Aggregated bars are built from adjusted 1m. Full/eth sessions run from one
        RTH-close hour to the next (see _aggregate).
        """
        from photondata.sessions import FUTURES_MAIN_SESSION_TIMES, filter_session
        source = source or self._FUTURES_SOURCE
        if source_tf is None:
            source_tf = timeframe   # backward-compat when called directly

        # Init vars — MUST precede both the needs_aggregate block and the else-branch
        start_raw, end_raw = start, end
        start_user = _to_local_tz_naive(parse_date(start_raw), local_tz="US/Eastern")
        end_user = _to_local_tz_naive(parse_date(end_raw), local_tz="US/Eastern")
        if end_user is not None and not _is_date_only_bound(end_raw):
            end_user = end_user - pd.Timedelta(nanoseconds=1)
        if isinstance(columns, str):
            columns = [columns]
        if include_contract and columns is not None and "contract" not in columns:
            columns = list(columns) + ["contract"]
        single = isinstance(symbols, str)
        syms = normalize_symbols(symbols)
        is_daily = timeframe == "1d"
        _drop_internal = ["instrument_id"] + (["contract"] if not include_contract else [])

        if needs_aggregate:
            # Auto-aggregate: read source_tf (always "1m" for futures) → session filter
            # → aggregate → column filter → adjust → ET-naive
            store_start = _bound_to_utc_naive(start_raw, local_tz="US/Eastern", is_end=False)
            store_end = _bound_to_utc_naive(end_raw, local_tz="US/Eastern", is_end=True)
            source_cols = _expand_agg_columns(columns)  # computed once

            def _aggregate(df_s: pd.DataFrame, sym: str) -> pd.DataFrame:
                df_s = df_s.drop(columns=_drop_internal, errors="ignore")
                df_s = filter_session(df_s, sym, session)
                if df_s.empty:
                    return df_s
                if adjusted:
                    df_s = self._adjust_intraday_futures(source, sym, df_s)
                origin = None
                times = FUTURES_MAIN_SESSION_TIMES.get(sym)
                if session != "rth" and times is not None:
                    # Globex sessions run from the RTH-close hour (14:30 -> 14:00) to the
                    # next day's, so evenings are not cut at midnight and bar edges stay
                    # on the clock whatever the read's start.
                    et = (pd.DatetimeIndex(df_s.index).tz_localize("UTC")
                          .tz_convert("America/New_York").tz_localize(None))
                    hour = pd.Timedelta(hours=times[1].hour)
                    origin = (((et - hour).normalize() + hour)
                              .tz_localize("America/New_York").tz_convert("UTC").tz_localize(None))
                df_s = _aggregate_intraday_df(df_s, timeframe, bar_offset=bar_offset,
                                              tz_groupby="America/New_York",
                                              session_origin=origin)
                if columns is not None:
                    df_s = df_s[[c for c in columns if c in df_s.columns]]
                return df_s

            if single:
                df = self._store.read_symbol(
                    source, syms[0], source_tf, False,
                    store_start, store_end, source_cols)
                df = _aggregate(df, syms[0])
            else:
                # Per-symbol parallel workers to avoid reading all 1m at once
                def _worker(sym: str):
                    try:
                        df_s = self._store.read_symbol(
                            source, sym, source_tf, False,
                            store_start, store_end, source_cols)
                    except FileNotFoundError:
                        log.warning("Futures symbol %s not found locally (source_tf=%s), skipping", sym, source_tf)
                        failed = pd.DataFrame()
                        failed.attrs["_flexdata_failed_symbols"] = {sym: "symbol not found locally"}
                        return sym, failed
                    except Exception as e:
                        log.warning("Error reading futures %s (source_tf=%s): %s", sym, source_tf, e)
                        failed = pd.DataFrame()
                        failed.attrs["_flexdata_failed_symbols"] = {sym: _failure_reason(e)}
                        return sym, failed
                    if df_s.empty:
                        return sym, df_s
                    return sym, _aggregate(df_s, sym)

                parts = []
                read_failures = {}
                max_w = min(8, len(syms))
                with ThreadPoolExecutor(max_workers=max_w) as ex:
                    fmap = {ex.submit(_worker, sym): sym for sym in syms}
                    for f in as_completed(fmap):
                        sym_r, df_sym = f.result()
                        read_failures.update(df_sym.attrs.get("_flexdata_failed_symbols", {}))
                        if not df_sym.empty:
                            df_sym = df_sym.copy()
                            df_sym["symbol"] = sym_r
                            parts.append(df_sym.reset_index().set_index(["time", "symbol"]))
                df = pd.concat(parts).sort_index() if parts else pd.DataFrame()
            if not df.empty:
                df = _utc_naive_index_to_et_naive(df)
            if not single and not stack and not df.empty:
                df = self._to_wide(df, columns)
            if not single and read_failures:
                df.attrs["_flexdata_failed_symbols"] = read_failures
            return df

        elif timeframe not in ("1m", "1d"):
            # auto_aggregate=False was explicitly set — inform the user
            raise ValueError(
                f"Futures supports only '1m' and '1d' timeframes natively, got {timeframe!r}. "
                "Set auto_aggregate=True (default) to resample from 1m automatically."
            )

        # ── Existing direct-read path (1m or 1d) — completely unchanged ────────
        if is_daily:
            storage_adjusted = adjusted
            if single:
                df = self._store.read_symbol(source, syms[0], "1d", storage_adjusted, start_user, end_user, columns)
                df = df.drop(columns=_drop_internal, errors="ignore")
            else:
                df = self._store.read_symbols(source, syms, "1d", storage_adjusted, start_user, end_user, columns)
                df = df.drop(columns=_drop_internal, errors="ignore")
        else:
            # 1m: always read raw, then filter session, then optionally adjust
            store_start = _bound_to_utc_naive(start_raw, local_tz="US/Eastern", is_end=False)
            store_end = _bound_to_utc_naive(end_raw, local_tz="US/Eastern", is_end=True)
            if single:
                df = self._store.read_symbol(source, syms[0], "1m", False, store_start, store_end, columns)
                df = df.drop(columns=_drop_internal, errors="ignore")
                df = filter_session(df, syms[0], session)
                if adjusted:
                    df = self._adjust_intraday_futures(source, syms[0], df)
            else:
                df = self._store.read_symbols(source, syms, "1m", False, store_start, store_end, columns)
                if not df.empty:
                    parts = []
                    for sym in df.index.get_level_values("symbol").unique():
                        sub = df.xs(sym, level="symbol")
                        sub = sub.drop(columns=_drop_internal, errors="ignore")
                        sub = filter_session(sub, sym, session)
                        if adjusted:
                            sub = self._adjust_intraday_futures(source, sym, sub)
                        sub["symbol"] = sym
                        sub = sub.reset_index().set_index(["time", "symbol"])
                        parts.append(sub)
                    df = pd.concat(parts).sort_index() if parts else pd.DataFrame()
            if not df.empty:
                df = _utc_naive_index_to_et_naive(df)
        if not single and not stack and not df.empty:
            df = self._to_wide(df, columns)
        return df

    def download_futures(self, products: Union[str, list[str]], *,
                         start: str = "2015-01-01", end: Optional[str] = None,
                         build: bool = True, method: str = "ratio",
                         chunk_days: int = 90,
                         max_workers: int = 2,
                         retries: int = 5,
                         backoff_base_seconds: float = 1.0,
                         backoff_max_seconds: float = 32.0,
                         resume: bool = True,
                         source: str = "databento") -> dict:
        """Download raw 1m futures data from Databento and optionally rebuild derived."""
        _reject_yahoo_futures_market(source, "futures")
        from photondata.connectors.databento import DatabentoConnector
        from photondata.futures import resolve_and_cache
        syms = normalize_symbols(products)
        end_str = end or str(pd.Timestamp.now("UTC").date())
        connector = self._get_connector(source)
        if not isinstance(connector, DatabentoConnector):
            connector = DatabentoConnector()
        fut_source = self._FUTURES_SOURCE
        results = {"success": 0, "failed": 0, "failed_symbols": []}
        failure_reasons: dict[str, str] = {}
        start_date = pd.Timestamp(start).date()
        end_date = pd.Timestamp(end_str).date()
        if chunk_days is not None and int(chunk_days) <= 0:
            raise ValueError("chunk_days must be a positive integer")
        capped: dict[str, dict] = {}  # symbol -> cap record; one writer per symbol

        def _iter_chunks(a_date, b_date):
            if chunk_days is None:
                yield a_date, b_date
                return
            step = int(chunk_days)
            cur = pd.Timestamp(a_date)
            end = pd.Timestamp(b_date)
            while cur <= end:
                nxt = min(cur + pd.Timedelta(days=step - 1), end)
                yield cur.date(), nxt.date()
                cur = nxt + pd.Timedelta(days=1)

        def _retry_call(fn, *, label: str):
            def _is_retryable_error(e: Exception) -> bool:
                msg = str(e).lower()
                if any(x in msg for x in ("401", "unauthorized", "invalid api key", "forbidden", "403")):
                    return False
                if "data_end_after_available_end" in msg:
                    return False
                if any(x in msg for x in ("400", "422", "bad request", "not found", "404")):
                    return False
                if any(x in msg for x in ("429", "rate", "too many requests", "timeout", "temporar", "connection", "reset", "5xx", "internal server")):
                    return True
                return True

            last = None
            for attempt in range(max(1, int(retries))):
                try:
                    return fn()
                except Exception as e:
                    last = e
                    if not _is_retryable_error(e):
                        raise
                    if attempt >= max(1, int(retries)) - 1:
                        raise
                    sleep_s = min(float(backoff_max_seconds), float(backoff_base_seconds) * (2 ** attempt))
                    log.warning("%s failed (%s). Retrying in %.1fs (%s/%s)",
                                label, e, sleep_s, attempt + 1, max(1, int(retries)))
                    time.sleep(max(0.0, sleep_s))
            raise last  # pragma: no cover

        def _download_one(sym: str) -> tuple[str, bool, str | None]:
            try:
                spans = [(start_date, end_date)]
                if resume:
                    existing_min, existing_max = self._store.get_symbol_time_bounds(fut_source, sym, "1m", False)
                    if existing_max is not None:
                        # Backfill before the first stored day, then continue from the last bar.
                        first_day = pd.Timestamp(existing_min).date()
                        forward_start = max(start_date, (pd.Timestamp(existing_max) - pd.Timedelta(days=1)).date())
                        spans = [(start_date, first_day)] if start_date < first_day else []
                        if forward_start <= end_date:
                            spans.append((forward_start, end_date))
                chunks = [(a2, b2, False) for a, b in spans if a <= b for a2, b2 in _iter_chunks(a, b)]
                if resume and existing_max is not None:
                    # Retry recorded gaps inside the window that the spans above do not refetch:
                    # one request per gap and a single attempt, so an unfillable gap costs one call per sync.
                    gaps = [(max(start_date, pd.Timestamp(a).date()), min(end_date, pd.Timestamp(b).date()))
                            for a, b in self._store.read_state(fut_source).get(sym, {}).get("missing_ranges", [])]
                    gaps = [g for g in gaps if g[0] <= g[1]]
                    covered = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in spans if a <= b]
                    chunks += [(pd.Timestamp(a).date(), pd.Timestamp(b).date(), True)
                               for a, b in _remaining_missing_ranges(gaps, covered, [])]
                    chunks.sort()
                if not chunks:
                    return sym, True, None
                # Only show per-chunk progress when single-symbol and single-threaded.
                chunk_iter = chunks
                if self._show_progress and len(syms) == 1 and len(chunks) > 1 and (max_workers or 1) <= 1:
                    chunk_iter = _tqdm(chunks, desc=f"{sym} chunks", leave=False, disable=not self._show_progress)
                wrote_any = False
                failed_chunks = []
                successful_chunks = []
                unrecovered = []  # day-edge licence cuts: stored up to the day, still missing (not failures)
                for a, b, is_gap in chunk_iter:
                    label = f"Databento {sym} {a}→{b}"
                    stop_after_current = False
                    end_excl = (pd.Timestamp(b) + pd.Timedelta(days=1)).date()
                    try:
                        if is_gap:
                            df = connector.download_1min([sym], str(a), str(end_excl))
                        else:
                            df = _retry_call(lambda: connector.download_1min([sym], str(a), str(end_excl)), label=label)
                    except Exception as e:
                        if is_gap:
                            log.warning("Recorded gap still missing for %s %s..%s (%s)", sym, a, b, e)
                            failed_chunks.append((str(a), str(b)))
                            continue
                        available_start = _databento_available_start_from_error(e)
                        available_end = _databento_available_end_from_error(e)
                        if available_start is not None:
                            if available_start >= pd.Timestamp(end_excl, tz="UTC"):
                                # The vendor has no data this early: the chunk is checked, not missing.
                                successful_chunks.append((pd.Timestamp(a), pd.Timestamp(b)))
                                continue
                            try:
                                df = _retry_call(lambda: connector.download_1min(
                                    [sym], str(available_start.tz_convert(None)), str(end_excl)), label=label)
                            except Exception as start_error:
                                log.warning("Chunk failed for %s (%s); continuing", sym, start_error)
                                failed_chunks.append((str(a), str(b)))
                                continue
                        elif available_end is None:
                            log.warning("Chunk failed for %s (%s); continuing", sym, e)
                            failed_chunks.append((str(a), str(b)))
                            continue
                        else:
                            chunk_start_ts = pd.Timestamp(a, tz="UTC")
                            safe_available_end = available_end - pd.Timedelta(minutes=1)
                            if safe_available_end <= chunk_start_ts:
                                log.info(
                                    "No data available for %s at or after %s (available end %s)",
                                    sym, chunk_start_ts, available_end,
                                )
                                capped[sym] = _cap_record(pd.Timestamp(end_excl, tz="UTC"), available_end)
                                break
                            chunk_end_excl_ts = pd.Timestamp(end_excl, tz="UTC")
                            # Leave one complete 1m bar behind the advertised boundary. Databento
                            # can briefly reject equality while the newest bar is being finalized.
                            capped_end = min(chunk_end_excl_ts, safe_available_end)
                            day_edge = None
                            try:
                                try:
                                    df = connector.download_1min([sym], str(a), capped_end.isoformat())
                                except Exception as capped_error:
                                    # Licence lag: the clamp can be refused by the same 422. Try once more to
                                    # 00:00 UTC of the named day, so the earlier, licensed days are kept.
                                    day_edge = _databento_licence_day_edge(capped_error, chunk_start_ts, capped_end)
                                    if day_edge is None:
                                        raise
                                    capped_end = day_edge
                                    df = connector.download_1min([sym], str(a), capped_end.isoformat())
                                stop_after_current = capped_end < chunk_end_excl_ts
                                if stop_after_current:
                                    capped[sym] = _cap_record(chunk_end_excl_ts, available_end, day_edge)
                                if day_edge is not None:
                                    # Its last bar can start the named day's Globex session: keep that day missing.
                                    unrecovered.append((str(day_edge.date()), str(b)))
                            except Exception as capped_error:
                                log.warning("Chunk failed for %s (end %s: %s); continuing",
                                            sym, capped_end.isoformat(), capped_error)
                                failed_chunks.append((str(a), str(b)))
                                continue
                    recovered_end = (min(pd.Timestamp(b), capped_end.normalize().tz_localize(None) - pd.Timedelta(days=1))
                                     if stop_after_current else pd.Timestamp(b))
                    if recovered_end >= pd.Timestamp(a):
                        successful_chunks.append((pd.Timestamp(a), recovered_end))
                    if df is None or df.empty:
                        log.warning("No 1m data returned for %s in %s→%s", sym, a, b)
                        if stop_after_current:
                            break
                        continue
                    if "instrument_id" in df.columns:
                        iids = pd.to_numeric(df["instrument_id"], errors="coerce")
                        iids = [int(x) for x in iids.dropna().unique().tolist() if int(x) > 0]
                        ref_date = str(pd.to_datetime(df["time"].min()).date())
                        mapping = resolve_and_cache(connector, self._store, iids, ref_date)
                        df["contract"] = df["instrument_id"].map(mapping).astype("string")
                    else:
                        df["contract"] = pd.Series(pd.NA, index=df.index, dtype="string")
                    self._store.upsert_symbol(fut_source, sym, df, "1m", False)
                    wrote_any = True
                    if stop_after_current:
                        break
                failed_chunks = [c for c in failed_chunks if _futures_range_has_session(*c)]
                actual_start, actual_end = self._store.get_symbol_time_bounds(fut_source, sym, "1m", False)
                if actual_end is None:
                    return sym, False, "No 1m data written"
                # State holds the stored bounds. The vendor was checked from `start` unless a chunk
                # before the first stored day failed; recording it then would hide missing history.
                first_day = pd.Timestamp(actual_start).date()
                checked = not any(pd.Timestamp(a).date() < first_day for a, _ in failed_chunks)
                self._apply_state_updates(
                    fut_source, [(sym, "1m", False, str(actual_start), str(actual_end))],
                    download_start=str(start_date) if checked else None)
                with self._store._state_lock(fut_source):
                    st = self._store._read_state_unlocked(fut_source)
                    entry = st.setdefault(sym, {})
                    missing = _remaining_missing_ranges(
                        entry.get("missing_ranges", []), successful_chunks, failed_chunks + unrecovered)
                    if missing:
                        entry["missing_ranges"] = missing
                    else:
                        entry.pop("missing_ranges", None)
                    self._store._write_state_unlocked(fut_source, st)
                if failed_chunks:
                    log.warning("⚠ %s has %d missing data range(s): %s",
                                sym, len(failed_chunks), failed_chunks)
                if build and wrote_any:
                    from photondata.futures import rebuild_futures as _rebuild
                    stats = _rebuild(self._store, sym, method=method, source=fut_source)
                    log.info("Rebuilt %s: %s", sym, stats)
                if failed_chunks:
                    return sym, False, (
                        "Incomplete futures data; failed chunks: "
                        + ", ".join(f"{a}..{b}" for a, b in failed_chunks)
                    )
                return sym, True, None
            except Exception as e:
                return sym, False, str(e)

        workers = min(int(max_workers or 1), len(syms)) if syms else 1
        if workers <= 1:
            for sym in _tqdm(syms, desc="Downloading futures", disable=not self._show_progress):
                sym, ok, err = _download_one(sym)
                if ok:
                    results["success"] += 1
                else:
                    log.warning("Download failed for %s: %s", sym, err)
                    results["failed"] += 1
                    results["failed_symbols"].append(sym)
                    failure_reasons[sym] = err or "Download failed"
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_download_one, s): s for s in syms}
                it = as_completed(futs)
                if self._show_progress:
                    it = _tqdm(it, total=len(futs), desc="Downloading futures")
                for f in it:
                    sym, ok, err = f.result()
                    if ok:
                        results["success"] += 1
                    else:
                        log.warning("Download failed for %s: %s", sym, err)
                        results["failed"] += 1
                        results["failed_symbols"].append(sym)
                        failure_reasons[sym] = err or "Download failed"
        if failure_reasons:
            results["failure_reasons"] = failure_reasons
        if capped:
            results["capped"] = capped
        return results

    def update_futures(self, products=None, *, method: str = "ratio",
                       chunk_days: int = 30,
                       max_workers: int = 2,
                       retries: int = 5,
                       backoff_base_seconds: float = 1.0,
                       backoff_max_seconds: float = 32.0,
                       source: str = "databento") -> dict:
        """Append new 1m bars + full rebuild derived for futures products."""
        _reject_yahoo_futures_market(source, "futures")
        from photondata.connectors.databento import DatabentoConnector
        from photondata.futures import resolve_and_cache
        fut_source = self._FUTURES_SOURCE
        state = self._store.read_state(fut_source)
        if products is not None:
            syms = normalize_symbols(products)
        else:
            syms = exclude_sync_conflict_artifacts(
                state.keys(), context=f"automatic futures update state for {fut_source}",
            )
        if not syms:
            log.info("No futures products to update")
            return {"success": 0, "failed": 0, "failed_symbols": []}
        connector = self._get_connector(source)
        if not isinstance(connector, DatabentoConnector):
            connector = DatabentoConnector()
        # The window stops at the end of the newest complete Eastern day, not at midnight UTC: see
        # _futures_fetch_end. REVIEW-1129 2026-12-10 made that the condition of the 13:30 UTC slot.
        end_date, end_excl_utc = _futures_fetch_end(pd.Timestamp.now("UTC"))
        if chunk_days is not None and int(chunk_days) <= 0:
            raise ValueError("chunk_days must be a positive integer")
        capped: dict[str, dict] = {}  # symbol -> cap record; one writer per symbol

        def _iter_chunks(a_date, b_date):
            if chunk_days is None:
                yield a_date, b_date
                return
            step = int(chunk_days)
            cur = pd.Timestamp(a_date)
            end = pd.Timestamp(b_date)
            while cur <= end:
                nxt = min(cur + pd.Timedelta(days=step - 1), end)
                yield cur.date(), nxt.date()
                cur = nxt + pd.Timedelta(days=1)

        def _retry_call(fn, *, label: str):
            def _is_retryable_error(e: Exception) -> bool:
                msg = str(e).lower()
                if any(x in msg for x in ("401", "unauthorized", "invalid api key", "forbidden", "403")):
                    return False
                if "data_end_after_available_end" in msg:
                    return False
                if any(x in msg for x in ("400", "422", "bad request", "not found", "404")):
                    return False
                if any(x in msg for x in ("429", "rate", "too many requests", "timeout", "temporar", "connection", "reset", "5xx", "internal server")):
                    return True
                return True

            last = None
            for attempt in range(max(1, int(retries))):
                try:
                    return fn()
                except Exception as e:
                    last = e
                    if not _is_retryable_error(e):
                        raise
                    if attempt >= max(1, int(retries)) - 1:
                        raise
                    sleep_s = min(float(backoff_max_seconds), float(backoff_base_seconds) * (2 ** attempt))
                    log.warning("%s failed (%s). Retrying in %.1fs (%s/%s)",
                                label, e, sleep_s, attempt + 1, max(1, int(retries)))
                    time.sleep(max(0.0, sleep_s))
            raise last  # pragma: no cover

        def _update_one(sym: str) -> tuple[str, bool, str | None]:
            try:
                sym_state = state.get(sym, {}).get("1m", {}).get("raw", {})
                last_end = sym_state.get("end", "2015-01-01")
                _, existing_max = self._store.get_symbol_time_bounds(fut_source, sym, "1m", False)
                if existing_max is not None:
                    start_date = (pd.Timestamp(existing_max) - pd.Timedelta(days=1)).date()
                else:
                    start_date = (pd.Timestamp(last_end) - pd.Timedelta(days=1)).date()
                failed_chunks = []
                successful_chunks = []
                upserted = False
                unrecovered = []  # day-edge licence cuts: stored up to the day, still missing (not failures)
                for a, b in _iter_chunks(start_date, end_date):
                    label = f"Databento {sym} {a}→{b}"
                    stop_after_current = False
                    try:
                        end_excl = end_excl_utc if b == end_date else \
                            (pd.Timestamp(b) + pd.Timedelta(days=1)).tz_localize("UTC")
                        df = _retry_call(
                            lambda: connector.download_1min([sym], str(a), end_excl.isoformat()),
                            label=label)
                    except Exception as e:
                        available_end = _databento_available_end_from_error(e)
                        if available_end is None:
                            log.warning("Chunk failed for %s (%s); continuing", sym, e)
                            failed_chunks.append((str(a), str(b)))
                            continue
                        chunk_start_ts = pd.Timestamp(a, tz="UTC")
                        safe_available_end = available_end - pd.Timedelta(minutes=1)
                        if safe_available_end <= chunk_start_ts:
                            log.info(
                                "No newer data available for %s (available end %s, chunk start %s)",
                                sym, available_end, chunk_start_ts,
                            )
                            capped[sym] = _cap_record(end_excl, available_end)
                            break
                        chunk_end_excl_ts = end_excl
                        # Leave one complete 1m bar behind the advertised boundary. Databento
                        # can briefly reject equality while the newest bar is being finalized.
                        capped_end = min(chunk_end_excl_ts, safe_available_end)
                        day_edge = None
                        try:
                            try:
                                df = connector.download_1min([sym], str(a), capped_end.isoformat())
                            except Exception as capped_error:
                                # Licence lag: same day-edge retry as download_futures.
                                day_edge = _databento_licence_day_edge(capped_error, chunk_start_ts, capped_end)
                                if day_edge is None:
                                    raise
                                capped_end = day_edge
                                df = connector.download_1min([sym], str(a), capped_end.isoformat())
                            stop_after_current = capped_end < chunk_end_excl_ts
                            if stop_after_current:
                                capped[sym] = _cap_record(chunk_end_excl_ts, available_end, day_edge)
                            if day_edge is not None:
                                # Its last bar can start the named day's Globex session: keep that day missing.
                                unrecovered.append((str(day_edge.date()), str(b)))
                        except Exception as e2:
                            log.warning("Chunk failed for %s (end %s: %s); continuing",
                                        sym, capped_end.isoformat(), e2)
                            failed_chunks.append((str(a), str(b)))
                            continue
                    recovered_end = (min(pd.Timestamp(b), capped_end.normalize().tz_localize(None) - pd.Timedelta(days=1))
                                     if stop_after_current else pd.Timestamp(b))
                    if recovered_end >= pd.Timestamp(a):
                        successful_chunks.append((pd.Timestamp(a), recovered_end))
                    if df is None or df.empty:
                        if stop_after_current:
                            break
                        continue
                    if "instrument_id" in df.columns:
                        iids = pd.to_numeric(df["instrument_id"], errors="coerce")
                        iids = [int(x) for x in iids.dropna().unique().tolist() if int(x) > 0]
                        ref_date = str(pd.to_datetime(df["time"].min()).date())
                        mapping = resolve_and_cache(connector, self._store, iids, ref_date)
                        df["contract"] = df["instrument_id"].map(mapping).astype("string")
                    else:
                        df["contract"] = pd.Series(pd.NA, index=df.index, dtype="string")
                    self._store.upsert_symbol(fut_source, sym, df, "1m", False)
                    upserted = True
                    if stop_after_current:
                        break
                failed_chunks = [c for c in failed_chunks if _futures_range_has_session(*c)]
                with self._store._state_lock(fut_source):
                    st = self._store._read_state_unlocked(fut_source)
                    entry = st.setdefault(sym, {})
                    missing = _remaining_missing_ranges(
                        entry.get("missing_ranges", []), successful_chunks, failed_chunks + unrecovered)
                    if missing:
                        entry["missing_ranges"] = missing
                    else:
                        entry.pop("missing_ranges", None)
                    self._store._write_state_unlocked(fut_source, st)
                if failed_chunks:
                    log.warning("%s has %d failed data chunks: %s", sym, len(failed_chunks), failed_chunks)
                if upserted:
                    from photondata.futures import rebuild_futures as _rebuild
                    stats = _rebuild(self._store, sym, method=method, source=fut_source)
                    log.info("Rebuilt %s: %s", sym, stats)
                actual_start, actual_end = self._store.get_symbol_time_bounds(fut_source, sym, "1m", False)
                if actual_start is not None and actual_end is not None:
                    self._apply_state_updates(fut_source, [(sym, "1m", False, str(actual_start), str(actual_end))])
                if failed_chunks:
                    return sym, False, (
                        "Incomplete futures data; failed chunks: "
                        + ", ".join(f"{a}..{b}" for a, b in failed_chunks)
                    )
                return sym, True, None
            except Exception as e:
                return sym, False, str(e)

        results = {"success": 0, "failed": 0, "failed_symbols": []}
        failure_reasons: dict[str, str] = {}
        workers = min(int(max_workers or 1), len(syms)) if syms else 1
        if workers <= 1:
            for sym in _tqdm(syms, desc="Updating futures", disable=not self._show_progress):
                sym, ok, err = _update_one(sym)
                if ok:
                    results["success"] += 1
                else:
                    log.warning("Update failed for %s: %s", sym, err)
                    results["failed"] += 1
                    results["failed_symbols"].append(sym)
                    failure_reasons[sym] = err or "Update failed"
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_update_one, s): s for s in syms}
                it = as_completed(futs)
                if self._show_progress:
                    it = _tqdm(it, total=len(futs), desc="Updating futures")
                for f in it:
                    sym, ok, err = f.result()
                    if ok:
                        results["success"] += 1
                    else:
                        log.warning("Update failed for %s: %s", sym, err)
                        results["failed"] += 1
                        results["failed_symbols"].append(sym)
                        failure_reasons[sym] = err or "Update failed"
        if failure_reasons:
            results["failure_reasons"] = failure_reasons
        if capped:
            results["capped"] = capped
        return results

    def rebuild_futures(self, products: Union[str, list[str]], *,
                        method: str = "ratio",
                        session_times: Optional[dict] = None, **kwargs) -> dict:
        """Rebuild derived data (daily raw + rolls + adjusted) from raw 1m."""
        _reject_futures_kwargs("rebuild_futures", kwargs)
        from photondata.futures import rebuild_futures as _rebuild
        syms = normalize_symbols(products)
        results = {}
        for sym in syms:
            results[sym] = _rebuild(self._store, sym, method=method,
                                    session_times=session_times,
                                    source=self._FUTURES_SOURCE)
        return results

    # ── one listed futures contract, 1m (apart from the root's continuous file) ──
    # times: a naive value is UTC; an aware one is converted to UTC

    _CONTRACT_RE = re.compile(r"[A-Z0-9]{1,5}[FGHJKMNQUVXZ][0-9]{1,2}")

    def _futures_contract_path(self, contract: str) -> Path:
        if not self._CONTRACT_RE.fullmatch(contract or ""):
            raise ValueError(f"not a listed futures contract (root + month code + year, e.g. MNQH7): {contract!r}")
        return self._store._source_dir(self._FUTURES_SOURCE) / "contracts" / "1m" / f"{contract}.parquet"

    def sync_futures_contract(self, contract: str, start, end) -> dict:
        """Download one listed contract's 1m bars (Databento raw_symbol, e.g. MNQH7) for [start, end) UTC into
        its own file <store>/databento/futures/contracts/1m/<contract>.parquet, outside the root's continuous
        file, its state and root discovery. The window is replaced by what Databento returns now, so a re-run
        fills minutes published late; rows outside the window are kept. When Databento names an earlier available
        end (publication or licence lag), only [start, that end) is replaced. Returns the contract, the rows in the
        file, the rows downloaded, the end the replaced window reached, and the newest minute held (None when the
        file is empty)."""
        path = self._futures_contract_path(contract)
        lo, hi = _utc_naive(start), _utc_naive(end)
        if hi <= lo:
            raise ValueError(f"{contract}: end {hi} is not after start {lo}")
        conn = self._get_connector("databento")
        with self._store.file_lock(self._FUTURES_SOURCE, path):   # one refresh of a contract at a time
            new, hi = self._download_contract_up_to_available(conn, contract, lo, hi)
            old = pd.read_parquet(path) if path.exists() else new.iloc[0:0]
            if hi <= lo:   # nothing newer available: the file stays as it is
                newest = old["time"].max() if len(old) else None
                return {"contract": contract, "rows": int(len(old)), "downloaded": 0, "end": hi.isoformat(),
                        "newest": None if newest is None else pd.Timestamp(newest).isoformat()}
            keep = old[(old["time"] < lo) | (old["time"] >= hi)]
            out = (pd.concat([keep, new], ignore_index=True) if len(keep) else new.copy())
            out = out.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
            if len(out) or path.exists():
                self._store.write_parquet_atomic(path, out)
        newest = out["time"].max() if len(out) else None
        return {"contract": contract, "rows": int(len(out)), "downloaded": int(len(new)), "end": hi.isoformat(),
                "newest": None if newest is None else pd.Timestamp(newest).isoformat()}

    @staticmethod
    def _download_contract_up_to_available(conn, contract: str, lo: pd.Timestamp, hi: pd.Timestamp):
        """Download [lo, hi); when Databento names an earlier available end (publication or licence lag, the same
        422s update_futures clamps to), download up to it instead. Returns the bars and the end they cover."""
        try:
            return conn.download_contract_1min(contract, lo.isoformat(), hi.isoformat()), hi
        except Exception as e:
            available_end = _databento_available_end_from_error(e)
            if available_end is None:
                raise
        lo_utc = lo.tz_localize("UTC")
        capped = min(hi.tz_localize("UTC"), available_end - pd.Timedelta(minutes=1))   # one finished bar behind
        if capped > lo_utc:
            try:
                new = conn.download_contract_1min(contract, lo.isoformat(), capped.tz_localize(None).isoformat())
                return new, capped.tz_localize(None)
            except Exception as e:
                day_edge = _databento_licence_day_edge(e, lo_utc, capped)
                if day_edge is None:
                    raise
                capped = day_edge
                new = conn.download_contract_1min(contract, lo.isoformat(), capped.tz_localize(None).isoformat())
                return new, capped.tz_localize(None)
        empty = pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "contract"])
        return empty, lo   # nothing newer is available: replace nothing

    def read_futures_contract(self, contract: str, start=None, end=None) -> pd.DataFrame:
        """Read one listed contract's stored 1m bars (see sync_futures_contract), [start, end) UTC; empty when
        nothing is stored. Columns: time (UTC tz-naive), open, high, low, close, volume, contract."""
        path = self._futures_contract_path(contract)
        if not path.exists():
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "contract"])
        df = pd.read_parquet(path)
        if start is not None:
            df = df[df["time"] >= _utc_naive(start)]
        if end is not None:
            df = df[df["time"] < _utc_naive(end)]
        return df.reset_index(drop=True)

    def futures_rolls(self, product: str, **kwargs) -> pd.DataFrame:
        """Return persisted roll schedule for a futures product."""
        _reject_futures_kwargs("futures_rolls", kwargs)
        from photondata.futures import read_rolls
        return read_rolls(self._store, product.upper(), source=self._FUTURES_SOURCE)

    def resolve_futures_contracts(self, products=None, *,
                                  update_parquets: bool = True,
                                  method: str = "ratio",
                                  source: str = "databento") -> dict:
        """Backfill futures contract identifiers from stored 1m instrument_id values.

        This method is explicit by design (no implicit API calls during rebuild):
        - resolve unknown instrument_id values via Databento symbology
        - persist local cache
        - optionally rewrite 1m parquet with nullable `contract` column
        - rebuild derived futures artifacts
        """
        _reject_yahoo_futures_market(source, "futures")
        from photondata.connectors.databento import DatabentoConnector
        from photondata.futures import (
            load_symbology_cache, resolve_and_cache, rebuild_futures as _rebuild,
        )
        fut_source = self._FUTURES_SOURCE
        connector = self._get_connector(source)
        if not isinstance(connector, DatabentoConnector):
            connector = DatabentoConnector()
        if products is not None:
            syms = normalize_symbols(products)
        else:
            state = self._store.read_state(fut_source)
            syms = normalize_symbols(exclude_sync_conflict_artifacts(
                state.keys(), context=f"automatic futures contract state for {fut_source}",
            ))
            if not syms:
                syms = normalize_symbols(
                    self._store.list_symbols(fut_source, "1m", adjusted=False)
                )
        results: dict[str, dict] = {}
        for sym in syms:
            path_1m = self._store._symbol_path(fut_source, "1m", False, sym)
            if not path_1m.exists():
                results[sym] = {
                    "total_ids": 0,
                    "resolved": 0,
                    "updated_parquet": False,
                    "rebuild": None,
                    "error": "missing_1m",
                }
                continue
            df_1m = pd.read_parquet(path_1m)
            ids: list[int] = []
            if "instrument_id" in df_1m.columns and not df_1m.empty:
                iid_num = pd.to_numeric(df_1m["instrument_id"], errors="coerce")
                times = pd.to_datetime(df_1m["time"], errors="coerce")
                valid = iid_num.notna() & (iid_num > 0) & times.notna()
                ids = sorted({int(x) for x in iid_num[valid].astype(int).tolist()})
                if ids:
                    first_by_id = (
                        pd.DataFrame({
                            "instrument_id": iid_num[valid].astype(int).values,
                            "time": times[valid].values,
                        })
                        .groupby("instrument_id")["time"]
                        .min()
                    )
                    grouped_ids: dict[str, list[int]] = {}
                    for iid, ts in first_by_id.items():
                        ref_date = str(pd.Timestamp(ts).date())
                        grouped_ids.setdefault(ref_date, []).append(int(iid))
                    for ref_date, id_group in sorted(grouped_ids.items()):
                        resolve_and_cache(
                            connector, self._store, id_group, ref_date,
                        )
            cache = load_symbology_cache(self._store)
            resolved = sum(1 for iid in ids if iid in cache)
            wrote = False
            if update_parquets:
                with self._store.file_lock(fut_source, path_1m):
                    out = pd.read_parquet(path_1m)
                    if "instrument_id" in out.columns:
                        iid_num = pd.to_numeric(out["instrument_id"], errors="coerce")
                        out["contract"] = iid_num.map(cache).astype("string")
                    else:
                        out["contract"] = pd.Series(pd.NA, index=out.index, dtype="string")
                    self._store.write_symbol(fut_source, sym, out, "1m", False)
                wrote = True
            rebuild_stats = _rebuild(self._store, sym, method=method, source=fut_source)
            results[sym] = {
                "total_ids": len(ids),
                "resolved": resolved,
                "updated_parquet": wrote,
                "rebuild": rebuild_stats,
            }
        return results

    # ── CRYPTO ─────────────────────────────────────────────────────────

    def download_crypto(self, symbols: Union[str, list[str]], *,
                        start: str = "2020-01-01", end=None,
                        timeframe: str = "1d", max_workers: int = 4,
                        retries: int = 3, resume: bool = True,
                        market_type: str = "um", deliveries: Optional[dict] = None) -> dict:
        """Download crypto klines from Binance Vision.

        market_type: "um" for USDT-M perpetuals (default), "spot" for spot.
        deliveries: {symbol: deliveryDate (UTC)} of delisted contracts; when given it is used instead of
        the exchangeInfo call, so the download sends no Binance API request.
        """
        from photondata.connectors.binance_vision import BinanceVisionConnector
        from photondata.crypto import CRYPTO_SOURCE, CRYPTO_SPOT_SOURCE, CRYPTO_TIMEFRAMES, _BATCH_ROWS, yesterday_utc
        if timeframe not in CRYPTO_TIMEFRAMES:
            raise ValueError(
                f"Invalid crypto timeframe '{timeframe}'. "
                f"Supported: {sorted(CRYPTO_TIMEFRAMES)}"
            )
        connector = BinanceVisionConnector()
        syms = normalize_symbols(symbols)
        source = CRYPTO_SPOT_SOURCE if market_type == "spot" else CRYPTO_SOURCE
        end_str = str(parse_date(end) or yesterday_utc())
        if deliveries is None:
            deliveries = _crypto_deliveries(connector, market_type) if syms else {}
        results = {"success": 0, "failed": 0, "failed_symbols": []}
        failure_reasons: dict[str, str] = {}

        def _download_one(sym: str) -> tuple[str, bool, str | None]:
            try:
                sym_start = str(start)
                _, existing_max = self._store.get_symbol_time_bounds(source, sym, timeframe, False)
                covered = existing_max
                if resume:
                    if existing_max is not None:
                        resumed_start = (pd.Timestamp(existing_max) - pd.Timedelta(days=1)).date()
                        sym_start = str(max(pd.Timestamp(sym_start).date(), resumed_start))
                batch: list[pd.DataFrame] = []
                batch_rows = 0
                wrote_any = False
                failures: list[str] = []
                for label, chunk_df in connector.download_klines_chunked(
                    sym, timeframe, sym_start, end_str,
                    market_type=market_type, retries=retries, delivery=deliveries.get(sym),
                ):
                    chunk_failures = chunk_df.attrs.get("_flexdata_failed_symbols", {}) \
                        if isinstance(chunk_df, pd.DataFrame) else {}
                    if sym in chunk_failures:
                        failures.append(chunk_failures[sym])
                        if _bv_failure_leaves_hole(label, chunk_failures[sym], covered, timeframe):
                            break   # store nothing later, so the next run asks for this day again
                    if chunk_df is None or chunk_df.empty:
                        continue
                    covered = _ts_max(covered, pd.to_datetime(chunk_df["time"]).max())
                    batch.append(chunk_df)
                    batch_rows += len(chunk_df)
                    if batch_rows >= _BATCH_ROWS:
                        self._store.upsert_symbol(source, sym, pd.concat(batch), timeframe, False)
                        batch, batch_rows = [], 0
                        wrote_any = True
                if batch:
                    self._store.upsert_symbol(source, sym, pd.concat(batch), timeframe, False)
                    wrote_any = True
                if wrote_any:
                    actual_min, actual_max = self._store.get_symbol_time_bounds(source, sym, timeframe, False)
                    if actual_min is not None:
                        self._apply_state_updates(source, [
                            (sym, timeframe, False, str(actual_min), str(actual_max))
                        ])
                if failures:
                    return sym, False, "; ".join(dict.fromkeys(failures))
                if wrote_any:
                    return sym, True, None
                # Check if existing data already covers the range
                _, existing_max = self._store.get_symbol_time_bounds(source, sym, timeframe, False)
                if existing_max is not None:
                    return sym, True, None
                return sym, False, "No data available"
            except Exception as e:
                log.warning("Crypto download failed for %s: %s", sym, e)
                return sym, False, str(e)

        workers = min(int(max_workers or 1), len(syms)) if syms else 1
        if workers <= 1:
            for sym in _tqdm(syms, desc="Downloading crypto", disable=not self._show_progress):
                sym, ok, err = _download_one(sym)
                if ok:
                    results["success"] += 1
                else:
                    log.warning("Download failed for %s: %s", sym, err)
                    results["failed"] += 1
                    results["failed_symbols"].append(sym)
                    failure_reasons[sym] = err or "Download failed"
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_download_one, s): s for s in syms}
                for fut in _tqdm(as_completed(futs), total=len(futs),
                                 desc="Downloading crypto", disable=not self._show_progress):
                    sym, ok, err = fut.result()
                    if ok:
                        results["success"] += 1
                    else:
                        log.warning("Download failed for %s: %s", sym, err)
                        results["failed"] += 1
                        results["failed_symbols"].append(sym)
                        failure_reasons[sym] = err or "Download failed"
        if failure_reasons:
            results["failure_reasons"] = failure_reasons
        log.info("Crypto download: %d ok, %d failed %s",
                 results["success"], results["failed"], results["failed_symbols"] or "")
        return results

    def update_crypto(self, symbols=None, *, timeframe=None,
                      max_workers: int = 4, retries: int = 3,
                      ccxt: bool = True,
                      market_type: str = "um", deliveries: Optional[dict] = None) -> dict:
        """Incrementally update existing crypto data.

        Phase 1: Binance Vision (bulk historical, up to yesterday UTC).
        Phase 2 (ccxt=True): after BV upsert, fetch CCXT tail from latest+1
        candle to now, persisting only closed candles. BV is authoritative.
        market_type: "um" for USDT-M perps (default), "spot" for spot.
        deliveries: as in download_crypto; when given, no exchangeInfo call is made.
        """
        from photondata.connectors.binance_vision import BinanceVisionConnector
        from photondata.crypto import (
            CRYPTO_SOURCE, CRYPTO_SPOT_SOURCE, _BATCH_ROWS, yesterday_utc,
            to_ccxt_symbol, to_ccxt_spot_symbol, to_ccxt_timeframe, tf_duration,
        )
        from ccxt import RateLimitExceeded, DDoSProtection
        from threading import Lock

        tail_lock = Lock()
        tail_denial = None
        _spot = market_type == "spot"
        bv_connector = BinanceVisionConnector()
        ccxt_connector = None
        ccxt_available = set()
        if ccxt:
            try:
                from photondata.connectors.ccxt_connector import CCXTConnector
                ccxt_connector = CCXTConnector(
                    default_type="spot" if _spot else "swap",
                )
                ccxt_available = ccxt_connector.available_symbols()
            except (RateLimitExceeded, DDoSProtection):
                raise
            except Exception as e:
                log.warning("CCXT unavailable, BV-only update: %s", e)
                ccxt_connector = None
        source = CRYPTO_SPOT_SOURCE if _spot else CRYPTO_SOURCE
        state = self._store.read_state(source)
        if symbols is not None:
            syms = normalize_symbols(symbols)
        else:
            syms = exclude_sync_conflict_artifacts(
                state.keys(), context=f"automatic crypto update state for {source}",
            )
        if not syms:
            log.info("No crypto symbols to update")
            return {"success": 0, "failed": 0, "failed_symbols": []}
        timeframes = [timeframe] if timeframe else sorted({
            tf for sym in syms for tf in state.get(sym, {})
        })
        end_str = str(yesterday_utc())
        if deliveries is None:
            deliveries = _crypto_deliveries(bv_connector, market_type)
        results = {"success": 0, "failed": 0, "failed_symbols": []}
        failure_reasons: dict[str, str] = {}

        def _update_one(sym: str) -> tuple[str, bool, str | None]:
            nonlocal tail_denial
            ok = True
            attempted = False
            reasons: list[str] = []
            for tf in timeframes:
                sym_state = state.get(sym, {}).get(tf, {}).get("raw")
                if sym_state is None:
                    continue
                attempted = True
                try:
                    last_end = sym_state.get("end", "2020-01-01")
                    update_start = str((pd.Timestamp(last_end) - pd.Timedelta(days=1)).date())
                    # Step 1: BV bulk update (up to yesterday)
                    batch: list[pd.DataFrame] = []
                    batch_rows = 0
                    wrote = False
                    bv_failures: list[str] = []
                    _, covered = self._store.get_symbol_time_bounds(source, sym, tf, False)
                    for label, chunk_df in bv_connector.download_klines_chunked(
                        sym, tf, update_start, end_str,
                        market_type=market_type, retries=retries, delivery=deliveries.get(sym),
                    ):
                        chunk_failures = chunk_df.attrs.get("_flexdata_failed_symbols", {}) \
                            if isinstance(chunk_df, pd.DataFrame) else {}
                        if sym in chunk_failures:
                            bv_failures.append(chunk_failures[sym])
                            if _bv_failure_leaves_hole(label, chunk_failures[sym], covered, tf):
                                break   # a later bar would hide the hole from download_crypto's resume
                        if chunk_df is None or chunk_df.empty:
                            continue
                        covered = _ts_max(covered, pd.to_datetime(chunk_df["time"]).max())
                        batch.append(chunk_df)
                        batch_rows += len(chunk_df)
                        if batch_rows >= _BATCH_ROWS:
                            self._store.upsert_symbol(source, sym, pd.concat(batch), tf, False)
                            batch, batch_rows = [], 0
                            wrote = True
                    if batch:
                        self._store.upsert_symbol(source, sym, pd.concat(batch), tf, False)
                        wrote = True
                    if bv_failures:
                        raise RuntimeError("; ".join(dict.fromkeys(bv_failures)))
                    # Step 2: CCXT tail (from latest stored + 1 candle to now)
                    if ccxt_connector is not None:
                        ccxt_sym = to_ccxt_spot_symbol(sym) if _spot else to_ccxt_symbol(sym)
                        if ccxt_sym in ccxt_available:
                            try:
                                _, new_latest = self._store.get_symbol_time_bounds(source, sym, tf, False)
                                if new_latest is not None:
                                    ccxt_start_ts = pd.Timestamp(new_latest) + pd.Timedelta(tf_duration(tf))
                                    ccxt_start_ms = int(ccxt_start_ts.value // 10**6)
                                    ccxt_tf = to_ccxt_timeframe(tf)
                                    fetch_time = pd.Timestamp.now(tz="UTC").tz_localize(None)
                                    # A shared connector must stop sending after the first denial,
                                    # including workers already queued for another symbol.
                                    with tail_lock:
                                        if tail_denial is not None:
                                            raise tail_denial
                                        try:
                                            ccxt_df = ccxt_connector.fetch_ohlcv_range(
                                                ccxt_sym, ccxt_tf, ccxt_start_ms, retries=retries,
                                            )
                                        except (RateLimitExceeded, DDoSProtection) as e:
                                            tail_denial = e
                                            raise
                                    if not ccxt_df.empty:
                                        # Pages may include the forming candle beyond the requested range.
                                        duration = (pd.DateOffset(months=1) if tf == "1mo"
                                                    else pd.Timedelta(tf_duration(tf)))
                                        ccxt_df = ccxt_df[
                                            ccxt_df["time"] + duration <= fetch_time
                                        ]
                                    if not ccxt_df.empty:
                                        self._store.upsert_symbol(source, sym, ccxt_df, tf, False)
                                        wrote = True
                            except (RateLimitExceeded, DDoSProtection):
                                raise
                            except Exception as e:
                                log.debug("CCXT tail for %s/%s: %s", sym, tf, e)
                        else:
                            log.debug("%s not on exchange (delisted?) — BV-only update", sym)
                    if wrote:
                        actual_min, actual_max = self._store.get_symbol_time_bounds(source, sym, tf, False)
                        if actual_min is not None:
                            self._apply_state_updates(source, [
                                (sym, tf, False, str(actual_min), str(actual_max))
                            ])
                except (RateLimitExceeded, DDoSProtection):
                    raise
                except Exception as e:
                    log.warning("Crypto update failed for %s/%s: %s", sym, tf, e)
                    reasons.append(_failure_reason(e))
                    ok = False
            if not attempted:
                return sym, True, None
            return sym, ok, None if ok else "; ".join(dict.fromkeys(reasons))

        workers = min(int(max_workers or 1), len(syms)) if syms else 1
        if workers <= 1:
            for sym in _tqdm(syms, desc="Updating crypto", disable=not self._show_progress):
                sym, ok, err = _update_one(sym)
                if ok:
                    results["success"] += 1
                else:
                    results["failed"] += 1
                    results["failed_symbols"].append(sym)
                    failure_reasons[sym] = err or "Update failed"
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_update_one, s): s for s in syms}
                for fut in _tqdm(as_completed(futs), total=len(futs),
                                 desc="Updating crypto", disable=not self._show_progress):
                    sym, ok, err = fut.result()
                    if ok:
                        results["success"] += 1
                    else:
                        results["failed"] += 1
                        results["failed_symbols"].append(sym)
                        failure_reasons[sym] = err or "Update failed"
        if failure_reasons:
            results["failure_reasons"] = failure_reasons
        log.info("Crypto update: %d ok, %d failed %s",
                 results["success"], results["failed"], results["failed_symbols"] or "")
        return results

    def crypto_symbols(self, market_type: str = "um") -> list[str]:
        """List available crypto symbols from Binance Vision S3 (includes delisted)."""
        from photondata.connectors.binance_vision import BinanceVisionConnector
        return BinanceVisionConnector().list_symbols(market_type=market_type)

    # ── Catalog datasets (flexdata/datasets.py) ──────────────────────

    def update_dataset(self, name: str, symbols=None, start=None, end=None, deliveries=None) -> dict:
        """Update one catalog dataset: Binance Vision rows, specs (one exchangeInfo snapshot), market_cap_1d (CMC)."""
        from photondata import datasets
        return datasets.update_dataset(self.path, name, symbols=symbols, start=start, end=end,
                                       deliveries=deliveries)

    def update_datasets(self, names=None, deliveries=None) -> dict:
        """update_dataset for every catalog row (or the named ones)."""
        from photondata import datasets
        return datasets.update_datasets(self.path, names=names, deliveries=deliveries)

    def get_dataset(self, name: str, symbols=None, start=None, end=None, fields=None) -> pd.DataFrame:
        """Long frame: time_end, available_at, symbol, fields (UTC tz-naive)."""
        from photondata import datasets
        return datasets.get_dataset(self.path, name, symbols=symbols, start=start, end=end, fields=fields)

    def dataset_coverage(self, name: str, symbols=None) -> dict:
        """{symbol: (start, end, missing_days)} of one catalog dataset (see datasets.coverage)."""
        from photondata import datasets
        return datasets.coverage(self.path, name, symbols=symbols)

    def datasets(self) -> list[dict]:
        """Catalog rows with their stored coverage."""
        from photondata import datasets
        return datasets.datasets(self.path)

    def seed_specs(self, csv_path) -> dict:
        """Seed the specs dataset from the team specs CSV (one snapshot per symbol at its listing date)."""
        from photondata import datasets
        return datasets.seed_specs(self.path, csv_path)

    def seed_market_cap(self, csv_path) -> dict:
        """Seed market_cap_1d from the team market-cap CSV (date, symbol, market_cap)."""
        from photondata import datasets
        return datasets.seed_market_cap(self.path, csv_path)

    def deliveries_from_specs(self) -> dict:
        """{symbol: delivery time} of stopped contracts from the latest stored specs snapshots."""
        from photondata import datasets
        return datasets.deliveries_from_specs(self.path)

    # ── Crypto funding rates ─────────────────────────────────────────

    def download_crypto_funding(self, symbols: Union[str, list[str]], *,
                                start: str = "2020-01-01",
                                retries: int = 3, resume: bool = True) -> dict:
        """Download historical funding rates for USDT-M perpetuals via CCXT."""
        from photondata.connectors.ccxt_connector import CCXTConnector
        from photondata.crypto import CRYPTO_SOURCE, FUNDING_TIMEFRAME, to_ccxt_symbol
        from ccxt import RateLimitExceeded, DDoSProtection
        connector = CCXTConnector()
        syms = normalize_symbols(symbols)
        source = CRYPTO_SOURCE
        results = {"success": 0, "failed": 0, "failed_symbols": []}
        for sym in _tqdm(syms, desc="Downloading funding", disable=not self._show_progress):
            try:
                since_ms = int(pd.Timestamp(start).value // 10**6)
                if resume:
                    _, existing_max = self._store.get_symbol_time_bounds(
                        source, sym, FUNDING_TIMEFRAME, False,
                    )
                    if existing_max is not None:
                        since_ms = int(pd.Timestamp(existing_max).value // 10**6) + 1
                ccxt_sym = to_ccxt_symbol(sym)
                df = connector.fetch_funding_rates(ccxt_sym, since_ms, retries=retries)
                if not df.empty:
                    self._store.upsert_symbol(source, sym, df, FUNDING_TIMEFRAME, False)
                    actual_min, actual_max = self._store.get_symbol_time_bounds(
                        source, sym, FUNDING_TIMEFRAME, False,
                    )
                    if actual_min is not None:
                        self._apply_state_updates(source, [
                            (sym, FUNDING_TIMEFRAME, False, str(actual_min), str(actual_max))
                        ])
                results["success"] += 1
            except (RateLimitExceeded, DDoSProtection):
                raise
            except Exception as e:
                log.warning("Funding download failed for %s: %s", sym, e)
                results["failed"] += 1
                results["failed_symbols"].append(sym)
        return results

    def crypto_funding(self, symbols: Union[str, list[str]], *,
                       start=None, end=None) -> pd.DataFrame:
        """Read stored funding rate data."""
        from photondata.crypto import CRYPTO_SOURCE, FUNDING_TIMEFRAME
        syms = normalize_symbols(symbols)
        start, end = parse_date(start), parse_date(end)
        single = isinstance(symbols, str)
        source = CRYPTO_SOURCE
        if single:
            return self._store.read_symbol(source, syms[0], FUNDING_TIMEFRAME, False, start, end)
        return self._store.read_symbols(source, syms, FUNDING_TIMEFRAME, False, start, end)

    def _merge_crypto_realtime(self, historical: pd.DataFrame, rt: pd.DataFrame,
                               single: bool, syms: list[str]) -> pd.DataFrame:
        """Merge stored crypto bars with realtime CCXT candles (UTC-based).

        Each symbol's newest (forming) candle replaces a stored row for its day (realtime wins). An earlier, completed
        candle only fills a day the store lacks: a stored Binance Vision bar is never replaced.
        """
        from datetime import datetime as _dt, timezone as _tz
        today_utc = pd.Timestamp(_dt.now(_tz.utc).date())
        if not historical.empty and not rt.empty:
            stored = set(historical.index.normalize()) if single else set(zip(
                historical.index.get_level_values("time").normalize(),
                historical.index.get_level_values("symbol").astype(str)))
            time = pd.to_datetime(rt["time"])
            day = time.dt.normalize()
            newest = time == (time.max() if single else time.groupby(rt["symbol"]).transform("max"))
            have = day.isin(stored) if single else pd.Series(
                [(d, str(s)) in stored for d, s in zip(day, rt["symbol"])], index=rt.index)
            rt = rt.loc[newest | ~have]
        if single:
            sym = syms[0]
            rt_row = rt.loc[rt["symbol"] == sym].drop(columns=["symbol"], errors="ignore")
            if rt_row.empty:
                return historical
            rt_row = rt_row.set_index("time")
            if not historical.empty:
                historical = historical[historical.index.normalize() < today_utc]
                for c in historical.columns:
                    if c not in rt_row.columns:
                        rt_row[c] = np.nan
                rt_row = rt_row.reindex(columns=historical.columns).astype(historical.dtypes)
            merged = pd.concat([historical, rt_row]).sort_index()
            if merged.index.duplicated().any():
                merged = merged[~merged.index.duplicated(keep="last")]
            return merged
        rt = rt.set_index(["time", "symbol"])
        if not historical.empty:
            idx = historical.index
            time_lvl = historical.index.get_level_values("time")
            rt_symbols = set(rt.index.get_level_values("symbol").astype(str))
            sym_lvl = idx.get_level_values("symbol").astype(str)
            drop = (time_lvl.normalize() >= today_utc) & sym_lvl.isin(rt_symbols)
            historical = historical[~drop]
            for c in historical.columns:
                if c not in rt.columns:
                    rt[c] = np.nan
            rt = rt.reindex(columns=historical.columns).astype(historical.dtypes)
        merged = pd.concat([historical, rt]).sort_index()
        if merged.index.duplicated().any():
            merged = merged[~merged.index.duplicated(keep="last")]
        return merged

    def _fetch_crypto_realtime(self, syms: list[str],
                               timeframe: str = "1d",
                               spot: bool = False, limit: int = 1) -> pd.DataFrame:
        """Fetch current partial candle(s) from CCXT for crypto realtime merge."""
        try:
            from photondata.connectors.ccxt_connector import CCXTConnector
            from photondata.crypto import to_ccxt_symbol, to_ccxt_spot_symbol, to_ccxt_timeframe
            from ccxt import RateLimitExceeded, DDoSProtection
        except ImportError:
            return pd.DataFrame()
        try:
            connector = CCXTConnector(default_type="spot" if spot else "swap")
            ccxt_tf = to_ccxt_timeframe(timeframe)
            _sym_fn = to_ccxt_spot_symbol if spot else to_ccxt_symbol
            frames = []
            for sym in syms:
                try:
                    ccxt_sym = _sym_fn(sym)
                    # limit=2 (daily `get`): also the completed candle before the forming one. Binance Vision
                    # publishes yesterday's file hours late; the merge fills only a day the store lacks (283 W4 #13).
                    snap = connector.snapshot(ccxt_sym, ccxt_tf, limit=limit)
                    if not snap.empty:
                        snap["symbol"] = sym
                        frames.append(snap)
                except (RateLimitExceeded, DDoSProtection):
                    raise
                except Exception as e:
                    log.debug("Crypto realtime snapshot failed for %s: %s", sym, e)
            if not frames:
                return pd.DataFrame()
            return pd.concat(frames, ignore_index=True)
        except (RateLimitExceeded, DDoSProtection):
            raise
        except Exception as e:
            log.debug("Crypto realtime fetch failed: %s", e)
            return pd.DataFrame()

    # ── INFO / SYMBOLS / SIZE ─────────────────────────────────────────

    def info(self, symbol=None, *, timeframe=None, source=None,
             market: Optional[str] = None) -> pd.DataFrame:
        source = self._resolve_source(source or "polygon", market) if market else source
        if symbol:
            src = source or "polygon"
            df = self._store.get_symbol_summary(src, symbol)
        else:
            df = self._store.get_summary(source, timeframe)
        if not df.empty:
            print(df.to_string(index=False))
        return df

    def _allowed_symbols_from_ticker_metadata(
        self,
        *,
        source: str,
        asset_types=None,
        exclude_asset_types=None,
        active_only: bool = False,
        tradable_only: bool = False,
        primary_exchanges=None,
        currency=None,
        strict: bool = True,
    ) -> Optional[set[str]]:
        include = _normalize_asset_type_filter(asset_types)
        exclude = _normalize_asset_type_filter(exclude_asset_types)
        exchanges = _normalize_upper_filter(primary_exchanges)
        currencies = _normalize_upper_filter(currency)
        if (
            include is None
            and exclude is None
            and not active_only
            and not tradable_only
            and exchanges is None
            and currencies is None
        ):
            return None
        tickers = self._store.read_tickers(source)
        if tickers.empty:
            msg = f"Ticker metadata is required for requested metadata filters: source={source!r}"
            if strict:
                raise ValueError(msg)
            log.warning(msg)
            return set()
        column_by_lower = {str(col).lower(): col for col in tickers.columns}

        def _require_column(candidates: tuple[str, ...], label: str):
            for candidate in candidates:
                col = column_by_lower.get(candidate.lower())
                if col is not None:
                    return col
            msg = f"Ticker metadata with {label} is required for requested metadata filters: source={source!r}"
            if strict:
                raise ValueError(msg)
            log.warning(msg)
            return None

        ticker_col = _require_column(("ticker", "symbol"), "ticker")
        if ticker_col is None:
            return set()
        needed_cols = [ticker_col]
        type_col = None
        if include is not None or exclude is not None:
            type_col = _require_column(("type", "asset_type", "asset_class"), "ticker/type")
            if type_col is None:
                return set()
            needed_cols.append(type_col)
        active_col = None
        if active_only:
            active_col = _require_column(("active", "is_active"), "active status")
            if active_col is None:
                return set()
            needed_cols.append(active_col)
        tradable_col = None
        if tradable_only:
            tradable_col = _require_column(("tradable", "is_tradable"), "tradable status")
            if tradable_col is None:
                return set()
            needed_cols.append(tradable_col)
        exchange_col = None
        if exchanges is not None:
            exchange_col = _require_column(("primary_exchange", "exchange", "primaryexchange"), "primary exchange")
            if exchange_col is None:
                return set()
            needed_cols.append(exchange_col)
        currency_col = None
        if currencies is not None:
            currency_col = _require_column(("currency_name", "currency", "trading_currency"), "currency")
            if currency_col is None:
                return set()
            needed_cols.append(currency_col)

        work = tickers[list(dict.fromkeys(needed_cols))].copy()
        work = work.rename(columns={ticker_col: "ticker"})
        work["ticker"] = work["ticker"].astype(str).str.upper()
        mask = pd.Series(True, index=work.index)
        if type_col is not None:
            work["_asset_type"] = work[type_col].map(_canonical_asset_type)
            if include is not None:
                mask &= work["_asset_type"].isin(include)
            if exclude is not None:
                mask &= ~work["_asset_type"].isin(exclude)
        if active_col is not None:
            mask &= _metadata_bool_series(work[active_col])
        if tradable_col is not None:
            mask &= _metadata_bool_series(work[tradable_col])
        if exchange_col is not None:
            mask &= work[exchange_col].fillna("").astype(str).str.strip().str.upper().isin(exchanges)
        if currency_col is not None:
            mask &= work[currency_col].fillna("").astype(str).str.strip().str.upper().isin(currencies)
        return set(work.loc[mask, "ticker"].astype(str).str.upper())

    def _resolve_asset_metadata_source(self, requested_source: str = None,
                                       *, data_source: str,
                                       market: Optional[str] = None) -> str:
        if requested_source:
            return self._resolve_source(requested_source, market)
        resolved_data_source = self._resolve_source(data_source, market)
        if resolved_data_source == "alpaca":
            for candidate in ("polygon", "eodhd"):
                tickers = self._store.read_tickers(candidate)
                columns_lower = {str(col).lower() for col in tickers.columns}
                if not tickers.empty and {"ticker", "type"}.issubset(columns_lower):
                    return candidate
        return resolved_data_source

    def _warn_if_otc_filter_unavailable(self, glob_path: str, *, exclude_otc: bool) -> None:
        if not exclude_otc:
            return
        try:
            from photondata import query as Q
            columns = Q.parquet_columns(glob_path)
        except Exception:
            columns = set()
        if "otc" not in columns:
            log.warning(
                "exclude_otc=True requested, but selector bars do not contain an 'otc' column; "
                "OTC filtering was not applied."
            )

    def symbols(self, *, timeframe: str = "1d", search: str = None,
                asset_type: str = None, asset_types=None,
                exclude_asset_types=None, asset_metadata_source: str = None,
                source: str = "polygon", market: Optional[str] = None) -> list[str]:
        source = self._resolve_source(source, market)
        syms = self._store.list_symbols(source, timeframe, adjusted=True)
        if not syms:
            syms = self._store.list_symbols(source, timeframe, adjusted=False)
        include_types = asset_types if asset_types is not None else asset_type
        metadata_source = self._resolve_asset_metadata_source(
            asset_metadata_source,
            data_source=source,
            market=market,
        )
        allowed = self._allowed_symbols_from_ticker_metadata(
            source=metadata_source,
            asset_types=include_types,
            exclude_asset_types=exclude_asset_types,
            strict=False,
        )
        if allowed is not None:
            syms = [s for s in syms if str(s).upper() in allowed]
        if search:
            syms = [s for s in syms if fnmatch.fnmatch(s, search.upper())]
        return syms

    def size(self, *, source=None) -> pd.DataFrame:
        df = self._store.get_disk_usage(source)
        if not df.empty:
            print(df.to_string(index=False))
        return df

    def rebuild_state(self, *, source: str = "polygon", write: bool = True) -> dict:
        """Rebuild state.json from parquet metadata for one source."""
        state = self._store.rebuild_state(source)
        if write:
            self._store.write_state(source, state)
        return state

    def migrate_intraday_equities_to_utc(self, *,
                                        sources: Optional[list[str]] = None,
                                        timeframes: Optional[list[str]] = None,
                                        dry_run: bool = True,
                                        confirm: bool = False,
                                        max_workers: int = 1,
                                        assume_ambiguous: str = "ET") -> pd.DataFrame:
        """Convert legacy equities intraday parquet timestamps from ET tz-naive → UTC tz-naive.

        This is an advanced, optional migration helper. Preferred migration is purge+redownload.

        Safety:
        - `dry_run=True` by default (no writes).
        - If `dry_run=False`, requires `confirm=True`.
        - Marks `<root>/<source>/meta.json` with `migration_in_progress=true` during writes.
        """
        if not dry_run and not confirm:
            raise ValueError("Refusing to migrate in-place without confirm=True (or use dry_run=True).")
        if sources is None:
            sources = ["polygon", "eodhd"]
        if isinstance(sources, str):
            sources = [sources]
        if timeframes is not None and isinstance(timeframes, str):
            timeframes = [timeframes]
        summary_rows: list[dict] = []

        def _guess_time_basis_equities(df_time: pd.Series) -> str:
            t = pd.to_datetime(df_time)
            if t.empty:
                return "ET"
            tod_s = (t.dt.hour.astype(int) * 3600 + t.dt.minute.astype(int) * 60 + t.dt.second.astype(int)).to_numpy()
            if (tod_s < 4 * 3600).any() or (tod_s > 20 * 3600).any():
                return "UTC"
            med = float(np.median(tod_s))
            if med < 15 * 3600:
                return "ET"
            if med > 16 * 3600:
                return "UTC"
            # Ambiguous partial-session data (e.g., sparse prints within 12:00–16:00).
            # In legacy stores, equities intraday was ET tz-naive; default to ET unless told otherwise.
            a = str(assume_ambiguous or "").upper().strip()
            if a in {"ET", "UTC"}:
                log.warning("Ambiguous intraday time basis; assuming %s for migration.", a)
                return a
            raise ValueError(f"Ambiguous intraday time basis and assume_ambiguous={assume_ambiguous!r}")

        for src in sources:
            if not (self.path / src).exists():
                continue
            meta = self._store.read_meta(src)
            if str(meta.get("intraday_time_basis", "") or "").upper() == "UTC":
                continue
            if not self._store.has_any_intraday_bars(src):
                continue
            bars_root = self.path / src / "bars"
            tfs = [d.name for d in bars_root.iterdir()
                   if d.is_dir() and self._store._is_intraday_timeframe(d.name)]
            if timeframes is not None:
                tfs = [tf for tf in tfs if tf in set(timeframes)]
            if not tfs:
                continue
            if not dry_run:
                self._store.set_migration_in_progress(src, in_progress=True, intraday_time_basis=meta.get("intraday_time_basis") or "ET")

            def _convert_one(tf: str, adjusted_flag: bool, sym: str) -> dict:
                p = self._store._symbol_path(src, tf, adjusted_flag, sym)
                with self._store.file_lock(src, p):
                    df_time = pd.read_parquet(p, columns=["time"])["time"]
                    t = pd.to_datetime(df_time)
                    # If parquet stores tz-aware datetimes, treat them as canonical UTC.
                    if getattr(t.dtype, "tz", None) is not None:
                        basis = "UTC"
                    else:
                        basis = _guess_time_basis_equities(df_time)
                    if basis == "UTC":
                        # Ensure tz-naive UTC storage (normalize tz-aware parquet if present).
                        if getattr(t.dtype, "tz", None) is not None:
                            t_naive = t.dt.tz_convert("UTC").dt.tz_localize(None)
                            if not dry_run:
                                df = pd.read_parquet(p)
                                df["time"] = pd.to_datetime(df["time"]).dt.tz_convert("UTC").dt.tz_localize(None)
                                self._store.write_symbol(src, sym, df, tf, adjusted_flag)
                            return {"source": src, "timeframe": tf, "adjusted": adjusted_flag, "symbols": 1,
                                    "rows": int(len(df_time)), "min_time": t_naive.min(), "max_time": t_naive.max(),
                                    "action": "normalize_utc_tzaware_to_naive"}
                        t_min, t_max = t.min(), t.max()
                        return {"source": src, "timeframe": tf, "adjusted": adjusted_flag, "symbols": 1,
                                "rows": int(len(df_time)), "min_time": t_min, "max_time": t_max,
                                "action": "skip_already_utc"}
                    df = pd.read_parquet(p)
                    t = pd.to_datetime(df["time"])
                    t_utc = (t.dt.tz_localize("US/Eastern", ambiguous="raise", nonexistent="raise")
                             .dt.tz_convert("UTC").dt.tz_localize(None))
                    if not dry_run:
                        df["time"] = t_utc
                        self._store.write_symbol(src, sym, df, tf, adjusted_flag)
                    return {"source": src, "timeframe": tf, "adjusted": adjusted_flag, "symbols": 1,
                            "rows": int(len(df)), "min_time": t.min(), "max_time": t.max(),
                            "action": "convert_et_to_utc"}

            jobs: list[tuple[str, bool, str]] = []
            for tf in tfs:
                for adj in (False, True):
                    for sym in self._store.list_symbols(src, tf, adj):
                        jobs.append((tf, adj, sym))
            if not jobs:
                continue
            if max_workers < 1:
                max_workers = 1
            if max_workers == 1:
                results = [_convert_one(tf, adj, sym) for tf, adj, sym in jobs]
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as ex:
                    futs = [ex.submit(_convert_one, tf, adj, sym) for tf, adj, sym in jobs]
                    results = [f.result() for f in futs]

            by_key: dict[tuple, dict] = {}
            for r in results:
                k = (r["source"], r["timeframe"], r["adjusted"], r["action"])
                agg = by_key.get(k)
                if agg is None:
                    by_key[k] = dict(r)
                else:
                    agg["symbols"] += r["symbols"]
                    agg["rows"] += r["rows"]
                    agg["min_time"] = _ts_min(agg["min_time"], r["min_time"])
                    agg["max_time"] = _ts_max(agg["max_time"], r["max_time"])
            summary_rows.extend(by_key.values())

            if not dry_run:
                self._store.set_intraday_time_basis_utc(src)
                self.rebuild_state(source=src, write=True)
        return pd.DataFrame(summary_rows).sort_values(["source", "timeframe", "adjusted", "action"]).reset_index(drop=True)

    # ── UNIVERSE / SQL ────────────────────────────────────────────────

    def _ranking_days(self, glob: str, source: str, timeframe: str, start, end, allowed_symbols):
        """The one rule for which stored days are ranked: ``(ranked_on, days to skip)``.

        Skipped are days the exchange was closed (US stock sources; the session table starts in 2000) and thin days,
        as after a refresh of only some symbols: fewer than half the names of the fullest of the last 20 days, so no
        later bar changes the answer. ``ranked_on`` maps each remaining day to itself, a thin one to the last full day.
        """
        from photondata import query as Q
        if timeframe != "1d":
            return pd.Series(dtype="datetime64[ns]"), []
        names = Q.ranking_input_counts(glob, start=start, end=end, allowed_symbols=allowed_symbols)
        skip = names.index[:0]
        if not ("crypto" in source or "futures" in source or self._is_non_us_source(source)):
            from photondata.sessions import _get_xnys_calendar
            sessions = _get_xnys_calendar().closes.index
            skip = names.index[(names.index >= sessions[0]) & ~names.index.isin(sessions)]
            names = names.drop(skip)
        thin = names.index[names < names.rolling(THIN_DAY_SESSIONS, min_periods=1).max() / 2]
        if "futures" in source:
            thin = thin[:0]   # few names, each with its own holidays: every stored day counts
        if len(thin):
            log.warning("%s: %d day(s) have bars for fewer than half of the names, newest %s with %d; "
                        "ranked lists of such a day are those of the last full day",
                        source, len(thin), thin[-1].date(), names[thin[-1]])
        days = names.index.to_series()
        return days.mask(days.isin(thin)).ffill(), skip.union(thin)

    @staticmethod
    def _ranking_start(start, timeframe: str, window: int, min_history_sessions, min_valid_bars_pct) -> Optional[str]:
        """First bar a ranking reads: for daily bars far enough before ``start`` that its first day has a full window."""
        if not start:
            return None
        start = parse_date(start)
        if timeframe == "1d":
            start = selector_query_start(start, {"selector": {"metric": {"lookback": window}, "eligibility": {
                "min_history_sessions": min_history_sessions, "min_valid_bars_pct": min_valid_bars_pct}}})
        return str(start)

    def universe_diagnostics(self, *, universe: dict, start=None, end=None,
                             source: str = "polygon", market: Optional[str] = None,
                             sync: Union[bool, str] = False,
                             source_opts: Optional[dict] = None) -> pd.DataFrame:
        """Return per-date diagnostics for a ranked universe selector."""
        from photondata import query as Q

        source_opts = source_opts or {}
        if market in ("crypto", "crypto-spot"):
            raise ValueError("universe_diagnostics is not supported for crypto markets (v1)")
        if market == "futures":
            raise ValueError("universe_diagnostics is for equities-style universes; futures are not supported (v1)")
        spec = validate_ranked_universe_v1(
            normalize_ranked_universe_spec(universe, default_output_source=source)
        )
        selector = dict(spec.get("selector") or {})
        selector_input = dict(selector.get("input") or {})
        metric = dict(selector.get("metric") or {})
        eligibility = dict(selector.get("eligibility") or {})
        top = int(selector.get("top") or 0)
        window = int(metric.get("lookback") or 63)
        method = str(metric.get("agg") or "median")
        by = ranked_pairs_metric_mode(spec)
        min_price = float(eligibility.get("min_price") or 1.0)
        min_periods = int(metric.get("min_periods") or effective_min_history(spec))
        ewm_alpha = float(metric.get("ewm_alpha") or 0.2)
        lag_sessions = int(selector.get("asof_lag_sessions") or 0)
        rank_source = str(selector_input.get("source") or source)
        rank_tf = str(selector_input.get("timeframe") or "1d")
        rank_adj = bool(selector_input.get("adjusted", False))
        resolved_rank_source = self._resolve_source(rank_source, market)
        metadata_source = self._resolve_asset_metadata_source(
            eligibility.get("asset_metadata_source"),
            data_source=resolved_rank_source,
            market=market,
        )
        allowed_symbols = self._allowed_symbols_from_ticker_metadata(
            source=metadata_source,
            asset_types=eligibility.get("asset_types"),
            exclude_asset_types=eligibility.get("exclude_asset_types"),
            active_only=bool(eligibility.get("active_only", False)),
            tradable_only=bool(eligibility.get("tradable_only", False)),
            primary_exchanges=eligibility.get("primary_exchanges"),
            currency=eligibility.get("currency"),
        )
        glob = self._store.glob_path(resolved_rank_source, rank_tf, rank_adj)
        first_day, last_day = (_bound_day(day, resolved_rank_source) for day in (start, end))
        selector_start = selector_query_start(first_day, spec)
        if sync is not False:
            selector_syms = self._ranked_selector_sync_symbols(
                resolved_rank_source,
                timeframe=rank_tf,
                adjusted=rank_adj,
            )
            if selector_syms:
                try:
                    self._ensure_data(
                        selector_syms,
                        start=selector_start,
                        end=end,
                        timeframe=rank_tf,
                        source=rank_source,
                        market=market,
                        force=(sync == "force"),
                        source_opts=source_opts,
                    )
                except Exception as exc:
                    log.warning("Ranked selector auto-sync failed: %s. Using local selector data.", exc)
        start_str = str(selector_start) if selector_start is not None else None
        end_str = str(last_day) if last_day is not None else None
        self._warn_if_otc_filter_unavailable(
            glob,
            exclude_otc=bool(eligibility.get("exclude_otc", False)),
        )
        ranked_on, skip_dates = self._ranking_days(
            glob, resolved_rank_source, rank_tf, start_str, end_str, allowed_symbols)
        diag = Q.ranked_diagnostics(
            glob,
            top=top,
            window=window,
            method=method,
            by=by,
            min_price=min_price,
            start=start_str,
            end=end_str,
            skip_dates=skip_dates.difference(ranked_on.index),   # a thin day is shown with its own counts
            ewm_alpha=ewm_alpha,
            min_periods=min_periods,
            allowed_symbols=allowed_symbols,
            min_history_sessions=eligibility.get("min_history_sessions"),
            min_valid_bars_pct=eligibility.get("min_valid_bars_pct"),
            exclude_otc=bool(eligibility.get("exclude_otc", False)),
        )
        if diag.empty:
            return diag
        diag["decision_time"] = pd.to_datetime(diag["time"]).dt.normalize()
        if lag_sessions > 0:
            dates = ranked_on.index
            if len(dates) <= lag_sessions:
                return diag.iloc[0:0].copy()
            mapping = {dates[i]: dates[i + lag_sessions] for i in range(len(dates) - lag_sessions)}
            decision_dates = pd.DatetimeIndex(pd.to_datetime(diag["decision_time"])).normalize()
            keep_mask = decision_dates.isin(mapping)
            diag = diag.loc[keep_mask].copy()
            if diag.empty:
                return diag
            diag["time"] = decision_dates[keep_mask].map(mapping)
        diag["time"] = pd.to_datetime(diag["time"]).dt.normalize()
        if start is not None:
            diag = diag.loc[diag["time"] >= first_day].copy()
        if end is not None and not diag.empty:
            diag = diag.loc[diag["time"] <= last_day].copy()
        return diag.sort_values("time").reset_index(drop=True)

    def universe(self, *, top: int = None, quantile: tuple = None,
                 rank: tuple = None, by: str = "nominal", window: int = 63,
                 method: str = "median", start=None, end=None,
                 min_price: float = 1.0, include: list[str] = None,
                 timeframe: str = "1d", adjusted: bool = True,
                 ewm_alpha: float = 0.2,
                 rank_adjusted: bool = False,
                 realtime: bool = True,
                 source: str = "polygon", asset_type: str = None,
                 asset_types=None, exclude_asset_types=None,
                 asset_metadata_source: str = None,
                 min_history_sessions: int = None,
                 min_valid_bars_pct: float = None,
                 exclude_otc: bool = False,
                 active_only: bool = False,
                 tradable_only: bool = False,
                 primary_exchanges=None,
                 currency=None) -> pd.DataFrame:
        """Select a dynamic universe of symbols by rolling ranking."""
        from photondata import query as Q
        source = self._resolve_source(source, None)
        if window < 1:
            raise ValueError("window must be >= 1")
        if method not in {"median", "mean", "ewm"}:
            raise ValueError("method must be one of: median, mean, ewm")
        by = str(by or "nominal").lower().strip()
        if by not in {"nominal", "volume"}:
            raise ValueError("by must be one of: nominal, volume")
        n_filters = sum(x is not None for x in [top, quantile, rank])
        if n_filters != 1:
            raise ValueError("Exactly one of top=, quantile=, rank= must be specified")
        if top is not None and top < 1:
            raise ValueError("top must be >= 1")
        if quantile is not None:
            if not isinstance(quantile, tuple) or len(quantile) != 2:
                raise ValueError("quantile must be a tuple: (q_min, q_max)")
            if not (0 <= quantile[0] <= quantile[1] <= 1):
                raise ValueError("quantile must satisfy 0 <= q_min <= q_max <= 1")
        if rank is not None:
            if not isinstance(rank, tuple) or len(rank) != 2:
                raise ValueError("rank must be a tuple: (rank_min, rank_max)")
            if rank[0] < 1 or rank[1] < rank[0]:
                raise ValueError("rank must satisfy rank_min >= 1 and rank_max >= rank_min")
        start_str = str(parse_date(start)) if start else None
        end_str = str(parse_date(end)) if end else None
        adjusted = adjusted and "crypto" not in source   # crypto has raw bars only
        # Ranking uses raw by default (more accurate historical nominal)
        rank_adj = rank_adjusted
        glob = self._store.glob_path(source, timeframe, rank_adj)
        metadata_source = self._resolve_asset_metadata_source(
            asset_metadata_source,
            data_source=source,
        )
        allowed_symbols = self._allowed_symbols_from_ticker_metadata(
            source=metadata_source,
            asset_types=asset_types if asset_types is not None else asset_type,
            exclude_asset_types=exclude_asset_types,
            active_only=active_only,
            tradable_only=tradable_only,
            primary_exchanges=primary_exchanges,
            currency=currency,
        )
        rank_start = self._ranking_start(start, timeframe, window, min_history_sessions, min_valid_bars_pct)
        _, skip_dates = self._ranking_days(glob, source, timeframe, rank_start, end_str, allowed_symbols)
        if top is not None:
            self._warn_if_otc_filter_unavailable(glob, exclude_otc=exclude_otc)
            df = Q.universe_top_n(glob, top, window, method, min_price, rank_start, end_str,
                                  ewm_alpha, by=by, allowed_symbols=allowed_symbols,
                                  min_history_sessions=min_history_sessions,
                                  min_valid_bars_pct=min_valid_bars_pct,
                                  exclude_otc=exclude_otc, skip_dates=skip_dates)
        elif quantile is not None:
            self._warn_if_otc_filter_unavailable(glob, exclude_otc=exclude_otc)
            df = Q.universe_quantile(glob, quantile[0], quantile[1], window, method,
                                     min_price, rank_start, end_str, ewm_alpha, by=by,
                                     allowed_symbols=allowed_symbols,
                                     min_history_sessions=min_history_sessions,
                                     min_valid_bars_pct=min_valid_bars_pct,
                                     exclude_otc=exclude_otc, skip_dates=skip_dates)
        else:
            self._warn_if_otc_filter_unavailable(glob, exclude_otc=exclude_otc)
            df = Q.universe_rank_range(glob, rank[0], rank[1], window, method,
                                       min_price, rank_start, end_str, ewm_alpha, by=by,
                                       allowed_symbols=allowed_symbols,
                                       min_history_sessions=min_history_sessions,
                                       min_valid_bars_pct=min_valid_bars_pct,
                                       exclude_otc=exclude_otc, skip_dates=skip_dates)
        df["time"] = pd.to_datetime(df["time"])
        if start:
            df = df[df["time"] >= parse_date(start)]
        if df.empty:
            return df
        end_str = str(df["time"].max())   # `include` rows stop here too: the live bar goes to the last day's names
        result = df.set_index(["time", "symbol"]).sort_index()
        # Ranked on raw bars: give the adjusted ones back. A raw price beside adjusted ones would read as a jump.
        if adjusted and not rank_adj and not is_daily_timeframe(timeframe):
            log.warning("universe(): %s prices are as traded; fd.get(universe=..., adjusted=True) adjusts them", timeframe)
        elif adjusted and not rank_adj:
            cols = ["open", "high", "low", "close", "volume"]
            adj_df = Q.fetch_symbols_data(self._store.glob_path(source, timeframe, True),
                                          result.index.unique("symbol").tolist(), start_str, end_str)
            adj_df["time"] = pd.to_datetime(adj_df["time"])
            kinds = _yahoo_symbol_kinds(source, result.index.unique("symbol"))   # its indices, futures: raw bars only
            raw_only = result.index.isin([s for s, kind in kinds.items() if kind != "equity"], level="symbol")
            result[cols] = pd.concat([adj_df.set_index(["time", "symbol"])[cols],
                                      result.loc[raw_only, cols]]).reindex(result.index)
            missing = result.index[result["close"].isna()].get_level_values("symbol")
            if len(missing):
                log.warning("%s: %d ranked row(s) have no adjusted bar, their prices and volume are empty: %s",
                            source, len(missing), ", ".join(missing.unique()[:20]))
        # Handle include symbols
        if include:
            include_syms = normalize_symbols(include)
            inc_glob = self._store.glob_path(source, timeframe, adjusted)
            inc_df = Q.fetch_symbols_data(inc_glob, include_syms, start_str, end_str)
            if not inc_df.empty:
                inc_df["time"] = pd.to_datetime(inc_df["time"])
                inc_df = inc_df.set_index(["time", "symbol"]).sort_index()
                result = pd.concat([result, inc_df]).sort_index()
                result = result[~result.index.duplicated(keep="first")]
        if realtime and not result.empty and timeframe == "1d":
            result = self._universe_append_realtime(result, source, end)
        return result

    def _universe_append_realtime(self, result: pd.DataFrame,
                                   source: str, end) -> pd.DataFrame:
        """Append today's partial candle for current universe members."""
        if self._is_non_us_source(source):
            return result
        last_time = result.index.get_level_values("time").max()
        mask = result.index.get_level_values("time") == last_time
        last_day_syms = result.index.get_level_values("symbol")[mask].unique().tolist()
        is_crypto = "crypto" in source
        is_futures = "databento" in source or "futures" in source
        if is_futures:
            log.debug("Futures realtime not available (no snapshot connector)")
            return result
        if is_crypto:
            if not self._should_fetch_realtime_crypto(end):
                return result
            spot = "spot" in source
            rt = self._fetch_crypto_realtime(last_day_syms, "1d", spot=spot)
            if rt.empty:
                return result
            return self._merge_crypto_realtime(result, rt, single=False,
                                               syms=last_day_syms)
        end_ts = parse_date(end) if end else None
        if not self._should_fetch_realtime(end_ts):
            return result
        rt = self._fetch_realtime_candle(source, last_day_syms, columns=None)
        if rt.empty:
            return result
        return self._merge_realtime(result, rt, single=False, syms=last_day_syms)

    def sql(self, query: str, *, timeframe: str = "1d", adjusted: bool = True,
            source: str = "polygon") -> pd.DataFrame:
        """Run raw SQL against the parquet store. Table name is 'data'."""
        from photondata import query as Q
        source = self._resolve_source(source, None)
        if not is_daily_timeframe(timeframe) and source in {"polygon", "eodhd"}:
            self._store.assert_intraday_utc_schema(
                source, allow_legacy_intraday=self._allow_legacy_intraday)
        glob = self._store.glob_path(source, timeframe, adjusted)
        return Q.sql(glob, query)

    def top_symbols_by_volume(self, *, top: int = 1000, window: int = 63,
                              as_of=None, start=None, end=None, min_price: float = 0.0,
                              timeframe: str = "1d", adjusted: bool = False,
                              source: str = "polygon", asset_type: str = None,
                              asset_types=None, exclude_asset_types=None,
                              asset_metadata_source: str = None,
                              min_history_sessions: int = None,
                              min_valid_bars_pct: float = None,
                              exclude_otc: bool = False,
                              active_only: bool = False,
                              tradable_only: bool = False,
                              primary_exchanges=None,
                              currency=None) -> list[str]:
        """Pick top symbols by rolling average volume on one anchor date."""
        from photondata import query as Q
        source = self._resolve_source(source, None)
        if top < 1:
            raise ValueError("top must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        if not is_daily_timeframe(timeframe):
            raise ValueError("timeframe must be daily for top_symbols_by_volume")
        metadata_source = self._resolve_asset_metadata_source(
            asset_metadata_source,
            data_source=source,
        )
        allowed_symbols = self._allowed_symbols_from_ticker_metadata(
            source=metadata_source,
            asset_types=asset_types if asset_types is not None else asset_type,
            exclude_asset_types=exclude_asset_types,
            active_only=active_only,
            tradable_only=tradable_only,
            primary_exchanges=primary_exchanges,
            currency=currency,
        )
        as_of_str = str(parse_date(as_of).date()) if as_of else None
        start_str = self._ranking_start(start, timeframe, window, min_history_sessions, min_valid_bars_pct)
        end_str = str(parse_date(end).date()) if end else None
        glob = self._store.glob_path(source, timeframe, adjusted)
        self._warn_if_otc_filter_unavailable(glob, exclude_otc=exclude_otc)
        end_str = min(filter(None, (as_of_str, end_str)), default=None)
        ranked_on, skip_dates = self._ranking_days(glob, source, timeframe, start_str, end_str, allowed_symbols)
        if start and timeframe == "1d" and not (ranked_on.index >= parse_date(start)).any():
            return []
        df = Q.top_symbols_by_volume(
            glob_path=glob,
            top=top,
            window=window,
            min_price=min_price,
            start=start_str,
            end=end_str,
            skip_dates=skip_dates,
            allowed_symbols=allowed_symbols,
            min_history_sessions=min_history_sessions,
            min_valid_bars_pct=min_valid_bars_pct,
            exclude_otc=exclude_otc,
        )
        if df.empty:
            return []
        return df["symbol"].astype(str).str.upper().drop_duplicates().tolist()

    # ── INDEX CONSTITUENTS (POINT-IN-TIME) ────────────────────────────

    _INDEX_CACHE_SCHEMA_VERSION = 1
    _INDEX_PROVIDER_EODHD = "eodhd"
    _INDEX_PROVIDER_COMMUNITY = "community"   # free S&P 500 list, see photondata._sp500_community
    _INDEX_OPEN_END = pd.Timestamp.max.normalize()
    _INDEX_CACHE_MAX_AGE = pd.Timedelta(days=30)
    _INDEX_CLASS_SHARE_RE = re.compile(r"^([A-Z]+)-([A-Z]{1,2})$")

    _EODHD_OLD_SUFFIX_RE = re.compile(r"_OLD\d*$")

    @staticmethod
    def _normalize_membership_symbol(raw: str) -> str:
        """Normalize a vendor symbol to FlexData-style tickers (conservative).

        Invariants:
        - Idempotent.
        - Uppercase.
        - Convert obvious class-share dashes (e.g. BRK-B → BRK.B).
        - Strip unambiguous EODHD-style US suffix: AAPL.US → AAPL.
        - Drop EODHD _OLD/_OLD1 suffixes (delisted/renamed tickers no provider can resolve).
        """
        if raw is None:
            return ""
        s = str(raw).strip().upper()
        if not s:
            return ""
        if s.endswith(".US") and len(s) > 3:
            s = s[:-3]
        if FlexData._EODHD_OLD_SUFFIX_RE.search(s):
            return ""
        m = FlexData._INDEX_CLASS_SHARE_RE.match(s)
        if m:
            s = f"{m.group(1)}.{m.group(2)}"
        return s

    def _index_cache_paths(self, *, provider: str, index: str) -> tuple[Path, Path]:
        prov = str(provider).strip().lower()
        idx = str(index).strip().upper()
        safe = idx.replace("/", "_")
        base = self.path / "indices" / prov
        return base / f"{safe}.parquet", base / f"{safe}.meta.json"

    @classmethod
    def _normalize_index_event_dates(
        cls,
        df: pd.DataFrame,
        *,
        start_col: str,
        end_col: str,
    ) -> pd.DataFrame:
        out = df.copy()
        start = out[start_col].replace(["0000-00-00", ""], pd.NA)
        end = out[end_col].replace(["0000-00-00", ""], pd.NA)
        out["start_date"] = pd.to_datetime(start, errors="coerce").dt.normalize()
        out["end_date"] = pd.to_datetime(end, errors="coerce").dt.normalize()
        out["start_date"] = out["start_date"].fillna(pd.Timestamp("1900-01-01"))

        active_col = next(
            (
                name
                for name in ("is_active_now", "IsActiveNow", "isactivenow")
                if name in out.columns
            ),
            None,
        )
        active = pd.Series(False, index=out.index)
        if active_col is not None:
            active_raw = out[active_col]
            active = pd.to_numeric(active_raw, errors="coerce").eq(1) | (
                active_raw
                .astype(str)
                .str.strip()
                .str.lower()
                .isin({"true", "yes"})
            )
        out.loc[out["end_date"].isna() | active, "end_date"] = cls._INDEX_OPEN_END
        return out

    @classmethod
    def _index_cache_age(cls, meta: dict) -> Optional[pd.Timedelta]:
        raw = meta.get("fetched_at") if isinstance(meta, dict) else None
        if not raw:
            return None
        try:
            fetched_at = pd.Timestamp(raw)
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.tz_localize("UTC")
            else:
                fetched_at = fetched_at.tz_convert("UTC")
            return pd.Timestamp.now("UTC") - fetched_at
        except Exception:
            return None

    def _read_index_cache(self, *, provider: str, index: str) -> tuple[pd.DataFrame, dict]:
        data_p, meta_p = self._index_cache_paths(provider=provider, index=index)
        if not data_p.exists():
            return pd.DataFrame(), {}
        try:
            df = pd.read_parquet(data_p)
        except Exception as e:
            log.warning("Index cache read failed (%s): %s", data_p, e)
            return pd.DataFrame(), {}
        meta = {}
        if meta_p.exists():
            try:
                with open(meta_p) as f:
                    meta = json.load(f) or {}
            except Exception as e:
                log.warning("Index cache meta read failed (%s): %s", meta_p, e)
        if {"start_date", "end_date"}.issubset(df.columns):
            try:
                df = self._normalize_index_event_dates(
                    df,
                    start_col="start_date",
                    end_col="end_date",
                )
            except Exception as e:
                log.warning("Index cache normalization failed (%s): %s", data_p, e)
                return pd.DataFrame(), meta
        return df, meta

    def _write_index_cache(self, *, provider: str, index: str, df: pd.DataFrame,
                           extra: Optional[dict] = None):
        data_p, meta_p = self._index_cache_paths(provider=provider, index=index)
        data_p.parent.mkdir(parents=True, exist_ok=True)
        import pyarrow.parquet as pq
        from photondata._index_end_dates import marked_table
        with atomic_replace(data_p) as tmp:
            pq.write_table(marked_table(df), tmp)
        meta = {
            "schema_version": self._INDEX_CACHE_SCHEMA_VERSION,
            "provider": str(provider),
            "index": str(index),
            "fetched_at": pd.Timestamp.now("UTC").isoformat(),
            **(extra or {}),
        }
        with atomic_replace(meta_p) as meta_tmp:
            with open(meta_tmp, "w") as f:
                json.dump(meta, f, indent=2, default=str)

    def _load_index_file(self, provider: dict) -> pd.DataFrame:
        path = provider.get("path")
        if not path:
            raise ValueError("provider.kind='file' requires provider.path")
        p = Path(str(path)).expanduser()
        fmt = str(provider.get("format") or "").lower().strip()
        if not fmt:
            fmt = "parquet" if p.suffix.lower() in {".parquet", ".pq"} else "csv"
        if fmt == "csv":
            return pd.read_csv(p)
        if fmt == "parquet":
            return pd.read_parquet(p)
        raise ValueError(f"Unsupported file provider format: {fmt!r}")

    @staticmethod
    def _detect_index_file_schema(df: pd.DataFrame) -> str:
        cols = {str(c).lower() for c in df.columns}
        if {"symbol", "start_date", "end_date"}.issubset(cols) or {"ticker", "startdate", "enddate"}.issubset(cols):
            return "events"
        if "tickers" in cols or "tickers2" in cols:
            return "snapshot"
        if {"date", "symbol"}.issubset(cols):
            return "pairs"
        raise ValueError(f"Could not detect index file schema from columns={sorted(cols)}")

    def _index_membership_pairs_from_file(self, *, provider: dict, dates: pd.DatetimeIndex) -> pd.MultiIndex:
        df = self._load_index_file(provider)
        schema = str(provider.get("schema") or "auto").lower().strip()
        if schema == "auto":
            schema = self._detect_index_file_schema(df)
        if schema == "pairs":
            df = df.rename(columns={c: str(c).lower() for c in df.columns})
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df["symbol"] = df["symbol"].astype(str).map(self._normalize_membership_symbol)
            df = df[(df["date"].isin(dates)) & (df["symbol"] != "")]
            idx = pd.MultiIndex.from_frame(df[["date", "symbol"]], names=["date", "symbol"])
            return idx.drop_duplicates()
        if schema == "events":
            df = df.rename(columns={c: str(c).lower() for c in df.columns})
            sym_col = "symbol" if "symbol" in df.columns else "ticker"
            df["symbol"] = df[sym_col].astype(str).map(self._normalize_membership_symbol)
            start_col = "start_date" if "start_date" in df.columns else ("startdate" if "startdate" in df.columns else None)
            end_col = "end_date" if "end_date" in df.columns else ("enddate" if "enddate" in df.columns else None)
            if start_col is None or end_col is None:
                raise ValueError("events schema requires start_date/end_date columns")
            df = self._normalize_index_event_dates(df, start_col=start_col, end_col=end_col)
            out_dates = dates.values.astype("datetime64[ns]")
            pairs = []
            for _, r in df.iterrows():
                sym = r["symbol"]
                if not sym:
                    continue
                s = np.datetime64(r["start_date"].to_datetime64())
                e = np.datetime64(r["end_date"].to_datetime64())
                mask = (out_dates >= s) & (out_dates <= e)
                if not mask.any():
                    continue
                d = dates[mask]
                pairs.append(pd.MultiIndex.from_product([d, [sym]], names=["date", "symbol"]))
            return pairs[0].append(pairs[1:]) if pairs else pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"])
        if schema == "snapshot":
            df = df.rename(columns={c: str(c).lower() for c in df.columns})
            if "date" not in df.columns:
                raise ValueError("snapshot schema requires 'date' column")
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df.sort_values("date")
            # pick tickers source
            tickers_series = None
            if "tickers2" in df.columns:
                tickers_series = df["tickers2"]
            elif "tickers" in df.columns:
                tickers_series = df["tickers"]
            else:
                raise ValueError("snapshot schema requires 'tickers' or 'tickers2'")
            def _to_list(x):
                if x is None or (isinstance(x, float) and np.isnan(x)):
                    return []
                if isinstance(x, list):
                    return x
                if isinstance(x, str):
                    s = x.strip()
                    if not s:
                        return []
                    if s.startswith("[") and s.endswith("]"):
                        try:
                            import ast
                            v = ast.literal_eval(s)
                            return v if isinstance(v, list) else []
                        except Exception:
                            return []
                    return [t.strip() for t in s.split(",") if t.strip()]
                return []
            df["_tickers"] = tickers_series.apply(_to_list)
            req = pd.DataFrame({"date": dates}).sort_values("date")
            merged = pd.merge_asof(req, df[["date", "_tickers"]], on="date", direction="backward")
            merged["_tickers"] = merged["_tickers"].apply(lambda x: x if isinstance(x, list) else [])
            exploded = merged.explode("_tickers")
            exploded = exploded[exploded["_tickers"].notna()]
            exploded["symbol"] = exploded["_tickers"].astype(str).map(self._normalize_membership_symbol)
            exploded = exploded[exploded["symbol"] != ""]
            idx = pd.MultiIndex.from_frame(exploded[["date", "symbol"]], names=["date", "symbol"])
            return idx.drop_duplicates()
        raise ValueError(f"Unknown index file schema: {schema!r}")

    def index_constituent_events(self, index: str, *, provider: Union[str, dict] = "eodhd",
                                 refresh: bool = False, cache: bool = True, offline: bool = False) -> pd.DataFrame:
        """Return interval-style index membership events (best-effort for file providers).

        Vendor (EODHD) membership is corrected for ticker changes: a row that
        still lists a ticker after the provider renamed it is relabelled to the
        current ticker, and ``data/ticker_overrides.json`` membership
        corrections replace the listed symbols. The cache keeps the vendor rows.
        File providers are returned as given.
        """
        events = self._index_constituent_events_raw(
            index, provider=provider, refresh=refresh, cache=cache, offline=offline)
        if isinstance(provider, dict):
            return events
        corrections = ticker_history.load_overrides()["membership"].get(str(index).strip().upper())
        if str(provider).lower().strip() != self._INDEX_PROVIDER_COMMUNITY:
            return ticker_history.translate_index_events(
                events, ticker_history.membership_aliases(self._provider_rename_maps()), corrections)
        # The free list names each member by its ticker on the day (see _sp500_community), so the
        # rename map shipped with the package (FB -> META) applies too. Nothing is dated before
        # the list starts (the Paramount correction would start in 1994).
        renames = [*self._provider_rename_maps(), self._store._default_rename_map()]
        out = ticker_history.translate_index_events(
            events, ticker_history.membership_aliases(renames), corrections, ends_at_rename=True)
        if not out.empty and not events.empty:
            out["start_date"] = out["start_date"].clip(lower=events["start_date"].min())
        return out

    def _provider_rename_maps(self) -> list[dict]:
        """Provider-derived rename entries from every source store (read-only)."""
        maps = []
        for path in sorted(self.path.glob("*/symbol_renames.json")):
            try:
                with open(path) as f:
                    data = json.load(f)
            except Exception as e:
                log.warning("Could not read rename map %s: %s", path, e)
                continue
            maps.append({k: v for k, v in data.items() if ticker_history.is_provider_entry(v)})
        return maps

    def _index_constituent_events_raw(self, index: str, *, provider: Union[str, dict] = "eodhd",
                                      refresh: bool = False, cache: bool = True,
                                      offline: bool = False) -> pd.DataFrame:
        if isinstance(provider, dict):
            kind = str(provider.get("kind") or "").lower().strip()
            if kind != "file":
                raise ValueError(f"Unknown provider kind: {kind!r}")
            schema = str(provider.get("schema") or "auto").lower().strip()
            df = self._load_index_file(provider)
            if schema == "auto":
                schema = self._detect_index_file_schema(df)
            if schema != "events":
                raise ValueError("index_constituent_events only supports file schema='events'; use index_membership() for snapshot/pairs")
            df = df.rename(columns={c: str(c).lower() for c in df.columns})
            sym_col = "symbol" if "symbol" in df.columns else "ticker"
            df["vendor_code"] = df[sym_col].astype(str)
            df["symbol"] = df["vendor_code"].map(self._normalize_membership_symbol)
            start_col = "start_date" if "start_date" in df.columns else ("startdate" if "startdate" in df.columns else None)
            end_col = "end_date" if "end_date" in df.columns else ("enddate" if "enddate" in df.columns else None)
            if start_col is None or end_col is None:
                raise ValueError("events schema requires start_date/end_date columns")
            df = self._normalize_index_event_dates(df, start_col=start_col, end_col=end_col)
            df = df[df["symbol"] != ""]
            return df[["symbol", "vendor_code", "start_date", "end_date"]].reset_index(drop=True)
        prov = str(provider or self._INDEX_PROVIDER_EODHD).lower().strip()
        if prov == self._INDEX_PROVIDER_COMMUNITY:
            return self._community_index_events(index, refresh=refresh, cache=cache, offline=offline)
        if prov != self._INDEX_PROVIDER_EODHD:
            raise ValueError(f"Unsupported provider: {prov!r}")

        if offline and (refresh or not cache):
            raise ValueError(
                "offline=True requires cache=True and refresh=False; refusing index membership network access"
            )

        cached = pd.DataFrame()
        if cache:
            cached, meta = self._read_index_cache(provider=prov, index=index)
            if not cached.empty and not refresh:
                age = self._index_cache_age(meta)
                if age is not None and age <= self._INDEX_CACHE_MAX_AGE:
                    return cached
                if age is None:
                    log.warning(
                        "Index constituent cache age is unknown for index=%s provider=%s",
                        index,
                        prov,
                    )
                else:
                    log.warning(
                        "Index constituent cache is stale for index=%s provider=%s age_days=%.1f fetched_at=%s",
                        index,
                        prov,
                        age / pd.Timedelta(days=1),
                        meta.get("fetched_at"),
                    )
                if offline:
                    return cached
            if offline:
                raise ValueError(
                    f"Index membership cache missing for index={index!r} provider={prov!r} (offline=True). "
                    "Pre-fetch constituents in a separate job (refresh=True) so live usage does not make network calls."
                )

        try:
            c = self._get_connector("eodhd")
            rows = c.get_constituents_history(index_symbol=index)
            if not rows:
                raise ValueError(f"No HistoricalTickerComponents found for index={index!r} via provider={prov!r}")
            df = pd.DataFrame(rows)
            if df.empty:
                raise ValueError(f"No HistoricalTickerComponents found for index={index!r} via provider={prov!r}")
            df["vendor_code"] = df.get("Code").astype(str)
            df["symbol"] = df["vendor_code"].map(self._normalize_membership_symbol)
            df["name"] = df.get("Name", "")
            df["is_active_now"] = df.get("IsActiveNow")
            df["is_delisted"] = df.get("IsDelisted")
            df = self._normalize_index_event_dates(df, start_col="StartDate", end_col="EndDate")
            df = df[df["symbol"] != ""].copy()
            dup = df.groupby("symbol")["vendor_code"].nunique()
            collisions = dup[dup > 1]
            if not collisions.empty:
                bad = collisions.index.tolist()[:20]
                raise ValueError(f"Symbol normalization collision for index={index!r}: {bad}")
            out = df[["symbol", "vendor_code", "start_date", "end_date", "name", "is_active_now", "is_delisted"]].reset_index(drop=True)
        except Exception as e:
            if not cached.empty:
                log.warning(
                    "Index constituent refresh failed for index=%s provider=%s; using stale cache: %s",
                    index,
                    prov,
                    e,
                )
                return cached
            raise
        from photondata._index_end_dates import to_last_day_in
        out = to_last_day_in(out)   # vendor end = first day out; stored and returned as the last member day
        if cache:
            self._write_index_cache(provider=prov, index=index, df=out)
        return out

    def _community_index_events(self, index: str, *, refresh: bool, cache: bool,
                                offline: bool) -> pd.DataFrame:
        """The free S&P 500 list as stored events; downloaded once per pinned version."""
        from photondata import _sp500_community as community
        if str(index).strip().upper() != "GSPC.INDX":
            raise ValueError(f"provider='community' has only the S&P 500 (GSPC.INDX), not {index!r}")
        prov = self._INDEX_PROVIDER_COMMUNITY
        if offline and (refresh or not cache):
            raise ValueError(
                "offline=True requires cache=True and refresh=False; refusing index membership network access"
            )
        if cache and not refresh:
            cached, meta = self._read_index_cache(provider=prov, index=index)
            if not cached.empty and (meta.get("commit") == community.COMMIT or offline):
                if meta.get("commit") != community.COMMIT:
                    log.warning("The stored free S&P 500 list is from commit %s, not %s; offline=True keeps it",
                                meta.get("commit"), community.COMMIT)
                return cached
            if offline:
                raise ValueError(
                    "The free S&P 500 list is not stored yet (offline=True). Read it once with network "
                    "access, for example fd.index_constituent_events('GSPC.INDX', provider='community')."
                )
        rows = community.download(self._index_cache_paths(provider=prov, index=index)[0].parent)
        out = pd.DataFrame({
            "symbol": rows["ticker"].map(self._normalize_membership_symbol),
            "vendor_code": rows["ticker"],
            "start_date": rows["start_date"],
            "end_date": rows["end_date"],
        })
        out = self._normalize_index_event_dates(out, start_col="start_date", end_col="end_date")
        unusable = out["symbol"] == ""
        if unusable.any():
            log.warning("Free S&P 500 list: no usable ticker in rows %s; they are left out",
                        out.loc[unusable, "vendor_code"].tolist())
        out = out[~unusable].reset_index(drop=True)
        if cache:
            self._write_index_cache(provider=prov, index=index, df=out,
                                    extra={"source": community.url(community.FILE), "commit": community.COMMIT})
        return out

    def _report_unserved_members(self, df: pd.DataFrame, index: str, provider, start, end,
                                 served, source: str) -> None:
        """Name the members listed in [start, end] that have no bar on any member day.

        They are not in the panel: no price file, a file that misses those days, or a ticker the
        source files under another name. ``end`` is the read's effective end, so a member joining
        after a timestamp end is not named.
        """
        listed = set(self.index_symbols(index, start=start, end=end, provider=provider))
        unserved = sorted(listed - {str(s).upper() for s in served})
        if not unserved:
            return
        df.attrs["universe_members_without_prices"] = unserved
        log.warning(
            "Universe %s: %d of %d listed members have no %s bars on their member days: %s%s "
            "(all in df.attrs['universe_members_without_prices'])",
            index, len(unserved), len(listed), source, ", ".join(unserved[:20]),
            " ..." if len(unserved) > 20 else "")

    def _sp500_shorthand_provider(self, universe_provider) -> str:
        """``universe="sp500"`` reads EODHD, unless there is neither an EODHD key nor stored EODHD history."""
        eodhd = self._INDEX_PROVIDER_EODHD
        if universe_provider is not None or self._index_cache_paths(provider=eodhd, index="GSPC.INDX")[0].exists():
            return eodhd
        from photondata.connectors.eodhd import resolve_api_key
        if resolve_api_key(self._connector_kwargs(eodhd)[1].get("api_key")):
            return eodhd
        from photondata._sp500_community import LAST_CHANGE
        log.warning(
            "universe='sp500': no EODHD key and no stored EODHD history, so the free community S&P 500 list "
            "is used (approximate, last change %s). Free price sources lack most delisted stocks, so "
            "results can look better than reality. Pass universe_provider='community' or 'eodhd' to choose.",
            LAST_CHANGE)
        return self._INDEX_PROVIDER_COMMUNITY

    def index_members(self, index: str, *, as_of, provider: Union[str, dict] = "eodhd", **kw) -> list[str]:
        d = pd.Timestamp(as_of).normalize()
        if isinstance(provider, dict):
            pairs = self.index_membership(index, dates=[d], provider=provider, **{k: v for k, v in kw.items() if k in {"refresh", "cache"}})
            if len(pairs) == 0:
                return []
            syms = pd.Index(pairs.get_level_values("symbol")).astype(str).dropna().unique().tolist()
            return sorted(syms)
        ev = self.index_constituent_events(index, provider=provider, **{k: v for k, v in kw.items() if k in {"refresh", "cache", "offline"}})
        m = (ev["start_date"] <= d) & (ev["end_date"] >= d)
        return sorted(ev.loc[m, "symbol"].astype(str).dropna().unique().tolist())

    def index_symbols(self, index: str, *, start=None, end=None, provider: Union[str, dict] = "eodhd", **kw) -> list[str]:
        s = pd.Timestamp(start).normalize() if start is not None else None
        e = pd.Timestamp(end).normalize() if end is not None else None
        if isinstance(provider, dict):
            kind = str(provider.get("kind") or "").lower().strip()
            if kind != "file":
                raise ValueError(f"Unknown provider kind: {kind!r}")
            df = self._load_index_file(provider)
            schema = str(provider.get("schema") or "auto").lower().strip()
            if schema == "auto":
                schema = self._detect_index_file_schema(df)
            df = df.rename(columns={c: str(c).lower() for c in df.columns})
            if schema == "pairs":
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                if s is not None:
                    df = df[df["date"] >= s]
                if e is not None:
                    df = df[df["date"] <= e]
                syms = df["symbol"].astype(str).map(self._normalize_membership_symbol)
                return sorted({x for x in syms.tolist() if x})
            if schema == "snapshot":
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                df = df.sort_values("date")
                if e is not None:
                    df = df[df["date"] <= e]
                if s is not None and not df.empty:
                    # Union over the effective membership snapshots used in [start, end]:
                    # all snapshots within range plus the single snapshot immediately prior to start
                    # (defines membership at start until the next snapshot).
                    in_range = df[df["date"] >= s]
                    prev = df[df["date"] < s].tail(1)
                    df = pd.concat([prev, in_range], ignore_index=True) if not prev.empty else in_range
                col = "tickers2" if "tickers2" in df.columns else "tickers"
                all_syms = set()
                def _to_list(x):
                    if x is None or (isinstance(x, float) and np.isnan(x)):
                        return []
                    if isinstance(x, list):
                        return x
                    if isinstance(x, str):
                        s0 = x.strip()
                        if not s0:
                            return []
                        if s0.startswith("[") and s0.endswith("]"):
                            try:
                                import ast
                                v = ast.literal_eval(s0)
                                return v if isinstance(v, list) else []
                            except Exception:
                                return []
                        return [t.strip() for t in s0.split(",") if t.strip()]
                    return []
                for x in df[col].tolist():
                    for p in _to_list(x):
                        sym = self._normalize_membership_symbol(p)
                        if sym:
                            all_syms.add(sym)
                return sorted(all_syms)
            if schema == "events":
                sym_col = "symbol" if "symbol" in df.columns else "ticker"
                df["symbol"] = df[sym_col].astype(str).map(self._normalize_membership_symbol)
                start_col = "start_date" if "start_date" in df.columns else ("startdate" if "startdate" in df.columns else None)
                end_col = "end_date" if "end_date" in df.columns else ("enddate" if "enddate" in df.columns else None)
                if start_col is None or end_col is None:
                    raise ValueError("events schema requires start_date/end_date columns")
                df = self._normalize_index_event_dates(df, start_col=start_col, end_col=end_col)
                if s is not None:
                    df = df[df["end_date"] >= s]
                if e is not None:
                    df = df[df["start_date"] <= e]
                return sorted({x for x in df["symbol"].tolist() if x})
            raise ValueError(f"Unknown index file schema: {schema!r}")
        ev = self.index_constituent_events(index, provider=provider, **{k: v for k, v in kw.items() if k in {"refresh", "cache", "offline"}})
        if s is not None:
            ev = ev[ev["end_date"] >= s]
        if e is not None:
            ev = ev[ev["start_date"] <= e]
        return sorted(ev["symbol"].astype(str).dropna().unique().tolist())

    def index_membership(self, index: str, *, dates: Union[pd.DatetimeIndex, list], provider: Union[str, dict] = "eodhd", **kw) -> pd.MultiIndex:
        dates = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize()
        dates = dates.dropna().unique().sort_values()
        if dates.empty:
            return pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"])
        if isinstance(provider, dict):
            return self._index_membership_pairs_from_file(provider=provider, dates=dates)
        ev = self.index_constituent_events(index, provider=provider, **{k: v for k, v in kw.items() if k in {"refresh", "cache", "offline"}})
        out_dates = dates.values.astype("datetime64[ns]")
        pairs = []
        for _, r in ev.iterrows():
            sym = str(r["symbol"])
            if not sym:
                continue
            s = np.datetime64(pd.Timestamp(r["start_date"]).to_datetime64())
            e = np.datetime64(pd.Timestamp(r["end_date"]).to_datetime64())
            mask = (out_dates >= s) & (out_dates <= e)
            if not mask.any():
                continue
            d = dates[mask]
            pairs.append(pd.MultiIndex.from_product([d, [sym]], names=["date", "symbol"]))
        return pairs[0].append(pairs[1:]) if pairs else pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"])

    # ── ENHANCED DAILY ────────────────────────────────────────────────

    def enhanced_daily(self, symbols=None, *, start=None, end=None,
                       intraday_tf: str = "5m", mode: str = "candle",
                       timepoints=None, adjusted: bool = True,
                       source: str = "polygon", max_workers: int = 8) -> pd.DataFrame:
        """Build enhanced daily candles with intraday price snapshots at time points."""
        from photondata.transforms import enhanced_daily as _enhanced_daily
        return _enhanced_daily(
            self, symbols, start=start, end=end, intraday_tf=intraday_tf,
            mode=mode, timepoints=timepoints, adjusted=adjusted,
            source=source, max_workers=max_workers,
        )

    # ── CLEAR ─────────────────────────────────────────────────────────

    @staticmethod
    def _clear_source_dir_preserving_fundamentals(src_dir: Path):
        """Remove everything under a source directory except the fundamentals
        subtree and its dedicated state files, plus IBKR short-stock and fee-rate archives
        and the Yahoo earnings dates.

        Fundamentals use their own store (`fundamentals/` + `fundamentals_state.json`
        + `fundamentals_state.lock`) and are deleted exclusively via
        `clear_fundamentals()`. Bar `clear()` must never destroy them or the
        independent IBKR short-stock snapshot history.
        """
        import shutil
        preserved = {"fundamentals", "fundamentals_state.json", "fundamentals_state.lock", ".locks", "shortstock", "fee_rate", "earnings"}  # live writers hold locks
        if not src_dir.exists():
            return
        for child in src_dir.iterdir():
            if child.name in preserved:
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()

    def clear(self, symbols=None, *, timeframe=None, adjusted=None,
              source=None, market: Optional[str] = None, confirm: bool = False):
        if market or source is not None:
            source = self._resolve_source(source or "polygon", market)
        if adjusted is not None and symbols is None and timeframe is None:
            raise ValueError("clear(adjusted=...) needs symbols or timeframe")
        if symbols is None and timeframe is None and source is None:
            if not confirm:
                raise ValueError("Clearing all data requires confirm=True")
            if self.path.exists():
                for src_dir in [d for d in self.path.iterdir() if d.is_dir()]:
                    self._clear_source_dir_preserving_fundamentals(src_dir)
                log.info("Cleared all bar data at %s (fundamentals and shortstock preserved)", self.path)
            return
        if symbols is None and timeframe is None and source is not None:
            if not confirm:
                raise ValueError("Clearing source data requires confirm=True")
            src_dir = self.path / source
            if src_dir.exists():
                self._clear_source_dir_preserving_fundamentals(src_dir)
                log.info("Cleared all bar data for source %s at %s (fundamentals and shortstock preserved)",
                         source, src_dir)
            return
        src = source or "polygon"
        if symbols is not None:
            syms = normalize_symbols(symbols)
            for sym in syms:
                self._store.delete_symbol(src, sym, timeframe, adjusted)
                if market == "futures" and timeframe is None and adjusted is None:
                    rolls_path = self._store._source_dir(src) / "rolls" / f"{sym}.parquet"
                    if rolls_path.exists():
                        rolls_path.unlink()
        elif timeframe:
            self._store.delete_timeframe(src, timeframe, adjusted)
        def _mutate(state: dict):
            if symbols:
                for sym in normalize_symbols(symbols):
                    if sym not in state:
                        continue
                    if timeframe is None:
                        if adjusted is None:
                            del state[sym]
                        else:
                            for tf in list(state[sym].keys()):
                                state[sym][tf].pop("adjusted" if adjusted else "raw", None)
                                if not state[sym][tf]:
                                    state[sym].pop(tf, None)
                            if not state[sym]:
                                del state[sym]
                        continue
                    if adjusted is None:
                        state[sym].pop(timeframe, None)
                    else:
                        tf_state = state[sym].get(timeframe, {})
                        tf_state.pop("adjusted" if adjusted else "raw", None)
                        if not tf_state:
                            state[sym].pop(timeframe, None)
                    if not state[sym]:
                        del state[sym]
            elif timeframe is not None:
                adj_key = None if adjusted is None else ("adjusted" if adjusted else "raw")
                for sym in list(state.keys()):
                    if timeframe not in state[sym]:
                        continue
                    if adj_key is None:
                        state[sym].pop(timeframe, None)
                    else:
                        state[sym][timeframe].pop(adj_key, None)
                        if not state[sym][timeframe]:
                            state[sym].pop(timeframe, None)
                    if not state[sym]:
                        del state[sym]
        self._store.mutate_state(src, _mutate)

    def download_shortstock(self, *, timeout=30):
        """Archive one validated IBKR short-stock file as parquet."""
        from photondata._shortstock import download_shortstock
        return download_shortstock(self, timeout=timeout)

    def shortstock(self, *, asof=None, max_age="1D"):
        """Read the latest IBKR file at/before asof; no network access."""
        from photondata._shortstock import shortstock
        return shortstock(self, asof=asof, max_age=max_age)

    def download_fee_rate_history(self, **kw):
        """Store daily IBKR FEE_RATE history per USD conid (needs TWS)."""
        from photondata._fee_rate import download_fee_rate_history
        return download_fee_rate_history(self, **kw)

    def fee_rate(self, symbols, *, start=None, end=None, fill=0.25):
        """Daily borrow fee, percent per year, business days x symbols."""
        from photondata._fee_rate import fee_rate
        return fee_rate(self, symbols, start=start, end=end, fill=fill)

    def ibkr_bars(self, symbol, *, timeframe="5m", start, end=None, exchange="US",
                  adjusted=True, rth=False):
        """Fetch IBKR bars without storage, with intraday timestamps in UTC."""
        from photondata.connectors.ibkr import IbkrConnector

        options = {**self._connector_options.get("ibkr", {}), "exchange": exchange}
        connector = IbkrConnector(**options)
        if end is None:
            end = pd.Timestamp.now("UTC")
        bars = connector.fetch(symbol, timeframe, start, end, adjusted=adjusted, rth=rth)
        if timeframe != "1d":
            bars["time"] = bars["time"].dt.tz_localize("UTC")
        return bars

    def update_earnings(self, symbols=None, *, today=None, fetch=None):
        """Store Yahoo earnings dates for the due symbols (default: S&P 500 members); see photondata._earnings."""
        from photondata._earnings import update_earnings
        return update_earnings(self, symbols, today=today, fetch=fetch)

    def continue_sp500_membership(self, *, download=None, today=None):
        """Continue the stored GSPC.INDX events from State Street's SPY holdings; see photondata._index_continue."""
        from photondata._index_continue import continue_sp500
        return continue_sp500(self, download=download, today=today)

    def earnings(self, symbols=None, *, start=None, end=None):
        """Stored earnings dates, one row per announcement (local only)."""
        from photondata._earnings import earnings
        return earnings(self, symbols, start=start, end=end)

    # ── FUNDAMENTALS (thin delegates to photondata._fundamentals.api) ─────
    def download_fundamentals(self, symbols=None, *, universe=None,
                              source="eodhd", min_age_days=1, force=False):
        """Fetch + parse + store fundamentals (see fundamentals.api)."""
        from photondata._fundamentals import api as _api
        return _api.download_fundamentals(
            self, symbols, universe=universe, source=source,
            min_age_days=min_age_days, force=force)

    def update_fundamentals(self, symbols=None, *, universe=None,
                            source="eodhd", max_age_days=30):
        """Refresh stale/changed fundamentals (see fundamentals.api)."""
        from photondata._fundamentals import api as _api
        return _api.update_fundamentals(
            self, symbols, universe=universe, source=source,
            max_age_days=max_age_days)

    def fundamentals(self, symbols=None, *, universe=None, start=None, end=None,
                     fields=("pe_ttm", "pb", "roe_ttm"), source="eodhd",
                     bar_source=None, report_lag=None, staleness_days=455,
                     ttm_fallback_annual=False, sync=True):
        """Daily stacked PIT panel of fundamental fields/ratios (see fundamentals.api)."""
        from photondata._fundamentals import api as _api
        return _api.fundamentals(
            self, symbols, universe=universe, start=start, end=end,
            fields=fields, source=source, bar_source=bar_source,
            report_lag=report_lag, staleness_days=staleness_days,
            ttm_fallback_annual=ttm_fallback_annual, sync=sync)

    def fundamental_profile(self, symbols=None, *, universe=None, source="eodhd"):
        """Current-only reference (sector/industry/…) (see fundamentals.api)."""
        from photondata._fundamentals import api as _api
        return _api.fundamental_profile(self, symbols, universe=universe, source=source)

    def earnings_events(self, symbols=None, *, universe=None, source="eodhd"):
        """Earnings reports with before-open/after-close timing (see fundamentals.api)."""
        from photondata._fundamentals import api as _api
        return _api.earnings_events(self, symbols, universe=universe, source=source)

    def fundamental_fields(self, source="eodhd"):
        """Discovery table of every canonical field and ratio (see fundamentals.api)."""
        from photondata._fundamentals import api as _api
        return _api.fundamental_fields(source=source)

    def clear_fundamentals(self, symbols=None, *, source="eodhd"):
        """Delete fundamentals data for symbols (see fundamentals.api)."""
        from photondata._fundamentals import api as _api
        return _api.clear_fundamentals(self, symbols, source=source)
