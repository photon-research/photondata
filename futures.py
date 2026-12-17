"""Futures-specific pipeline helpers.

High-level invariants / gotchas:
- Raw 1m futures data may contain `instrument_id`; user-facing reads should not expose it.
- Contract names (`contract`) are optional metadata derived from local symbology cache.
- Rebuild is offline-only: it never calls external APIs; it only uses local parquet + cache.
- Daily `contract` exists only when source 1m had `contract` at aggregation time.
"""
import json
import logging
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from photondata.storage import atomic_replace
from photondata.sessions import (
    FUTURES_MAIN_SESSION_TIMES, ET, filter_session, et_to_trade_date,
)

log = logging.getLogger("flexdata")

_OHLCV_COLS = ["open", "high", "low", "close"]
_FUTURES_SOURCE = "databento/futures"
_SYMBOLOGY_CACHE_FILE = "symbology_cache.json"
_ROLLS_COLUMNS = [
    "roll_date", "prev_close", "next_open", "ratio_factor", "diff_factor",
    "prev_contract", "next_contract", "transition_time", "gap_minutes",
]


def _cache_path(store) -> Path:
    return store._source_dir(_FUTURES_SOURCE) / _SYMBOLOGY_CACHE_FILE


def _clean_instrument_ids(instrument_ids: list[int]) -> list[int]:
    out: list[int] = []
    for iid in instrument_ids:
        try:
            iv = int(iid)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            out.append(iv)
    return sorted(set(out))


def load_symbology_cache(store, dataset: str = "GLBX.MDP3") -> dict[int, str]:
    """Load {instrument_id: raw_symbol} from local cache for one dataset."""
    path = _cache_path(store)
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            payload = json.load(f)
    except Exception as exc:
        log.warning("Failed reading symbology cache %s: %s", path, exc)
        return {}
    ds_payload = payload.get(dataset, {}) if isinstance(payload, dict) else {}
    if not isinstance(ds_payload, dict):
        return {}
    out: dict[int, str] = {}
    for k, v in ds_payload.items():
        try:
            out[int(k)] = str(v)
        except Exception:
            continue
    return out


def save_symbology_cache(store, cache: dict[int, str], dataset: str = "GLBX.MDP3"):
    """Atomically persist complete cache snapshot for one dataset.

    Caller is responsible for loading+merging before save.
    """
    path = _cache_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        dataset: {str(k): str(v) for k, v in cache.items()}
    }
    with store.file_lock(_FUTURES_SOURCE, path):
        with atomic_replace(path) as tmp:
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=2, sort_keys=True)


def resolve_and_cache(connector, store, instrument_ids: list[int],
                      reference_date: str,
                      dataset: str = "GLBX.MDP3") -> dict[int, str]:
    """Resolve unseen IDs via API, merge into local cache, return full cache mapping."""
    ids = _clean_instrument_ids(instrument_ids)
    cache = load_symbology_cache(store, dataset=dataset)
    if not ids:
        return cache
    unknown = [iid for iid in ids if iid not in cache]
    if not unknown:
        return cache
    try:
        resolved = connector.resolve_instrument_ids(
            unknown,
            reference_date,
            batch_size=100,
            max_retries=3,
        )
    except Exception as exc:
        log.warning(
            "resolve_and_cache failed resolving %d IDs for %s: %s",
            len(unknown), reference_date, exc,
        )
        return cache
    if not resolved:
        return cache
    with store.file_lock(_FUTURES_SOURCE, _cache_path(store)):   # merge with another process's resolutions
        cache = load_symbology_cache(store, dataset=dataset)
        cache.update({int(k): str(v) for k, v in resolved.items()})
        save_symbology_cache(store, cache, dataset=dataset)
    return cache


# ── 1m → daily aggregation ───────────────────────────────────────────

def aggregate_1m_to_daily(df_1m: pd.DataFrame, ticker: str,
                          session_times: Optional[dict] = None) -> pd.DataFrame:
    """Aggregate raw 1m bars to daily OHLCV using RTH session window.
    Expects 'time' column in tz-naive UTC. Returns date-indexed daily bars.
    """
    if df_1m.empty:
        return pd.DataFrame()
    times = (session_times or FUTURES_MAIN_SESSION_TIMES).get(ticker.upper())
    df = df_1m.copy()
    df["_et"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(ET)
    df["_tod"] = df["_et"].dt.time
    df["_date"] = df["_et"].dt.date
    if times is not None:
        open_t, close_t = times
        mask = (df["_tod"] >= open_t) & (df["_tod"] < close_t)
        df = df[mask]
    if df.empty:
        return pd.DataFrame()
    df = df.sort_values("_et")
    agg_dict = {
        "open": ("open", "first"),
        "high": ("high", "max"),
        "low": ("low", "min"),
        "close": ("close", "last"),
        "volume": ("volume", "sum"),
    }
    if "contract" in df.columns:
        agg_dict["contract"] = ("contract", "last")
    daily = df.groupby("_date").agg(**agg_dict).reset_index()
    daily = daily.rename(columns={"_date": "date"})
    daily["date"] = pd.to_datetime(daily["date"])
    daily["symbol"] = ticker.upper()
    return daily


# ── Roll detection ────────────────────────────────────────────────────

def detect_rolls_from_instrument_id(df_1m: pd.DataFrame,
                                    symbology_cache: Optional[dict[int, str]] = None,
                                    ticker: str = "",
                                    sessions=None) -> pd.DataFrame:
    """Detect rolls from instrument_id transitions in 1m data.
    Returns DataFrame with roll factors and nullable contract metadata.

    ``transition_time`` is the first new-contract bar (UTC tz-naive) and
    ``gap_minutes`` the time since the last old-contract bar. ``roll_date`` is the
    trade date of that first bar, stepped to the first of ``sessions`` (the daily
    bar dates) on or after it; without ``ticker`` it is the ET calendar date.
    """
    if "instrument_id" not in df_1m.columns or df_1m.empty:
        return pd.DataFrame(columns=_ROLLS_COLUMNS)
    df = df_1m.sort_values("time").reset_index(drop=True)
    changed = df["instrument_id"] != df["instrument_id"].shift(1)
    transition_idx = df.index[changed][1:]  # skip first row
    if len(transition_idx) == 0:
        return pd.DataFrame(columns=_ROLLS_COLUMNS)
    rows = []
    for idx in transition_idx:
        prev_iid = df.loc[idx - 1, "instrument_id"]
        next_iid = df.loc[idx, "instrument_id"]
        prev_close = df.loc[idx - 1, "close"]
        next_open = df.loc[idx, "open"]
        if "contract" in df.columns:
            prev_contract = df.loc[idx - 1, "contract"]
            next_contract = df.loc[idx, "contract"]
        elif symbology_cache and pd.notna(prev_iid) and pd.notna(next_iid):
            prev_contract = symbology_cache.get(int(prev_iid))
            next_contract = symbology_cache.get(int(next_iid))
        else:
            prev_contract = None
            next_contract = None
        transition_time = pd.Timestamp(df.loc[idx, "time"])
        if transition_time.tzinfo is not None:
            transition_time = transition_time.tz_convert("UTC").tz_localize(None)
        prev_time = pd.Timestamp(df.loc[idx - 1, "time"])
        if prev_time.tzinfo is not None:
            prev_time = prev_time.tz_convert("UTC").tz_localize(None)
        if prev_close != 0 and not np.isnan(prev_close):
            ratio = next_open / prev_close
        else:
            ratio = 1.0
        rows.append({
            "prev_close": prev_close,
            "next_open": next_open,
            "ratio_factor": ratio,
            "diff_factor": next_open - prev_close,
            "prev_contract": prev_contract,
            "next_contract": next_contract,
            "transition_time": transition_time,
            "gap_minutes": (transition_time - prev_time) / pd.Timedelta("1min"),
        })
    rolls = pd.DataFrame(rows)
    et = pd.DatetimeIndex(rolls["transition_time"]).tz_localize("UTC").tz_convert(ET)
    rolls.insert(0, "roll_date", et_to_trade_date(et, ticker, sessions=sessions))
    return rolls


def detect_rolls_from_gaps(daily_raw: pd.DataFrame,
                           gap_threshold_mult: float = 3.0) -> pd.DataFrame:
    """Fallback: detect rolls from price gap outliers in daily data."""
    if daily_raw.empty or len(daily_raw) < 10:
        return pd.DataFrame(columns=["roll_date", "prev_close", "next_open",
                                     "ratio_factor", "diff_factor"])
    df = daily_raw.sort_values("date").copy()
    df["prev_close"] = df["close"].shift(1)
    df["gap"] = (df["open"] / df["prev_close"] - 1).abs()
    typical_gap = df["gap"].rolling(63, min_periods=10).median()
    roll_mask = df["gap"] > typical_gap * gap_threshold_mult
    roll_mask = roll_mask & (df["gap"] > 0.002)  # min absolute threshold
    rolls = df[roll_mask][["date", "prev_close", "open"]].copy()
    rolls.columns = ["roll_date", "prev_close", "next_open"]
    rolls["ratio_factor"] = rolls["next_open"] / rolls["prev_close"]
    rolls["diff_factor"] = rolls["next_open"] - rolls["prev_close"]
    return rolls.reset_index(drop=True)


# ── Back-adjustment ───────────────────────────────────────────────────

def ratio_backadjust(daily_raw: pd.DataFrame,
                     rolls: pd.DataFrame) -> pd.DataFrame:
    """Apply multiplicative (ratio) back-adjustment to daily OHLCV."""
    if rolls.empty:
        return daily_raw.copy()
    dtype_map = {col: "float64" for col in _OHLCV_COLS if col in daily_raw.columns}
    adjusted = daily_raw.astype(dtype_map, copy=True)
    cum_factor = 1.0
    for _, roll in rolls.sort_values("roll_date", ascending=False).iterrows():
        cum_factor *= roll["ratio_factor"]
        mask = adjusted["date"] < roll["roll_date"]
        for col in _OHLCV_COLS:
            adjusted.loc[mask, col] = daily_raw.loc[mask, col] * cum_factor
    return adjusted


def difference_backadjust(daily_raw: pd.DataFrame,
                          rolls: pd.DataFrame) -> pd.DataFrame:
    """Apply additive (panama/difference) back-adjustment to daily OHLCV."""
    if rolls.empty:
        return daily_raw.copy()
    dtype_map = {col: "float64" for col in _OHLCV_COLS if col in daily_raw.columns}
    adjusted = daily_raw.astype(dtype_map, copy=True)
    cum_diff = 0.0
    for _, roll in rolls.sort_values("roll_date", ascending=False).iterrows():
        cum_diff += roll["diff_factor"]
        mask = adjusted["date"] < roll["roll_date"]
        for col in _OHLCV_COLS:
            adjusted.loc[mask, col] = daily_raw.loc[mask, col] + cum_diff
    return adjusted


# ── Rebuild orchestration ─────────────────────────────────────────────

def rebuild_futures(store, ticker: str, method: str = "ratio",
                    session_times: Optional[dict] = None,
                    source: str = _FUTURES_SOURCE) -> dict:
    """Full rebuild pipeline: 1m raw → daily raw → rolls → daily adjusted.
    Returns dict with counts for logging.
    """
    if str(source).strip().lower() == "yahoo":
        raise ValueError("Yahoo futures do not support Databento rebuilds.")
    path_1m = store._symbol_path(source, "1m", False, ticker)
    with store.file_lock(source, path_1m):
        # 1. Load raw 1m
        if not path_1m.exists():
            raise FileNotFoundError(f"No raw 1m data for {ticker}. Run download_futures() first.")
        df_1m = pd.read_parquet(path_1m)
        df_1m["time"] = pd.to_datetime(df_1m["time"])
        symbology_cache = load_symbology_cache(store)
        try:
            _state = store.read_state(source)
            _missing = _state.get(ticker.upper(), {}).get("missing_ranges", [])
            if _missing:
                log.warning(
                    "⚠ Rebuilding %s with %d MISSING DATA RANGE(S): %s — "
                    "roll ratios may be incorrect! Run update_futures('%s') to backfill.",
                    ticker, len(_missing), _missing, ticker,
                )
        except Exception:
            pass
        # 2. Aggregate to daily raw
        daily_raw = aggregate_1m_to_daily(df_1m, ticker, session_times)
        if daily_raw.empty:
            log.warning("No daily bars produced for %s (empty 1m or no session bars)", ticker)
            return {"daily_raw": 0, "rolls": 0, "daily_adjusted": 0}
        store.ensure_dirs(source, "1d", False)
        _write_daily(store, source, ticker, daily_raw, adjusted=False)
        # 3. Detect rolls
        if "instrument_id" in df_1m.columns:
            rolls = detect_rolls_from_instrument_id(
                df_1m, symbology_cache=symbology_cache,
                ticker=ticker, sessions=daily_raw["date"])
        else:
            rolls = detect_rolls_from_gaps(daily_raw)
            # No switch time without instrument ids: switch at ET midnight of the roll date.
            rolls["transition_time"] = (
                pd.DatetimeIndex(pd.to_datetime(rolls["roll_date"]))
                .tz_localize(ET).tz_convert("UTC").tz_localize(None))
            rolls["gap_minutes"] = np.nan
        for col in ("prev_contract", "next_contract"):
            if col not in rolls.columns:
                rolls[col] = None
        _write_rolls(store, source, ticker, rolls)
        # 4. Apply back-adjustment
        if method == "ratio":
            daily_adj = ratio_backadjust(daily_raw, rolls)
        elif method == "difference":
            daily_adj = difference_backadjust(daily_raw, rolls)
        else:
            raise ValueError(f"Unknown adjustment method: {method!r}. Use 'ratio' or 'difference'.")
        store.ensure_dirs(source, "1d", True)
        _write_daily(store, source, ticker, daily_adj, adjusted=True)
        _write_futures_meta(store, ticker, method, source)
        return {
            "daily_raw": len(daily_raw),
            "rolls": len(rolls),
            "daily_adjusted": len(daily_adj),
        }


def _write_daily(store, source: str, ticker: str,
                 daily: pd.DataFrame, adjusted: bool):
    """Write daily bars, converting 'date' to 'time' for ParquetStore compatibility."""
    df = daily.copy()
    if "date" in df.columns and "time" not in df.columns:
        df = df.rename(columns={"date": "time"})
    store.write_symbol(source, ticker, df, "1d", adjusted)


def _write_rolls(store, source: str, ticker: str, rolls: pd.DataFrame):
    """Persist roll schedule to rolls/<ticker>.parquet."""
    rolls_dir = store._source_dir(source) / "rolls"
    rolls_dir.mkdir(parents=True, exist_ok=True)
    path = rolls_dir / f"{ticker}.parquet"
    if rolls.empty:
        rolls = pd.DataFrame(columns=_ROLLS_COLUMNS)
    with store.file_lock(source, path):
        with atomic_replace(path) as tmp:
            rolls.to_parquet(tmp, index=False)


def read_rolls(store, ticker: str, source: str = _FUTURES_SOURCE) -> pd.DataFrame:
    """Read persisted roll schedule for a ticker."""
    if str(source).strip().lower() == "yahoo":
        raise ValueError("Yahoo futures do not have Databento roll schedules.")
    path = store._source_dir(source) / "rolls" / f"{ticker}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=_ROLLS_COLUMNS)
    return pd.read_parquet(path)


def _futures_meta_path(store, source: str) -> Path:
    return store._source_dir(source) / "futures_meta.json"


def _read_all_futures_meta(store, source: str = _FUTURES_SOURCE) -> dict:
    path = _futures_meta_path(store, source)
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def read_futures_meta(store, ticker: str, source: str = _FUTURES_SOURCE) -> dict:
    """Read per-product futures metadata. Returns defaults if missing."""
    all_meta = _read_all_futures_meta(store, source)
    return all_meta.get(ticker.upper(), {"adjust_method": "ratio"})


def _write_futures_meta(store, ticker: str, method: str,
                        source: str = _FUTURES_SOURCE):
    """Persist adjustment method for a product (merge into existing meta)."""
    path = _futures_meta_path(store, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    with store.file_lock(source, path):
        all_meta = _read_all_futures_meta(store, source)
        entry = all_meta.get(ticker.upper(), {})
        entry["adjust_method"] = method
        all_meta[ticker.upper()] = entry
        with atomic_replace(path) as tmp:
            with open(tmp, "w") as f:
                json.dump(all_meta, f, indent=2)
