"""Enhanced daily candles — merge intraday close prices at specific time points onto daily bars.

Two extraction modes, both lookahead-safe:
  "candle" (default): exact lookup of bar starting at T - bar_duration
  "asof": nearest completed bar on same calendar day via merge_asof

Gotchas:
- Intraday is stored in parquet as **UTC tz-naive**; this transform converts intraday to
  **US/Eastern tz-naive** before extracting timepoints.
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, date, time, timedelta
from typing import Optional
import pandas as pd

log = logging.getLogger("flexdata")

TIMEPOINTS: dict[str, time] = {
    "pm10": time(9, 20), "pm5": time(9, 25),
    "o5": time(9, 35), "o10": time(9, 40), "o15": time(9, 45), "o30": time(10, 0),
    "h11": time(11, 0), "h12": time(12, 0), "h13": time(13, 0),
    "h14": time(14, 0), "h15": time(15, 0),
    "c15": time(15, 45), "c10": time(15, 50), "c5": time(15, 55),
    "ah5": time(16, 5), "ah10": time(16, 10), "ah25": time(16, 25),
    "ah30": time(16, 30), "ah60": time(17, 0), "ah120": time(18, 0),
}


def _validate_timepoints(timepoints: dict[str, time]) -> dict[str, time]:
    if not isinstance(timepoints, dict) or not timepoints:
        raise ValueError("timepoints must be a non-empty dict[str, datetime.time]")
    out = {}
    for key, value in timepoints.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("timepoints keys must be non-empty strings")
        if not isinstance(value, time):
            raise ValueError(f"timepoint '{key}' must be datetime.time, got {type(value).__name__}")
        out[key.strip()] = value
    return out


def _infer_bar_duration(df_intraday: pd.DataFrame) -> timedelta:
    """Auto-detect bar duration from most common time delta (ignoring overnight gaps)."""
    deltas = df_intraday.index.to_series().diff().dropna()
    deltas = deltas[deltas <= pd.Timedelta("4h")]
    if deltas.empty:
        return timedelta(minutes=5)
    return deltas.mode().iloc[0].to_pytimedelta()


def _extract_candle(intra_close: pd.Series, dates, target_time: time,
                    bar_dur: timedelta):
    """Exact mode: look up close of the bar starting at target_time - bar_dur."""
    bar_start = (datetime.combine(date.min, target_time) - bar_dur).time()
    targets = pd.DatetimeIndex([datetime.combine(d, bar_start) for d in dates])
    return intra_close.reindex(targets).values


def _extract_asof(intra_close: pd.Series, dates, target_time: time,
                  bar_dur: timedelta):
    """Fuzzy mode: latest completed bar (end <= target_time) on same calendar day."""
    effective = (datetime.combine(date.min, target_time) - bar_dur).time()
    targets = pd.DatetimeIndex([datetime.combine(d, effective) for d in dates])
    target_df = pd.DataFrame({
        "_target": targets,
        "_date": pd.to_datetime(list(dates)).normalize(),
    })
    intra_df = intra_close.to_frame("close").reset_index()
    intra_df.columns = ["_time", "close"]
    intra_df["_date"] = intra_df["_time"].dt.normalize()
    # Cast merge keys to the same resolution to prevent pandas MergeError when
    # left key has datetime64[s] (from pd.to_datetime) and right has datetime64[us].
    target_df["_target"] = target_df["_target"].astype("datetime64[us]")
    intra_df["_time"] = intra_df["_time"].astype("datetime64[us]")
    target_df["_date"] = target_df["_date"].astype("datetime64[us]")
    intra_df["_date"] = intra_df["_date"].astype("datetime64[us]")
    result = pd.merge_asof(
        target_df.sort_values("_target"),
        intra_df.sort_values("_time"),
        left_on="_target", right_on="_time",
        by="_date", direction="backward",
    )
    return result["close"].values


def _enhanced_daily_one(df_intraday: pd.DataFrame, df_daily: pd.DataFrame,
                        timepoints: dict[str, time], mode: str,
                        bar_dur: timedelta) -> pd.DataFrame:
    """Enrich one symbol's daily bars with intraday close at each time point."""
    out = df_daily.copy()
    dates = out.index.date
    intra_close = df_intraday["close"].copy()
    intra_close = intra_close[~intra_close.index.duplicated(keep="last")].sort_index()
    extractor = _extract_candle if mode == "candle" else _extract_asof
    for name, target_time in timepoints.items():
        out[name] = extractor(intra_close, dates, target_time, bar_dur)
    return out


def _adjust_snapshot_columns(df_enhanced: pd.DataFrame, df_daily_adj: pd.DataFrame,
                             df_daily_raw: pd.DataFrame, snapshot_cols: list[str],
                             symbol: str) -> pd.DataFrame:
    """Scale intraday-derived snapshot columns by daily adjusted/raw close ratio."""
    ratio = (df_daily_adj["close"] / df_daily_raw["close"].replace(0, pd.NA)).rename("_adj_ratio")
    ratio.index = pd.to_datetime(ratio.index).normalize()
    mapped = pd.Series(df_enhanced.index.normalize(), index=df_enhanced.index).map(ratio)
    mapped = pd.to_numeric(mapped, errors="coerce")
    missing = int(mapped.isna().sum())
    if missing:
        log.warning(
            "enhanced_daily: %s missing adjustment ratios for %s rows of %s; "
            "setting snapshot columns to NaN for those rows",
            symbol, missing, len(mapped)
        )
    out = df_enhanced.copy()
    for col in snapshot_cols:
        if col in out.columns:
            out[col] = out[col] * mapped.values
    return out


def enhanced_daily(db, symbols=None, *, start=None, end=None,
                   intraday_tf: str = "5m", mode: str = "candle",
                   timepoints: Optional[dict[str, time]] = None,
                   adjusted: bool = True, source: str = "polygon",
                   max_workers: int = 8) -> pd.DataFrame:
    """Build enhanced daily candles by extracting intraday prices at specified time points.

    Args:
        mode: "candle" (exact bar lookup, default) or "asof" (nearest previous completed bar)
        intraday_tf: intraday timeframe to read (default "5m")
    """
    from photondata.utils import parse_date, normalize_symbols
    if mode not in ("candle", "asof"):
        raise ValueError("mode must be 'candle' or 'asof'")
    tp = _validate_timepoints(TIMEPOINTS if timepoints is None else timepoints)
    start_raw, end_raw = start, end
    start_ts = parse_date(start_raw)
    end_ts = parse_date(end_raw)

    def _is_date_only_bound(x) -> bool:
        if x is None:
            return False
        if isinstance(x, str) and len(x) == 10 and x[4] == "-" and x[7] == "-":
            return True
        if isinstance(x, date) and not isinstance(x, datetime):
            return True
        ts = pd.Timestamp(x)
        return ts.tzinfo is None and ts.time() == pd.Timestamp(0).time()

    def _bound_to_utc_naive(x, *, is_end: bool) -> Optional[pd.Timestamp]:
        if x is None:
            return None
        if _is_date_only_bound(x):
            d = pd.Timestamp(x).date()
            ts_local = pd.Timestamp(d)
            if is_end:
                ts_local = ts_local + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        else:
            ts_local = pd.Timestamp(x)
        if ts_local.tzinfo is None:
            ts_local = ts_local.tz_localize("US/Eastern")
        else:
            ts_local = ts_local.tz_convert("US/Eastern")
        return ts_local.tz_convert("UTC").tz_localize(None)

    intra_start = _bound_to_utc_naive(start_raw, is_end=False)
    intra_end = _bound_to_utc_naive(end_raw, is_end=True)
    if symbols is None:
        if adjusted:
            daily_syms = (
                set(db._store.list_symbols(source, "1d", adjusted=True))
                & set(db._store.list_symbols(source, "1d", adjusted=False))
            )
        else:
            daily_syms = set(db._store.list_symbols(source, "1d", adjusted=False))
        intra_syms = set(db._store.list_symbols(source, intraday_tf, adjusted=False))
        syms = sorted(daily_syms & intra_syms)
    else:
        syms = normalize_symbols(symbols)
    if not syms:
        return pd.DataFrame()

    def _process_one(sym):
        try:
            db._store.assert_intraday_utc_schema(source, allow_legacy_intraday=getattr(db, "_allow_legacy_intraday", False))
            if adjusted:
                df_daily_adj = db._store.read_symbol(source, sym, "1d", True, start_ts, end_ts)
                df_daily_raw = db._store.read_symbol(source, sym, "1d", False, start_ts, end_ts)
                df_daily = df_daily_adj
            else:
                df_daily = db._store.read_symbol(source, sym, "1d", False, start_ts, end_ts)
                df_daily_adj = None
                df_daily_raw = None
            df_intra = db._store.read_symbol(source, sym, intraday_tf, False, intra_start, intra_end)
            if df_daily.empty or df_intra.empty:
                log.warning("enhanced_daily: missing daily or intraday data for %s", sym)
                return None
            idx_et = pd.DatetimeIndex(pd.to_datetime(df_intra.index)).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
            df_intra = df_intra.copy()
            df_intra.index = idx_et
            bar_dur = _infer_bar_duration(df_intra)
            result = _enhanced_daily_one(df_intra, df_daily, tp, mode, bar_dur)
            if adjusted:
                if df_daily_raw is None or df_daily_adj is None or df_daily_raw.empty or df_daily_adj.empty:
                    log.warning("enhanced_daily: missing daily adjusted/raw pair for %s; skipping", sym)
                    return None
                result = _adjust_snapshot_columns(result, df_daily_adj, df_daily_raw, list(tp.keys()), sym)
            result["symbol"] = sym
            return result
        except Exception as e:
            log.warning("enhanced_daily failed for %s: %s", sym, e)
            return None

    workers = min(max_workers, len(syms))
    if workers <= 1:
        results = [_process_one(s) for s in syms]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_process_one, syms))
    results = [r for r in results if r is not None and not r.empty]
    if not results:
        return pd.DataFrame()
    combined = pd.concat(results)
    combined = combined.reset_index()
    return combined.set_index(["time", "symbol"]).sort_index()
