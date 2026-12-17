"""Standalone Polygon connector.

Storage contract (flexdata):
- Daily bars: `time` is a tz-naive date (midnight).
- Intraday bars: `time` is stored as tz-naive UTC (session filtering is applied at read-time).
"""
import logging
import os
import random
import time
from datetime import timedelta
import json
from typing import Any, Optional
import pandas as pd
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from photondata.connectors.base import (
    BaseConnector,
    us_equity_session_bars,
    equity_session_date,
    equity_timestamp_bound_local,
    equity_timestamp_bound_utc,
    is_date_only_bound,
)
from photondata.config import get_secret

log = logging.getLogger("flexdata")

_BASE_URL = "https://api.polygon.io"
_TF_MAP = {
    "1m": ("minute", 1), "2m": ("minute", 2), "5m": ("minute", 5),
    "10m": ("minute", 10), "15m": ("minute", 15), "30m": ("minute", 30),
    "1h": ("hour", 1), "2h": ("hour", 2), "4h": ("hour", 4),
    "1d": ("day", 1), "1w": ("week", 1), "1mo": ("month", 1),
}
_DATE_BASED_TIMESPANS = {"day", "week", "month"}
_INTRADAY_TIMESPANS = {"minute", "hour"}


class PolygonConnector(BaseConnector):
    def __init__(self, api_key: Optional[str] = None, *, timeout: float = 30.0,
                 max_retries: int = 6, convert_to_tz: str = "US/Eastern",
                 filter_us_regular_hours: bool = True):
        self.api_key = (
            api_key
            or os.environ.get("POLYGON_API_KEY")
            or os.environ.get("POLYGON_KEY")
            or get_secret("polygon_api_key", "POLYGON_API_KEY", "POLYGON_KEY")
        )
        self.timeout = timeout
        self.max_retries = max_retries
        self.convert_to_tz = convert_to_tz
        self.filter_us_regular_hours = filter_us_regular_hours
        if not self.api_key:
            log.warning("POLYGON_API_KEY is not set; PolygonConnector calls will fail.")

    def _timeframe_to_params(self, tf: str) -> tuple[str, int]:
        tf = tf.lower()
        if tf in _TF_MAP:
            return _TF_MAP[tf]
        if tf.endswith("mo"):
            return "month", int(tf[:-2])
        for suffix, timespan in (("m", "minute"), ("h", "hour"), ("d", "day"), ("w", "week")):
            if tf.endswith(suffix):
                return timespan, int(tf[:-len(suffix)])
        raise ValueError(f"Unsupported timeframe: {tf}")

    def _request_json(self, url_or_path: str, *, params: Optional[dict[str, Any]] = None) -> dict:
        if not self.api_key:
            raise RuntimeError("POLYGON_API_KEY is required for PolygonConnector.")
        params = dict(params or {})
        params["apiKey"] = self.api_key
        base_url = url_or_path if url_or_path.startswith("http") else f"{_BASE_URL}{url_or_path}"
        sep = "&" if "?" in base_url else "?"
        url = f"{base_url}{sep}{urlencode(params)}"
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                req = Request(url, headers={"Accept": "application/json", "User-Agent": "flexdata/0.1"})
                with urlopen(req, timeout=self.timeout) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"Polygon HTTP {resp.status}")
                    return json.loads(resp.read().decode("utf-8"))
            except HTTPError as e:
                if e.code == 404:
                    return {"results": []}
                if e.code == 429 or 500 <= e.code < 600:
                    last_error = e
                    sleep_s = min(60.0, 2 ** attempt + random.random())
                    time.sleep(sleep_s)
                    continue
                body = ""
                try:
                    body = e.read().decode("utf-8")[:200]
                except Exception:
                    pass
                raise RuntimeError(f"Polygon HTTP {e.code}: {body}")
            except URLError as e:
                last_error = e
                if attempt + 1 >= self.max_retries:
                    break
                time.sleep(min(60.0, 2 ** attempt + random.random()))
            except Exception as e:
                last_error = e
                if attempt + 1 >= self.max_retries:
                    break
                time.sleep(min(60.0, 2 ** attempt + random.random()))
        raise RuntimeError(f"Polygon request failed: {last_error}")

    @staticmethod
    def _chunk_delta(timespan: str) -> timedelta:
        if timespan == "minute":
            return timedelta(days=30)
        if timespan == "hour":
            return timedelta(days=365)
        if timespan in _DATE_BASED_TIMESPANS:
            return timedelta(days=3650)
        return timedelta(days=365)

    def download_bars(self, symbol: str, timeframe: str,
                      start: str, end: str, adjusted: bool) -> pd.DataFrame:
        from photondata import ticker_history
        plan = ticker_history.download_plan(symbol, timeframe, start, end)
        if plan:
            # Polygon keys bars by the ticker in use on each date, so each
            # reviewed history segment is fetched under its own ticker.
            return ticker_history.compose_segments(
                symbol, plan, adjusted,
                lambda seg, adj: self.download_bars(
                    seg["ticker"], timeframe,
                    str(seg["start"].date()) if seg["start"] is not None else start,
                    str(seg["end"].date()) if seg["end"] is not None else end, adj,
                ),
            )
        try:
            timespan, multiplier = self._timeframe_to_params(timeframe)
            start_date = equity_session_date(start)
            end_date = equity_session_date(end)
            if end_date < start_date:
                return pd.DataFrame()
            chunk_delta = self._chunk_delta(timespan)
            cur = start_date
            all_rows: list[dict[str, Any]] = []
            while cur <= end_date:
                chunk_end = min(cur + chunk_delta, end_date)
                rows = self._download_chunk(symbol, timespan, multiplier, cur, chunk_end, adjusted)
                if rows:
                    all_rows.extend(rows)
                cur = chunk_end + timedelta(days=1)
            if not all_rows:
                return pd.DataFrame()
            out = self._normalize_aggs(all_rows, symbol=symbol, timespan=timespan)
            observed = pd.DatetimeIndex(out["time"])
            mask = pd.Series(True, index=out.index)
            bound_converter = (
                equity_timestamp_bound_local
                if timespan in _DATE_BASED_TIMESPANS
                else equity_timestamp_bound_utc
            )
            if not is_date_only_bound(start):
                start_ts = bound_converter(start)
                if observed.tz is None:
                    start_ts = start_ts.tz_localize(None)
                mask &= observed >= start_ts
            if not is_date_only_bound(end):
                end_ts = bound_converter(end)
                if observed.tz is None:
                    end_ts = end_ts.tz_localize(None)
                mask &= observed < end_ts
            out = out.loc[mask].reset_index(drop=True)
            return out
        except Exception as e:
            log.warning("Polygon download failed for %s (%s): %s", symbol, timeframe, e)
            empty = pd.DataFrame()
            empty.attrs["_flexdata_failed_symbols"] = {
                symbol.upper(): f"{type(e).__name__}: {e}"
            }
            return empty

    def _download_chunk(self, symbol: str, timespan: str, multiplier: int,
                        start_date, end_date, adjusted: bool) -> list[dict[str, Any]]:
        path = (
            f"/v2/aggs/ticker/{symbol}/range/{multiplier}/{timespan}/"
            f"{start_date.isoformat()}/{end_date.isoformat()}"
        )
        payload = self._request_json(path, params={
            "adjusted": "true" if adjusted else "false",
            "sort": "asc",
            "limit": 50000,
        })
        rows: list[dict[str, Any]] = list(payload.get("results", []) or [])
        next_url = payload.get("next_url")
        while next_url:
            payload = self._request_json(next_url, params={})
            rows.extend(payload.get("results", []) or [])
            next_url = payload.get("next_url")
        return rows

    def _normalize_aggs(self, rows: list[dict[str, Any]], *, symbol: str, timespan: str) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        rename_map = {
            "t": "time", "o": "open", "h": "high", "l": "low",
            "c": "close", "v": "volume", "vw": "vwap", "n": "cnt",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        if "time" not in df.columns:
            return pd.DataFrame()
        time_values = pd.to_numeric(df["time"], errors="coerce")
        ts_utc = pd.to_datetime(time_values, unit="ms", utc=True)
        if timespan in _DATE_BASED_TIMESPANS:
            df["time"] = ts_utc.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
        else:
            # Intraday is stored as tz-naive UTC (canonical for all markets).
            df["time"] = ts_utc.dt.tz_localize(None).astype("datetime64[ns]")
            if timespan in _INTRADAY_TIMESPANS:
                df = us_equity_session_bars(df, rth=self.filter_us_regular_hours)
        df["symbol"] = symbol
        # Keep all available fields from Polygon by default.
        # Ordered with core columns first for readability, then any extra fields.
        core = ["time", "symbol", "open", "high", "low", "close", "volume", "vwap", "cnt"]
        extras = [c for c in df.columns if c not in core]
        keep = [c for c in core if c in df.columns] + extras
        return df[keep].sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)

    # ── GROUPED DAILY ────────────────────────────────────────────────

    def grouped_daily(self, date: str, *, adjusted: bool = True) -> pd.DataFrame:
        """Fetch daily bars for ALL US stocks for a single date via grouped endpoint.
        One API call returns ~10k+ tickers. Caller filters to desired symbols.
        """
        path = f"/v2/aggs/grouped/locale/us/market/stocks/{date}"
        payload = self._request_json(path, params={
            "adjusted": "true" if adjusted else "false",
        })
        rows = payload.get("results", []) or []
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        rename_map = {
            "T": "symbol", "t": "time", "o": "open", "h": "high",
            "l": "low", "c": "close", "v": "volume", "vw": "vwap", "n": "cnt",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        # The endpoint answers for the one session asked. Its `t` moved from 16:00 to 20:00 New York
        # (the next UTC day) on 2026-12-07, so the UTC date of `t` is no longer the session.
        df["time"] = pd.Timestamp(date).normalize().as_unit("ns")
        core = ["time", "symbol", "open", "high", "low", "close", "volume", "vwap", "cnt"]
        extras = [c for c in df.columns if c not in core]
        keep = [c for c in core if c in df.columns] + extras
        return df[keep]

    # ── REALTIME / SNAPSHOT ─────────────────────────────────────────

    def snapshot(self, symbols: list[str]) -> pd.DataFrame:
        """Fetch today's aggregated day bar via Polygon Snapshot API (real-time).
        Returns one row per symbol with time, symbol, open, high, low, close, volume, vwap.
        Automatically filters out stale data (weekends/holidays/pre-open).
        """
        if not symbols:
            return pd.DataFrame()
        rows, batch_sz = [], 50
        for i in range(0, len(symbols), batch_sz):
            batch = symbols[i:i + batch_sz]
            try:
                data = self._request_json(
                    "/v2/snapshot/locale/us/stocks/tickers",
                    params={"tickers": ",".join(batch)},
                )
            except Exception as e:
                log.warning("Snapshot request failed for batch %d: %s", i, e)
                continue
            for snap in data.get("tickers", []) or []:
                day = snap.get("day") or {}
                if not day:
                    continue
                rows.append({
                    "symbol": snap.get("ticker", ""),
                    "open": day.get("o"), "high": day.get("h"),
                    "low": day.get("l"), "close": day.get("c"),
                    "volume": day.get("v"), "vwap": day.get("vw"),
                    "cnt": day.get("n"),
                    "_updated_ns": snap.get("updated"),
                })
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        now_et = pd.Timestamp.now("US/Eastern")
        today_et = now_et.normalize()
        # Filter stale snapshots: updated timestamp must be from today (ET)
        if "_updated_ns" in df.columns:
            valid_ns = df["_updated_ns"].notna() & (df["_updated_ns"] > 0)
            if valid_ns.any():
                updated_date = pd.to_datetime(
                    df.loc[valid_ns, "_updated_ns"], unit="ns", utc=True
                ).dt.tz_convert("US/Eastern").dt.normalize()
                fresh = pd.Series(False, index=df.index)
                fresh[valid_ns] = updated_date >= today_et
                if not fresh.any():
                    log.debug("Snapshot data is stale (not from today), skipping")
                    return pd.DataFrame()
                df = df[fresh]
            elif now_et.weekday() >= 5:
                # No valid timestamps to check + weekend → assume stale
                log.debug("No updated timestamps and weekend, assuming stale")
                return pd.DataFrame()
        # Filter zero/missing close (market hasn't opened, no data yet)
        if "close" in df.columns:
            df = df[df["close"].notna() & (df["close"] > 0)]
        if df.empty:
            return pd.DataFrame()
        df["time"] = today_et.tz_localize(None)
        return df.reset_index(drop=True)

    def today_candle_from_minutes(self, symbols: list[str]) -> pd.DataFrame:
        """Build today's candle by aggregating today's minute bars (fallback for snapshot)."""
        if not symbols:
            return pd.DataFrame()
        today_et = pd.Timestamp.now("US/Eastern")
        today_str = str(today_et.date())
        today_date = today_et.normalize().tz_localize(None)
        rows = []
        for sym in symbols:
            try:
                raw = self._download_chunk(sym, "minute", 1,
                                           pd.Timestamp(today_str).date(),
                                           pd.Timestamp(today_str).date(),
                                           adjusted=False)
                if not raw:
                    continue
                df = pd.DataFrame(raw)
                if df.empty or "t" not in df.columns:
                    continue
                ts_utc = pd.to_datetime(df["t"], unit="ms", utc=True)
                t_et = ts_utc.dt.tz_convert("US/Eastern").dt.time
                mask = (t_et >= pd.Timestamp("09:30:00").time()) & (t_et < pd.Timestamp("16:00:00").time())
                df = df[mask]
                if df.empty:
                    continue
                df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close",
                                        "v": "volume", "vw": "vwap", "n": "cnt"})
                rows.append({
                    "symbol": sym, "time": today_date,
                    "open": float(df["open"].iloc[0]) if "open" in df.columns else None,
                    "high": float(df["high"].max()) if "high" in df.columns else None,
                    "low": float(df["low"].min()) if "low" in df.columns else None,
                    "close": float(df["close"].iloc[-1]) if "close" in df.columns else None,
                    "volume": float(df["volume"].sum()) if "volume" in df.columns else None,
                    "vwap": (df["vwap"].astype(float) * df["volume"].astype(float)).sum() / df["volume"].astype(float).sum()
                    if "vwap" in df.columns and "volume" in df.columns and float(df["volume"].sum()) > 0 else None,
                    "cnt": float(df["cnt"].sum()) if "cnt" in df.columns else None,
                })
            except Exception as e:
                log.warning("today_candle_from_minutes failed for %s: %s", sym, e)
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)

    def list_symbols(self, market: str = "stocks", type: str = "CS") -> list[dict]:
        try:
            merged: list[dict] = []
            seen: set[str] = set()
            for active in (True, False):
                page = self._request_json("/v3/reference/tickers", params={
                    "market": market,
                    "type": type,
                    "active": str(active).lower(),
                    "limit": 1000,
                    "sort": "ticker",
                    "order": "asc",
                })
                while True:
                    for row in page.get("results", []) or []:
                        ticker = row.get("ticker")
                        if ticker and ticker not in seen:
                            merged.append(row)
                            seen.add(ticker)
                    next_url = page.get("next_url")
                    if not next_url:
                        break
                    page = self._request_json(next_url, params={})
            return merged
        except Exception as e:
            log.warning("Failed to fetch Polygon ticker list: %s", e)
            return []

    # ── TICKER EVENTS / DETAILS (for rename discovery) ───────────────

    def fetch_ticker_details(self, symbol: str, *, date: str = None) -> dict:
        """Fetch ticker details (composite_figi, cik, etc.) from Polygon v3.
        Optional `date` for point-in-time lookup (YYYY-MM-DD)."""
        params = {}
        if date:
            params["date"] = date
        data = self._request_json(f"/v3/reference/tickers/{symbol}", params=params)
        return data.get("results", {}) or {}

    def fetch_ticker_events(self, ticker_id: str) -> list[dict]:
        """Fetch ticker events (name/symbol changes) via Polygon vX reference API.
        `ticker_id` is typically the composite_figi from fetch_ticker_details().
        Returns list of event dicts with type, date, ticker_change info.
        """
        data = self._request_json(f"/vX/reference/tickers/{ticker_id}/events")
        return (data.get("results") or {}).get("events", []) or []
