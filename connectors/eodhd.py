"""Standalone EODHD connector (no third-party eodhd package — stdlib urllib only).

Storage contract (flexdata):
- Daily bars: `time` is a tz-naive date (midnight).
- Intraday bars: `time` is stored as tz-naive UTC (session filtering is applied at read-time).
"""
import logging
import os
import random
import time
import json
from typing import Any, Optional
import numpy as np
import pandas as pd
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from photondata.connectors.base import (
    us_equity_session_bars,
    BaseConnector,
    equity_session_date,
    equity_timestamp_bound_local,
    is_date_only_bound,
)
from photondata.config import get_secret

log = logging.getLogger("flexdata")

_BASE_URL = "https://eodhd.com/api"
_SUPPORTED_DAILY = {"1d", "1w", "1mo"}
_SUPPORTED_INTRADAY = {"1m", "5m", "1h"}
_EODHD_PERIOD_MAP = {"1d": "d", "1w": "w", "1mo": "m"}
_EODHD_INTERVAL_MAP = {"1m": "1m", "5m": "5m", "1h": "1h"}
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def resolve_api_key(api_key: Optional[str] = None) -> Optional[str]:
    """The EODHD key: the one given, else EODHD_API_KEY, else the local config file."""
    return api_key or os.environ.get("EODHD_API_KEY") or get_secret("eodhd_api_key", "EODHD_API_KEY")


class EodhdConnector(BaseConnector):
    def __init__(self, api_key: Optional[str] = None, *, timeout: float = 30.0,
                 max_retries: int = 6, exchange: str = "US",
                 convert_to_tz: str = "US/Eastern",
                 filter_us_regular_hours: bool = True,
                 adjustment_policy: str = "legacy"):
        self.api_key = resolve_api_key(api_key)
        self.timeout = timeout
        self.max_retries = max_retries
        self.exchange = exchange
        self.convert_to_tz = convert_to_tz
        self.filter_us_regular_hours = filter_us_regular_hours
        normalized_policy = str(adjustment_policy).strip().lower()
        if normalized_policy not in {"legacy", "strict"}:
            raise ValueError("adjustment_policy must be 'legacy' or 'strict'")
        self.adjustment_policy = normalized_policy
        if not self.api_key:
            log.warning("EODHD_API_KEY is not set; EodhdConnector calls will fail.")

    @staticmethod
    def _adjustment_inputs(df: pd.DataFrame):
        missing = pd.Series(np.nan, index=df.index)
        raw = pd.to_numeric(df["close"] if "close" in df else missing, errors="coerce")
        adjusted_close = pd.to_numeric(
            df["adjusted_close"] if "adjusted_close" in df else missing,
            errors="coerce",
        )
        ratio = (adjusted_close / raw).replace([np.inf, -np.inf], np.nan)
        invalid = raw.le(0) | adjusted_close.le(0) | ratio.isna()
        return raw, adjusted_close, ratio, invalid

    def _to_eodhd(self, symbol: str) -> str:
        """Translate bare ticker to EODHD format: AAPL → AAPL.US"""
        return f"{symbol}.{self.exchange}"

    def _to_eodhd_fundamentals(self, symbol: str) -> str:
        """EODHD symbol for the fundamentals/splits endpoints (F6).

        Same as ``_to_eodhd`` but, for the US exchange, converts a local
        class-share dot-form to the vendor dash-form (``BRK.B`` → ``BRK-B.US``)
        so the fundamentals/splits requests match the index-membership
        normalization. Bars keep using ``_to_eodhd`` unchanged.
        """
        s = str(symbol or "").strip()
        exchange = str(self.exchange or "").strip().upper()
        if exchange == "US":
            s = s.replace(".", "-")
        return f"{s}.{self.exchange}"

    def _from_eodhd(self, symbol: str) -> str:
        """Translate EODHD ticker back to bare: AAPL.US → AAPL"""
        return symbol.rsplit(".", 1)[0]

    def _normalize_bulk_symbol(self, symbol: Any) -> str:
        s = str(symbol or "").strip().upper()
        if not s:
            return ""
        exchange = str(self.exchange or "").strip().upper()
        if exchange:
            suffix = f".{exchange}"
            if s.endswith(suffix):
                s = s[: -len(suffix)]
        if exchange == "US":
            s = s.replace(".", "-")
        return s

    def _unix_seconds(self, x: str, *, assume_tz: Optional[str]) -> int:
        ts = pd.Timestamp(x)
        if ts.tzinfo is None:
            ts = ts.tz_localize(assume_tz or "UTC")
        else:
            ts = ts.tz_convert("UTC")
        return int(ts.timestamp())

    def _request_json(self, endpoint: str, params: Optional[dict[str, Any]] = None) -> Any:
        if not self.api_key:
            raise RuntimeError("EODHD_API_KEY is required for EodhdConnector.")
        params = dict(params or {})
        params["api_token"] = self.api_key
        params.setdefault("fmt", "json")
        base_url = endpoint if endpoint.startswith("http") else f"{_BASE_URL}{endpoint}"
        sep = "&" if "?" in base_url else "?"
        url = f"{base_url}{sep}{urlencode(params)}"
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                req = Request(url, headers={"Accept": "application/json", "User-Agent": "flexdata/0.1"})
                with urlopen(req, timeout=self.timeout) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"EODHD HTTP {resp.status}")
                    return json.loads(resp.read().decode("utf-8"))
            except HTTPError as e:
                if e.code == 404:
                    return []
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
                raise RuntimeError(f"EODHD HTTP {e.code}: {body}")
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
        raise RuntimeError(f"EODHD request failed: {last_error}")

    def download_bars(self, symbol: str, timeframe: str,
                      start: str, end: str, adjusted: bool) -> pd.DataFrame:
        tf = timeframe.lower()
        if tf in _SUPPORTED_DAILY:
            return self._download_daily(symbol, tf, start, end, adjusted)
        elif tf in _SUPPORTED_INTRADAY:
            return self._download_intraday(symbol, tf, start, end)
        else:
            raise ValueError(
                f"EODHD does not support timeframe {timeframe!r}. "
                f"Supported: {sorted(_SUPPORTED_DAILY | _SUPPORTED_INTRADAY)}"
            )

    def download_daily_snapshot_multi(
        self,
        symbols: list[str],
        date,
        adjusted: bool,
    ) -> pd.DataFrame:
        """Download one named daily snapshot from EODHD's bulk endpoint."""
        if not symbols:
            return pd.DataFrame()
        date_s = str(equity_session_date(date))
        data = self._request_json(
            f"/eod-bulk-last-day/{self.exchange}",
            params={"type": "eod", "date": date_s, "fmt": "json"},
        )
        if not data or not isinstance(data, list):
            return pd.DataFrame()
        df = pd.DataFrame(data)
        if df.empty or "code" not in df.columns or "date" not in df.columns:
            return pd.DataFrame()
        requested = {self._normalize_bulk_symbol(s) for s in symbols}
        requested.discard("")
        df["symbol"] = df["code"].map(self._normalize_bulk_symbol)
        if requested:
            df = df[df["symbol"].isin(requested)]
        if df.empty:
            return pd.DataFrame()
        df["time"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ("open", "high", "low", "close", "adjusted_close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if adjusted and self.adjustment_policy == "legacy" and "adjusted_close" in df.columns:
            df["close"] = df["adjusted_close"]
        elif adjusted and self.adjustment_policy == "strict":
            raw, adjusted_close, _, invalid = self._adjustment_inputs(df)
            df["close_raw"] = raw
            df["close"] = adjusted_close
            df["missing_adjustment_ratio"] = invalid
            df.loc[invalid, ["open", "high", "low", "close"]] = np.nan
        core = ["time", "symbol", "open", "high", "low", "close", "volume"]
        if adjusted and self.adjustment_policy == "strict":
            core += ["close_raw", "missing_adjustment_ratio"]
        for col in core:
            if col not in df.columns:
                df[col] = np.nan
        required = ["time", "symbol"] if adjusted and self.adjustment_policy == "strict" else ["time", "symbol", "close"]
        out = df[core].dropna(subset=required)
        if out.empty:
            return pd.DataFrame(columns=core)
        return (
            out.sort_values(["time", "symbol"], kind="mergesort")
            .drop_duplicates(subset=["time", "symbol"], keep="last")
            .reset_index(drop=True)
        )

    def _download_daily(self, symbol: str, tf: str, start: str, end: str,
                        adjusted: bool) -> pd.DataFrame:
        try:
            eodhd_sym = self._to_eodhd(symbol)
            period = _EODHD_PERIOD_MAP[tf]
            start_date = str(equity_session_date(start))
            end_date = str(equity_session_date(end))
            data = self._request_json(f"/eod/{eodhd_sym}", params={
                "period": period,
                "from": start_date,
                "to": end_date,
            })
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            df = pd.DataFrame(data)
            if df.empty:
                return df
            if adjusted and self.adjustment_policy == "legacy":
                if "close" in df.columns:
                    df["close_raw"] = pd.to_numeric(df["close"], errors="coerce")
                if "adjusted_close" in df.columns:
                    df["close"] = pd.to_numeric(df["adjusted_close"], errors="coerce")
                if "close_raw" in df.columns and "close" in df.columns:
                    raw = df["close_raw"].astype(float)
                    adj = df["close"].astype(float)
                    ratio = (adj / raw).replace([np.inf, -np.inf], np.nan)
                    ratio = ratio.where(raw > 0).fillna(1.0)
                    for col in ("open", "high", "low"):
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float) * ratio
                if "adjusted_close" in df.columns:
                    df = df.drop(columns=["adjusted_close"])
            elif adjusted:
                raw, adjusted_close, ratio, invalid = self._adjustment_inputs(df)
                df["close_raw"] = raw
                df["close"] = adjusted_close
                for col in ("open", "high", "low"):
                    if col in df.columns:
                        values = pd.to_numeric(df[col], errors="coerce")
                        df[col] = values * ratio
                df.loc[invalid, ["open", "high", "low", "close"]] = np.nan
                df["missing_adjustment_ratio"] = invalid
                if "adjusted_close" in df.columns:
                    df = df.drop(columns=["adjusted_close"])
            elif "adjusted_close" in df.columns:
                df = df.drop(columns=["adjusted_close"])
            df["time"] = pd.to_datetime(df["date"])
            df["symbol"] = symbol
            core = ["time", "symbol", "open", "high", "low", "close", "close_raw", "volume", "missing_adjustment_ratio"]
            keep = [c for c in core if c in df.columns]
            out = df[keep].sort_values("time").drop_duplicates(subset=["time"], keep="last")
            observed = pd.DatetimeIndex(out["time"])
            if not is_date_only_bound(start):
                out = out.loc[observed >= equity_timestamp_bound_local(start)]
                observed = pd.DatetimeIndex(out["time"])
            if not is_date_only_bound(end):
                out = out.loc[observed < equity_timestamp_bound_local(end)]
            return out.reset_index(drop=True)
        except Exception as e:
            log.warning("EODHD daily download failed for %s (%s): %s", symbol, tf, e)
            empty = pd.DataFrame()
            empty.attrs["_flexdata_failed_symbols"] = {
                symbol.upper(): f"{type(e).__name__}: {e}"
            }
            return empty

    def _download_intraday(self, symbol: str, tf: str, start: str, end: str) -> pd.DataFrame:
        try:
            eodhd_sym = self._to_eodhd(symbol)
            interval = _EODHD_INTERVAL_MAP[tf]
            assume_tz = self.convert_to_tz or "UTC"
            start_is_date = isinstance(start, str) and bool(_DATE_ONLY_RE.match(start))
            end_is_date = isinstance(end, str) and bool(_DATE_ONLY_RE.match(end))
            start_s = f"{start} 00:00:00" if start_is_date else start
            end_s = f"{end} 23:59:59" if end_is_date else end
            start_ts = self._unix_seconds(start_s, assume_tz=assume_tz)
            end_ts = self._unix_seconds(end_s, assume_tz=assume_tz)
            if not end_is_date:
                end_ts -= 1
            chunk_delta = 30 * 86400  # 30 days in seconds
            all_rows: list[dict[str, Any]] = []
            cur = start_ts
            while cur <= end_ts:
                chunk_end = min(cur + chunk_delta, end_ts)
                data = self._request_json(f"/intraday/{eodhd_sym}", params={
                    "interval": interval,
                    "from": str(cur),
                    "to": str(chunk_end),
                })
                if data and isinstance(data, list):
                    all_rows.extend(data)
                cur = chunk_end + 1
            if not all_rows:
                return pd.DataFrame()
            df = pd.DataFrame(all_rows)
            if df.empty:
                return df
            # EODHD intraday returns 'timestamp' (unix) and 'datetime' fields
            if "timestamp" in df.columns:
                ts_utc = pd.to_datetime(df["timestamp"], unit="s", utc=True)
            elif "datetime" in df.columns:
                ts_utc = pd.to_datetime(df["datetime"], utc=True)
            else:
                return pd.DataFrame()
            # Intraday is stored as tz-naive UTC (canonical for all markets).
            df["time"] = ts_utc.dt.tz_localize(None)
            if str(self.exchange or "").strip().upper() == "US":
                df = us_equity_session_bars(df, rth=self.filter_us_regular_hours)
            # Optional compatibility: filter RTH using ET time-of-day derived from UTC.
            elif self.filter_us_regular_hours:
                t_et = ts_utc.dt.tz_convert("US/Eastern").dt.time
                df = df[(t_et >= pd.Timestamp("09:30:00").time()) & (t_et < pd.Timestamp("16:00:00").time())]
            df["symbol"] = symbol
            core = ["time", "symbol", "open", "high", "low", "close", "volume"]
            keep = [c for c in core if c in df.columns]
            return df[keep].sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
        except Exception as e:
            log.warning("EODHD intraday download failed for %s (%s): %s", symbol, tf, e)
            empty = pd.DataFrame()
            empty.attrs["_flexdata_failed_symbols"] = {
                symbol.upper(): f"{type(e).__name__}: {e}"
            }
            return empty

    _TYPE_ALIASES = {"CS": "Common Stock", "PS": "Preferred Stock"}

    def _list_symbols_once(self, *, market: str, type: str, delisted: bool) -> list[dict]:
        params = {"delisted": 1} if delisted else None
        data = self._request_json(f"/exchange-symbol-list/{self.exchange}", params=params)
        if not data or not isinstance(data, list):
            return []
        resolved_type = self._TYPE_ALIASES.get(type, type)
        filtered = [row for row in data if row.get("Type") == resolved_type]
        return [
            {"ticker": row["Code"], "name": row.get("Name", ""),
             "type": row.get("Type", ""), "exchange": row.get("Exchange", ""),
             "currency": row.get("Currency", ""),
             "is_delisted": bool(delisted)}
            for row in filtered
        ]

    def list_symbols(self, market: str = "stocks", type: str = "Common Stock",
                     symbol_status: str = "active") -> list[dict]:
        try:
            status = str(symbol_status or "active").strip().lower()
            if status == "active":
                return self._list_symbols_once(market=market, type=type, delisted=False)
            if status == "delisted":
                return self._list_symbols_once(market=market, type=type, delisted=True)
            if status != "all":
                raise ValueError("symbol_status must be one of: active, delisted, all")
            active = self._list_symbols_once(market=market, type=type, delisted=False)
            delisted = self._list_symbols_once(market=market, type=type, delisted=True)
            out = []
            seen = set()
            for row in active + delisted:
                ticker = str(row.get("ticker") or "").upper()
                if not ticker or ticker in seen:
                    continue
                seen.add(ticker)
                out.append(row)
            return out
        except Exception as e:
            log.warning("Failed to fetch EODHD symbol list: %s", e)
            return []

    # ── EXTRAS (not in BaseConnector ABC) ────────────────────────────

    def snapshot(self, symbols: list[str]) -> pd.DataFrame:
        """Fetch real-time quotes via EODHD real-time API."""
        if not symbols:
            return pd.DataFrame()
        rows = []
        failed: dict[str, str] = {}
        today = pd.Timestamp.now("US/Eastern").date()
        for sym in symbols:
            try:
                data = self._request_json(f"/real-time/{self._to_eodhd(sym)}")
                if data and isinstance(data, dict):
                    # Before the open the endpoint still serves the last session's quote: keep only today's.
                    stamp = pd.to_datetime(data.get("timestamp"), unit="s", utc=True, errors="coerce")
                    session = None if pd.isna(stamp) else stamp.tz_convert("US/Eastern").date()
                    if session != today:
                        failed[sym.upper()] = f"stale real-time quote: session {session}, expected {today}"
                        continue
                    rows.append({
                        "symbol": sym,
                        "open": data.get("open"),
                        "high": data.get("high"),
                        "low": data.get("low"),
                        "close": data.get("close"),
                        "volume": data.get("volume"),
                    })
            except Exception as e:
                log.warning("EODHD snapshot failed for %s: %s", sym, e)
        df = pd.DataFrame(rows)
        if not df.empty:
            df["time"] = pd.Timestamp(today)
        df = df.reset_index(drop=True)
        if failed:
            df.attrs["_flexdata_failed_symbols"] = failed
        return df

    def get_constituents(self, index_symbol: str = "GSPC") -> list[dict]:
        """Fetch index constituents (e.g. S&P 500) from EODHD."""
        try:
            data = self._request_json(f"/fundamentals/{index_symbol}.INDX", params={
                "filter": "Components",
            })
            if not data or not isinstance(data, dict):
                return []
            return [
                {"ticker": self._from_eodhd(info.get("Code", k)),
                 "name": info.get("Name", ""),
                 "sector": info.get("Sector", ""),
                 "industry": info.get("Industry", "")}
                for k, info in data.items()
                if isinstance(info, dict)
            ]
        except Exception as e:
            log.warning("EODHD get_constituents failed for %s: %s", index_symbol, e)
            return []

    def download_fundamentals(self, symbol: str) -> dict:
        """Fetch the full EODHD fundamentals payload for a symbol.

        Returns the raw vendor dict, or ``{}`` ONLY for a genuine empty/404
        payload. Transport/HTTP errors (RuntimeError from ``_request_json``)
        propagate so the API layer can record ``status='error'`` without
        advancing freshness or losing the symbol (F4). US class-share dot-form
        is converted to the vendor dash-form (F6).
        """
        data = self._request_json(f"/fundamentals/{self._to_eodhd_fundamentals(symbol)}")
        if not data or not isinstance(data, dict):
            return {}
        return data

    def download_splits(self, symbol: str) -> list[dict]:
        """Fetch the split history for a symbol.

        Returns a list of {"date": ..., "split": "4.000000/1.000000"} dicts, or
        ``[]`` ONLY for a genuine empty/404 payload. Transport/HTTP errors
        propagate (F4). US class-share dot-form is converted to the vendor
        dash-form (F6).
        """
        data = self._request_json(f"/splits/{self._to_eodhd_fundamentals(symbol)}")
        if not data or not isinstance(data, list):
            return []
        return data

    def earnings_calendar(self, start: str, end: str) -> pd.DataFrame:
        """Fetch the earnings calendar between start and end (inclusive).

        Returns a DataFrame with columns [symbol, report_date], where symbol is
        the bare local ticker (via _normalize_bulk_symbol) filtered to this
        connector's exchange namespace. Dates are tz-naive datetime64. Empty
        DataFrame with those columns on empty/failure.
        """
        columns = ["symbol", "report_date"]
        try:
            from_date = str(pd.Timestamp(start).date())
            to_date = str(pd.Timestamp(end).date())
            data = self._request_json("/calendar/earnings", params={
                "from": from_date,
                "to": to_date,
            })
            earnings = data.get("earnings") if isinstance(data, dict) else None
            if not earnings or not isinstance(earnings, list):
                return pd.DataFrame(columns=columns)
            exchange = str(self.exchange or "").strip().upper()
            rows = []
            for row in earnings:
                if not isinstance(row, dict):
                    continue
                code = str(row.get("code") or "").strip().upper()
                if not code:
                    continue
                if exchange and "." in code and not code.endswith(f".{exchange}"):
                    continue
                symbol = self._normalize_bulk_symbol(code)
                if not symbol:
                    continue
                rows.append({"symbol": symbol, "report_date": row.get("report_date")})
            if not rows:
                return pd.DataFrame(columns=columns)
            df = pd.DataFrame(rows, columns=columns)
            df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
            return df.reset_index(drop=True)
        except Exception as e:
            log.warning("EODHD earnings_calendar failed (%s..%s): %s", start, end, e)
            return pd.DataFrame(columns=columns)

    def get_constituents_history(self, index_symbol: str = "GSPC.INDX") -> list[dict]:
        """Fetch point-in-time constituents (add/remove events) from EODHD fundamentals.

        Uses the `HistoricalTickerComponents` payload (interval membership) when available.
        Caller is responsible for normalizing symbols and dates.
        """
        idx = str(index_symbol).strip()
        if not idx:
            raise ValueError("index_symbol must be non-empty")
        if not idx.upper().endswith(".INDX"):
            idx = f"{idx}.INDX"
        try:
            data = self._request_json(f"/fundamentals/{idx}", params={
                "historical": 1,
                "filter": "HistoricalTickerComponents",
            })
            comps: Any = None
            if isinstance(data, dict) and "HistoricalTickerComponents" in data:
                comps = data.get("HistoricalTickerComponents")
            elif isinstance(data, dict):
                comps = data
            elif isinstance(data, list):
                comps = data
            if not comps or not isinstance(comps, (dict, list)):
                data2 = self._request_json(f"/fundamentals/{idx}", params={"historical": 1})
                if isinstance(data2, dict) and "HistoricalTickerComponents" in data2:
                    comps = data2.get("HistoricalTickerComponents")
                # The unfiltered payload is the index's whole fundamentals: without the key it holds no history.
            if not comps or not isinstance(comps, (dict, list)):
                return []
            out = []
            if isinstance(comps, dict):
                it = comps.items()
            else:
                it = enumerate(comps)
            for k, info in it:
                if not isinstance(info, dict):
                    continue
                out.append({
                    "Code": info.get("Code", k),
                    "Name": info.get("Name", ""),
                    "StartDate": info.get("StartDate") or info.get("startDate"),
                    "EndDate": info.get("EndDate") or info.get("endDate"),
                    "IsActiveNow": info.get("IsActiveNow"),
                    "IsDelisted": info.get("IsDelisted"),
                })
            return out
        except Exception as e:
            log.warning("EODHD get_constituents_history failed for %s: %s", idx, e)
            return []
