"""CCXT connector — fetch recent/current crypto candles from exchange API."""
import logging
import time as _time
from datetime import datetime, timezone
from typing import Optional
import pandas as pd

from photondata.connectors import binance_ban

log = logging.getLogger("flexdata")

_DEFAULT_LIMIT = 1000
_MAX_RETRIES = 3


class CCXTConnector:
    """Fetch recent OHLCV + funding rates via CCXT (Binance)."""

    _binance = False

    def __init__(self, exchange_id: str = "binance",
                 default_type: str = "swap"):
        import ccxt
        self._ccxt = ccxt
        self._default_type = default_type
        self._exchange = getattr(ccxt, exchange_id)({
            "enableRateLimit": True,
            "timeout": 30000,
            "options": {"defaultType": default_type},
        })
        self._markets_loaded = False
        self._binance = exchange_id.startswith("binance")

    def _ensure_markets(self):
        if not self._markets_loaded:
            self._send(self._exchange.load_markets)
            self._markets_loaded = True

    def _send(self, fn):
        """Obey and record the host-wide Binance ban shared by local clients."""
        if not self._binance:
            return fn()
        until = binance_ban.banned_until()
        if until is not None:
            raise self._ccxt.DDoSProtection(
                f"binance 418 banned until {int(until.timestamp() * 1000)} "
                "(shared ban file); request not sent")
        try:
            return fn()
        except (self._ccxt.RateLimitExceeded, self._ccxt.DDoSProtection) as e:
            until = binance_ban.ban_expiry(e, getattr(self._exchange, "last_response_headers", None))
            binance_ban.record_ban(until)
            log.warning("binance_request_denied: recorded host-wide ban until %s: %s",
                        until.isoformat(), e)
            raise

    def _is_retryable(self, e: Exception) -> bool:
        return isinstance(e, (
            self._ccxt.RequestTimeout,
            self._ccxt.NetworkError,
            self._ccxt.ExchangeNotAvailable,
        ))

    def _retry(self, fn, label: str = "", retries: int = _MAX_RETRIES):
        last_err = None
        for attempt in range(max(1, retries)):
            try:
                return self._send(fn)
            except Exception as e:
                last_err = e
                if isinstance(e, (self._ccxt.RateLimitExceeded, self._ccxt.DDoSProtection)):
                    raise
                if not self._is_retryable(e):
                    raise
                if attempt >= retries - 1:
                    raise
                sleep = min(32, 2 ** attempt)
                log.debug("CCXT retry %d/%d for %s: %s (sleep %.0fs)",
                          attempt + 1, retries, label, e, sleep)
                _time.sleep(sleep)
        raise last_err  # pragma: no cover

    # ── OHLCV ────────────────────────────────────────────────────────

    def fetch_ohlcv(self, ccxt_symbol: str, timeframe: str,
                    since_ms: int, limit: int = _DEFAULT_LIMIT,
                    retries: int = _MAX_RETRIES) -> pd.DataFrame:
        """Fetch a single page of OHLCV from the exchange.
        Returns a DataFrame with columns [time, open, high, low, close, volume].
        """
        self._ensure_markets()
        data = self._retry(
            lambda: self._exchange.fetch_ohlcv(ccxt_symbol, timeframe, since=since_ms, limit=limit),
            label=f"OHLCV {ccxt_symbol} {timeframe}",
            retries=retries,
        )
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data, columns=["time", "open", "high", "low", "close", "volume"])
        time_values = pd.to_numeric(df["time"], errors="coerce")
        df["time"] = (
            pd.to_datetime(time_values, unit="ms", utc=True)
            .dt.tz_convert(None)
            .astype("datetime64[ns]")
        )
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def fetch_ohlcv_range(self, ccxt_symbol: str, timeframe: str,
                          since_ms: int, until_ms: Optional[int] = None,
                          limit: int = _DEFAULT_LIMIT,
                          retries: int = _MAX_RETRIES) -> pd.DataFrame:
        """Paginate through OHLCV data from `since_ms` to `until_ms`."""
        self._ensure_markets()
        if until_ms is None:
            until_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        all_pages: list[pd.DataFrame] = []
        cursor = since_ms
        while cursor < until_ms:
            page = self.fetch_ohlcv(ccxt_symbol, timeframe, cursor, limit, retries)
            if page.empty:
                break
            all_pages.append(page)
            last_ts_ms = int(page["time"].iloc[-1].value // 10**6)
            if last_ts_ms <= cursor:
                break  # no progress, avoid infinite loop
            cursor = last_ts_ms + 1
            if len(page) < limit:
                break  # last page
        if not all_pages:
            return pd.DataFrame()
        return pd.concat(all_pages).drop_duplicates(subset=["time"], keep="last") \
            .sort_values("time").reset_index(drop=True)

    def snapshot(self, ccxt_symbol: str, timeframe: str = "1d",
                 retries: int = _MAX_RETRIES, limit: int = 1) -> pd.DataFrame:
        """Fetch the current (possibly partial) candle for a symbol, and the `limit - 1` completed ones before it."""
        self._ensure_markets()
        data = self._retry(
            lambda: self._exchange.fetch_ohlcv(ccxt_symbol, timeframe, limit=limit),
            label=f"snapshot {ccxt_symbol}",
            retries=retries,
        )
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data, columns=["time", "open", "high", "low", "close", "volume"])
        time_values = pd.to_numeric(df["time"], errors="coerce")
        df["time"] = (
            pd.to_datetime(time_values, unit="ms", utc=True)
            .dt.tz_convert(None)
            .astype("datetime64[ns]")
        )
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    # ── Symbol availability ──────────────────────────────────────────

    def available_symbols(self) -> set[str]:
        """Return set of active CCXT symbols on the exchange."""
        self._ensure_markets()
        return {
            sym for sym, market in self._exchange.markets.items()
            if market.get("type") == self._default_type and market.get("active", True)
        }

    # ── Funding rates ─────────────────────────────────────────────────

    def fetch_funding_rates(self, ccxt_symbol: str, since_ms: int,
                            until_ms: Optional[int] = None,
                            limit: int = _DEFAULT_LIMIT,
                            retries: int = _MAX_RETRIES) -> pd.DataFrame:
        """Paginate through funding rate history. Returns [time, funding_rate, mark_price, index_price]."""
        self._ensure_markets()
        if until_ms is None:
            until_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        all_pages: list[pd.DataFrame] = []
        cursor = since_ms
        while cursor < until_ms:
            data = self._retry(
                lambda c=cursor: self._exchange.fetch_funding_rate_history(
                    ccxt_symbol, since=c, limit=limit,
                ),
                label=f"funding {ccxt_symbol}",
                retries=retries,
            )
            if not data:
                break
            rows = [{
                "time": pd.Timestamp(r["timestamp"], unit="ms", tz="UTC").tz_convert(None),
                "funding_rate": r.get("fundingRate"),
                "mark_price": r.get("markPrice"),
                "index_price": r.get("indexPrice"),
            } for r in data]
            page = pd.DataFrame(rows)
            all_pages.append(page)
            last_ts_ms = data[-1]["timestamp"]
            if last_ts_ms <= cursor:
                break
            cursor = last_ts_ms + 1
            if len(data) < limit:
                break
        if not all_pages:
            return pd.DataFrame()
        return pd.concat(all_pages).drop_duplicates(subset=["time"], keep="last") \
            .sort_values("time").reset_index(drop=True)
