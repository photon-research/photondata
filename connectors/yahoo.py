"""Yahoo Finance bars: unofficial source, off by default, not for redistribution."""

from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction
from json import JSONDecodeError
import logging
from math import isclose
import random
import re
import threading
import time

import numpy as np
import pandas as pd
from requests import exceptions as requests_errors

from photondata.connectors.base import BaseConnector, exclusive_provider_end
from photondata.sessions import ET, _get_xnys_calendar, filter_equities_session_utc, last_closed_us_equity_session


log = logging.getLogger("flexdata")
_MONTH_CODES = "FGHJKMNQUVXZ"
_CONTRACT = re.compile(rf"[A-Z0-9]{{1,3}}([{_MONTH_CODES}])(\d{{2}})\.(?:NYM|CMX|CME|CBT)")
_RETENTION_DAYS = {"1m": 30, "2m": 60, "5m": 60, "15m": 60, "30m": 60, "60m": 730, "90m": 60, "1h": 730}
_OHLC = ["Open", "High", "Low", "Close"]
_OHLCV = [*_OHLC, "Volume"]
_HTTP_STATUS = re.compile(r"(?:Yahoo status_code\s*=|HTTP(?: Error)?)\s*(\d{3})\b")
_HTML_OR_DECODE_ERROR = re.compile(
    r"<(?:!doctype html|html\b)|bad gateway|service unavailable|gateway timeout|internal server error|expecting value",
    re.I,
)
_REQUEST_LOCK = threading.Lock()
_NEXT_REQUEST = 0.0
_WARNED = False


def _now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_convert("UTC")


def yahoo_symbol_kind(symbol: str) -> str:
    symbol = symbol.upper()
    if _CONTRACT.fullmatch(symbol):
        return "future"
    if symbol.endswith("=F"):
        return "yahoo_continuous"
    if symbol.startswith("^"):
        return "index"
    return "equity"


def yahoo_contract_month_end(symbol: str) -> pd.Timestamp | None:
    match = _CONTRACT.fullmatch(symbol.upper())
    if match is None:
        return None
    month_code, year = match.groups()
    month = pd.Timestamp(year=2000 + int(year), month=_MONTH_CODES.index(month_code) + 1, day=1)
    return month + pd.offsets.MonthEnd()


def yahoo_intraday_available_start(timeframe: str, now: pd.Timestamp) -> pd.Timestamp | None:
    days = _RETENTION_DAYS.get(timeframe)
    # Yahoo checks retention when the request lands, after any limiter or retry delay.
    return now - pd.Timedelta(days=days - 1) if days is not None else None


def _request_slot() -> None:
    """Space history calls at least half a second apart across all instances."""
    global _NEXT_REQUEST
    with _REQUEST_LOCK:
        delay = _NEXT_REQUEST - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _NEXT_REQUEST = time.monotonic() + 0.5


def _bound(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize(ET) if ts.tzinfo is None else ts.tz_convert(ET)


def _last_closed_session(now: pd.Timestamp, futures: bool) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """The newest daily row to keep, and the futures date held back as not final yet (or None)."""
    if not futures:
        return last_closed_us_equity_session(now), None

    import exchange_calendars

    schedule = exchange_calendars.get_calendar("us_futures", start="2000-01-01", end="2050-12-31").schedule
    last = schedule["close"].searchsorted(now, side="right") - 1
    closed = schedule.index[last]
    # Yahoo labels its newest daily row with today's New York date. So in the evening, after the next
    # session reopens (18:00 ET) but before midnight, the row dated today may hold the new session's
    # partial prices, not today's (MES 2026-12-03 20:05 ET). The payload cannot tell which: a quiet
    # contract (HG the same evening) still shows the real day. So in that window the just-closed day is
    # held back as "not final yet", never a failure; the next sync re-fetches it from the stored end day.
    # Weekend evenings have no reopen, so Friday's row is kept.
    # Known limits (notes, not handled): the cutoff uses the generic us_futures hours (18:00 ET close)
    # and its holiday sessions, not each product's real close or Yahoo's holiday folding; that Yahoo
    # relabels the forming row at midnight ET is not verified (a 00:30 ET payload still dated the old
    # day would pass).
    if now >= schedule["open"].iloc[last + 1] and now.tz_convert(ET).date() == closed.date():
        return schedule.index[last - 1], closed
    return closed, None


def _undo_splits(bars: pd.DataFrame, splits: pd.Series, intraday: bool) -> list[dict]:
    dates = bars.index
    if intraday:
        dates = dates.tz_localize("UTC").tz_convert(ET).tz_localize(None).normalize()
    splits = splits.loc[splits.index > dates.min()]
    if splits.empty:
        return []

    price_factors = np.ones(len(bars))
    volume_factors = np.ones(len(bars))
    price_only = []
    for date, factor in splits.items():
        earlier = dates < date
        price_factors[earlier] *= factor
        ratio = Fraction(float(factor)).limit_denominator(20)
        if ratio.numerator <= 20 and isclose(factor, float(ratio), rel_tol=1e-6):
            volume_factors[earlier] *= factor
        else:
            price_only.append({"date": date.date().isoformat(), "factor": float(factor)})
    bars[_OHLC] = bars[_OHLC].mul(price_factors, axis=0)
    bars["Volume"] /= volume_factors
    return price_only


class YahooConnector(BaseConnector):
    LICENSE_NOTE = "unofficial source, off by default, not for redistribution"
    supports_anonymous_sync = True

    def __init__(self, *, filter_us_regular_hours: bool = True):
        # Core passes this option for every intraday source. Yahoo equities always use RTH.
        try:
            import yfinance
            from yfinance.exceptions import YFPricesMissingError, YFRateLimitError
        except ImportError as exc:
            raise ImportError("Yahoo support requires pip install 'photondata[yahoo]'") from exc

        self._yf = yfinance
        self._prices_missing_error = YFPricesMissingError
        self._transient_errors = (
            YFRateLimitError, ConnectionError, TimeoutError,
            requests_errors.ConnectionError, requests_errors.Timeout, requests_errors.ChunkedEncodingError,
        )
        try:
            from curl_cffi.requests import exceptions as curl_errors
        except ImportError:
            pass
        else:
            self._transient_errors += (curl_errors.ConnectionError, curl_errors.Timeout, curl_errors.IncompleteRead)

        self._pair_lock = threading.Lock()
        self._paired_bars = OrderedDict()

    def _warn_once(self) -> None:
        global _WARNED
        with _REQUEST_LOCK:
            if not _WARNED:
                log.warning("Yahoo Finance: %s", self.LICENSE_NOTE)
                _WARNED = True

    def _history(self, ticker, **kwargs) -> pd.DataFrame:
        for attempt in range(5):
            _request_slot()
            try:
                return ticker.history(auto_adjust=False, back_adjust=False, actions=True,
                                      repair=False, raise_errors=True, **kwargs)
            except Exception as exc:
                message = str(exc)
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is None:
                    status = getattr(exc, "status_code", None)
                if status is None:
                    match = _HTTP_STATUS.search(message)
                    status = int(match[1]) if match else None
                transient = (isinstance(exc, self._transient_errors)
                             or status == 429 or (isinstance(status, int) and 500 <= status < 600)
                             or (status is None and (
                                 isinstance(exc, (JSONDecodeError, requests_errors.JSONDecodeError))
                                 or (isinstance(exc, ValueError) and _HTML_OR_DECODE_ERROR.search(message))))
                             or "YAHOO! FINANCE IS CURRENTLY DOWN" in message)
                if attempt == 4 or not transient:
                    raise
                time.sleep(min(32, 2 ** attempt + random.random()))

    def _bar_payload(self, ticker, timeframe, start, end, futures, columns) -> pd.DataFrame:
        daily = timeframe == "1d"
        chunks = []
        while start < end:
            stop = min(start + pd.Timedelta(days=7), end) if timeframe == "1m" else end
            try:
                bars = self._history(ticker, interval=timeframe, period=None, prepost=futures and not daily,
                                     start=start.to_pydatetime(), end=stop.to_pydatetime())
            except self._prices_missing_error as exc:
                # yfinance also wraps chart errors (including retention rejections) in this exception.
                message = str(exc).lower()
                if ("yahoo error" in message or "yahoo status_code" in message
                        or "within the last" in message):
                    raise
                start = stop
                continue
            # A successful chunk can have no trades. Provider errors raise via raise_errors=True.
            if bars.empty and not set(_OHLCV).issubset(bars.columns):
                raise ValueError(f"No data returned for {timeframe}")
            if not bars.empty:
                index = bars.index
                if not isinstance(index, pd.DatetimeIndex) or index.tz is None or index.hasnans:
                    raise ValueError("Invalid Yahoo bar timestamps")
                if daily:
                    times = index.tz_localize(None).normalize()
                    keep = (times >= start.tz_localize(None)) & (times < stop.tz_localize(None))
                else:
                    times = index.tz_convert("UTC").tz_localize(None)
                    keep = (index >= start) & (index < stop)
                chunks.append(bars.loc[keep, columns].set_axis(times[keep]))
            start = stop

        if not chunks:
            return pd.DataFrame(columns=columns)
        bars = pd.concat(chunks).sort_index(kind="stable")
        return bars.loc[~bars.index.duplicated(keep="last")]

    def _equity_splits(self, ticker) -> pd.Series:
        actions = self._history(ticker, interval="1d", period="max", prepost=False)
        if actions.empty or "Stock Splits" not in actions:
            raise ValueError("No full-history Yahoo actions returned")
        if not isinstance(actions.index, pd.DatetimeIndex) or actions.index.hasnans:
            raise ValueError("Invalid Yahoo action timestamps")
        splits = actions.loc[actions["Stock Splits"].ne(0), "Stock Splits"].copy()
        if not np.isfinite(splits).all() or splits.le(0).any():
            raise ValueError("Invalid Yahoo split factors")
        splits.index = splits.index.tz_localize(None).normalize()
        return splits.sort_index()

    def adjustment_factor(self, symbol: str, since) -> pd.Series:
        """Adjusted close / unadjusted close per session, dividends and splits, from ten days before ``since``."""
        return self.reference_bars(symbol, since)["factor"]

    def reference_bars(self, symbol: str, since) -> pd.DataFrame:
        """``adjustment_factor`` and the unadjusted high and low per session, from ten days before ``since``."""
        self._warn_once()
        start = (pd.Timestamp(since) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        bars = self._history(self._yf.Ticker(symbol.upper().replace(".", "-")), interval="1d", start=start,
                             prepost=False)
        if bars.empty:
            raise ValueError(f"No Yahoo bars for {symbol}")
        bars = bars[bars["Close"].gt(0) & bars["Adj Close"].gt(0)]
        # Yahoo's Close is already split-adjusted, so the splits after a session belong to its factor too.
        splits = bars["Stock Splits"].where(bars["Stock Splits"].gt(0), 1.0)
        later = splits[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
        out = pd.DataFrame({"factor": bars["Adj Close"] / bars["Close"] / later,
                            "high": bars["High"] * later, "low": bars["Low"] * later})
        out.index = out.index.tz_localize(None).normalize()
        return out[~out.index.duplicated(keep="last")]

    def download_bars(self, symbol: str, timeframe: str, start: str, end: str,
                      adjusted: bool) -> pd.DataFrame:
        self._warn_once()
        symbol = symbol.upper()
        attrs = {"flexdata_source_note": self.LICENSE_NOTE}
        try:
            kind = yahoo_symbol_kind(symbol)
            futures = kind in {"future", "yahoo_continuous"}
            if futures:
                attrs["flexdata_futures_unadjusted"] = True
            if kind == "yahoo_continuous":
                attrs["flexdata_yahoo_continuous"] = True

            daily = timeframe == "1d"
            now = _now_utc()
            if kind == "future":
                if now.tz_convert(ET).date() > yahoo_contract_month_end(symbol).date():
                    raise ValueError(f"Yahoo contract {symbol} expired")

            start, end = _bound(start), _bound(exclusive_provider_end(end))
            key = (symbol, timeframe, start, end)
            if not daily:
                available = yahoo_intraday_available_start(timeframe, now)
                if available is None:
                    raise ValueError(f"Unsupported Yahoo interval: {timeframe}")
                if end <= available:
                    raise ValueError(f"Outside Yahoo retention for {timeframe}")
                if start < available:
                    attrs["flexdata_capped"] = {"requested_start": start.isoformat(),
                                                "available_start": available.isoformat()}
                    start = available

            if kind != "equity":
                # Consume the opposite lane once. A later sync should fetch fresh bars.
                with self._pair_lock:
                    pending = self._paired_bars.pop(key, None)
                if pending is not None:
                    previous_lane, fetched_at, payload = pending
                    if previous_lane != adjusted and abs(now - fetched_at) < pd.Timedelta(minutes=1):
                        return payload

            ticker = self._yf.Ticker(symbol)
            adjust_daily = daily and kind == "equity" and adjusted
            columns = [*_OHLCV, "Adj Close"] if adjust_daily else _OHLCV
            bars = self._bar_payload(ticker, timeframe, start, end, futures, columns)
            if not bars.empty:
                if daily:
                    last_closed, held = _last_closed_session(now, futures)
                    if held is not None and (bars.index == held).any():
                        attrs["flexdata_not_final"] = f"{held.date()} held back until the next sync (Yahoo evening row)"
                    bars = bars.loc[bars.index <= last_closed]
                    if kind == "index":
                        bars = bars.loc[bars.index.isin(_get_xnys_calendar().sessions)]
                elif kind == "equity":
                    bars = filter_equities_session_utc(bars)
            if bars.empty and "flexdata_not_final" in attrs:
                empty = pd.DataFrame()   # only not-final dates were asked for: no rows, no failure
                empty.attrs.update(attrs)
                return empty
            if bars.empty:
                raise ValueError(f"No data returned for {symbol}/{timeframe}")

            bars = bars.copy()
            if kind == "equity":
                splits = self._equity_splits(ticker)
                if adjust_daily:
                    ratio = bars.pop("Adj Close") / bars["Close"]
                    if not np.isfinite(ratio).all() or ratio.le(0).any():
                        raise ValueError("Invalid Yahoo adjusted close ratio")
                    bars[_OHLC] = bars[_OHLC].mul(ratio, axis=0)
                else:
                    price_only = _undo_splits(bars, splits, intraday=not daily)
                    if price_only:
                        attrs["flexdata_yahoo_price_only_factors"] = price_only

            bars.columns = bars.columns.str.lower()
            bars.insert(0, "symbol", symbol)
            bars.insert(0, "time", bars.index)
            bars.reset_index(drop=True, inplace=True)
            bars.attrs.update(attrs)
            if kind != "equity":
                with self._pair_lock:
                    self._paired_bars[key] = (adjusted, now, bars.copy())
                    if len(self._paired_bars) > 16:
                        self._paired_bars.popitem(last=False)
            return bars
        except Exception as exc:
            attrs.pop("flexdata_capped", None)
            attrs["_flexdata_failed_symbols"] = {symbol: f"{type(exc).__name__}: {exc}"}
            empty = pd.DataFrame()
            empty.attrs.update(attrs)
            return empty

    def list_symbols(self, market: str = "stocks", type: str = "CS") -> list[dict]:
        """Yahoo has no symbol listing endpoint used by FlexData."""
        self._warn_once()
        return []
