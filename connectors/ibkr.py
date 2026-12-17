"""IBKR historical bars from a logged-in TWS or IB Gateway via read-only ib_async.

The store keeps daily bars only. Intraday bars come from fetch() and
photondata.ibkr_bars() without storage because IBKR serves stock prices on
today's split basis.
"""
import asyncio
from collections import OrderedDict
import logging
from math import ceil
import re
import threading
from time import monotonic
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from photondata import sessions
from photondata.connectors.base import BaseConnector, is_date_only_bound


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7497
DEFAULT_CLIENT_ID = 992

_BAR_SIZES = {"1m": "1 min", "5m": "5 mins", "15m": "15 mins", "30m": "30 mins",
              "1h": "1 hour", "1d": "1 day"}
_CHUNKS = {"1m": ("1 D", 1), "5m": ("1 W", 7), "15m": ("2 W", 14),
           "30m": ("1 M", 30), "1h": ("1 M", 30)}
_HOME = {"TSE": "CAD", "VENTURE": "CAD", "ASX": "AUD", "LSE": "GBP", "IBIS": "EUR",
         "FWB": "EUR", "SBF": "EUR", "AEB": "EUR", "BVME": "EUR", "BM": "EUR", "EBS": "CHF",
         "SEHK": "HKD", "TSEJ": "JPY", "SGX": "SGD", "SFB": "SEK"}
_US_VENUES = {"NYSE", "NASDAQ", "ARCA", "AMEX", "BATS", "IEX"}
_COLUMNS = ["time", "symbol", "open", "high", "low", "close", "volume"]

_SESSIONS = {}
_SESSIONS_LOCK = threading.Lock()
log = logging.getLogger(__name__)


class IbkrError(RuntimeError):
    """An IBKR connection, contract lookup, or bar request failed."""


class _Session:
    def __init__(self, address):
        self.address = address
        self.loop = asyncio.new_event_loop()
        self.lock = threading.Lock()
        self.ib = None
        self.contracts = {}
        self.heads = {}
        self.replies = OrderedDict()
        self.next_request = 0.0
        self.down_until = 0.0
        self.down_reason = ""
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run(self, coro_factory, timeout):
        with self.lock:
            if self.loop.is_closed():
                raise IbkrError("IBKR: session was disconnected")
            return asyncio.run_coroutine_threadsafe(coro_factory(), self.loop).result(timeout)

    async def connect(self):
        if self.ib is not None and self.ib.isConnected():
            return self.ib
        if monotonic() < self.down_until:
            raise IbkrError(self.down_reason)
        try:
            from ib_async import IB, StartupFetchNONE
        except ImportError as exc:
            raise IbkrError("IBKR needs ib_async: pip install 'photondata[ibkr]'") from exc

        host, port, client_id = self.address
        try:
            ib = IB()
            ib.RaiseRequestErrors = True
            await ib.connectAsync(host, port, clientId=client_id, timeout=20,
                                  readonly=True, fetchFields=StartupFetchNONE)
        except Exception as exc:
            self.down_reason = (
                f"IBKR: cannot reach TWS or IB Gateway at {host}:{port} "
                f"(start it, log in, enable the API socket; client id {client_id} must be free): {exc}"
            )
            self.down_until = monotonic() + 60
            raise IbkrError(self.down_reason) from exc
        self.ib = ib
        return ib

    def remember(self, key, value):
        self.replies[key] = (monotonic(), value, pd.Timestamp.now("UTC"))
        self.replies.move_to_end(key)
        if len(self.replies) > 32:
            self.replies.popitem(last=False)

    async def pace(self, request_interval):
        wait = self.next_request - monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        self.next_request = monotonic() + request_interval


def disconnect_all():
    """Disconnect and stop the shared IBKR sessions."""
    async def disconnect(ib):
        ib.disconnect()

    with _SESSIONS_LOCK:
        for session in _SESSIONS.values():
            with session.lock:
                try:
                    if session.ib is not None:
                        asyncio.run_coroutine_threadsafe(disconnect(session.ib), session.loop).result()
                except Exception:
                    log.exception("IBKR disconnect failed for %s", session.address)
                finally:
                    session.loop.call_soon_threadsafe(session.loop.stop)
                    session.thread.join()
                    session.loop.close()
        _SESSIONS.clear()


def _bound(value, timezone, *, inclusive_date_end=False):
    bound = pd.Timestamp(value)
    if inclusive_date_end and is_date_only_bound(value):
        bound += pd.Timedelta(days=1)
    if bound.tzinfo is None:
        return bound.tz_localize(timezone, nonexistent="shift_forward", ambiguous=True)
    return bound.tz_convert(timezone)


class IbkrConnector(BaseConnector):
    supports_anonymous_sync = True

    def __init__(self, *, host=DEFAULT_HOST, port=DEFAULT_PORT, client_id=DEFAULT_CLIENT_ID,
                 exchange="US", request_interval=1.0, timeout=120, filter_us_regular_hours=True):
        if client_id == 0:
            # ib_async binds manual TWS orders to client 0 on connect; a data connection must not.
            raise ValueError("IBKR client id 0 is TWS's order-binding client; use another client id")
        if not timeout or timeout <= 0:
            raise ValueError("IBKR timeout must be a positive number of seconds")
        self.address = (host, port, client_id)
        self.exchange = exchange.upper()
        self.request_interval = request_interval
        self.timeout = timeout

    def list_symbols(self, market="stocks", type="CS"):
        return []

    def _request_error(self, exc, contract, symbol):
        code = getattr(exc, "code", None)
        message = str(getattr(exc, "message", str(exc)))
        venue = ("IDEALPRO" if self.exchange == "FX" else
                 getattr(contract, "primaryExchange", "") or self.exchange)
        if code in {354, 10089, 10090, 10168} or (code == 162 and any(
            term in message.lower() for term in ("permission", "not subscribed", "no market data")
        )):
            return IbkrError(
                f"IBKR: this login has no market data subscription for {contract.secType} on {venue} "
                f"(error {code}: {message}). Historical bars need that market's subscription: "
                "Client Portal > Settings > Market Data Subscriptions."
            )
        if code == 10197:
            return IbkrError("IBKR: another session of this login is using the market data (error 10197); "
                             "log out the other session or use the paper login.")
        if code == 200:
            return IbkrError(f"IBKR: no contract for {symbol} on {venue}")
        return IbkrError(f"IBKR error {code}: {message}")

    async def _contract(self, session, ib, symbol):
        from ib_async import Contract, RequestError

        key = (self.exchange, symbol)
        if key in session.contracts:
            return session.contracts[key]

        if self.exchange == "FX":
            query = Contract(secType="CASH", symbol=symbol[:3], currency=symbol[3:], exchange="IDEALPRO")
        elif self.exchange == "US":
            query = Contract(secType="STK", symbol=symbol.replace(".", " "), exchange="SMART", currency="USD")
        else:
            query = Contract(secType="STK", symbol=symbol, exchange="SMART", primaryExchange=self.exchange,
                             currency=_HOME.get(self.exchange, ""))
        try:
            matches = await asyncio.wait_for(ib.reqContractDetailsAsync(query), self.timeout)
        except RequestError as exc:
            raise self._request_error(exc, query, symbol) from exc
        except asyncio.TimeoutError as exc:
            raise IbkrError(f"IBKR: contract lookup timed out for {symbol}") from exc

        if self.exchange == "US" and len(matches) > 1:
            matches = [d for d in matches if d.contract.primaryExchange in _US_VENUES]
        elif self.exchange not in {"US", "FX"}:
            matches = [d for d in matches if d.contract.primaryExchange == self.exchange]
        if not matches:
            venue = "IDEALPRO" if self.exchange == "FX" else self.exchange
            raise IbkrError(f"IBKR: no contract for {symbol} on {venue}")
        if len(matches) > 1:
            candidates = ", ".join(f"{d.contract.symbol}@{d.contract.primaryExchange} {d.contract.conId}"
                                   for d in matches)
            raise IbkrError(f"IBKR: ambiguous contract for {symbol}: {candidates}")
        details = matches[0]
        timezone = "America/New_York" if self.exchange in {"US", "FX"} else details.timeZoneId
        try:
            ZoneInfo(timezone)
        except (TypeError, ValueError, ZoneInfoNotFoundError) as exc:
            raise IbkrError(f"IBKR: invalid time zone {timezone!r} for {symbol}") from exc
        session.contracts[key] = (details.contract, timezone)
        return session.contracts[key]

    async def _head(self, session, contract, what, rth):
        from ib_async import RequestError

        key = (contract.conId, what, rth)
        for attempt in range(4):
            if key in session.heads:
                break
            ib = await session.connect()
            await session.pace(self.request_interval)
            try:
                head = await asyncio.wait_for(ib.reqHeadTimeStampAsync(contract, what, rth, 2), self.timeout)
                session.heads[key] = pd.to_datetime(head, utc=True)
            except RequestError as exc:
                message = str(getattr(exc, "message", str(exc))).lower()
                if "pacing violation" in message and attempt < 3:
                    await asyncio.sleep(60)
                    continue
                error = self._request_error(exc, contract, contract.symbol)
                if "returned no data" not in message and "no market data subscription" not in str(error):
                    raise error from exc
                # IBKR has no earliest date for this contract, or the bar request will report the refusal.
                session.heads[key] = None
            except asyncio.TimeoutError as exc:
                raise IbkrError(f"IBKR: head timestamp request timed out for {contract.symbol}") from exc
        return session.heads.get(key)

    async def _historical(self, session, contract, symbol, end, duration, bar_size, what, rth):
        from ib_async import RequestError

        key = (contract.conId, end, duration, bar_size, what, rth, 2)
        cached = session.replies.get(key)
        if cached is not None and monotonic() - cached[0] < 60:
            session.replies.move_to_end(key)
            if isinstance(cached[1], IbkrError):
                raise cached[1]
            return cached[1], cached[2]

        for attempt in range(4):
            ib = await session.connect()
            await session.pace(self.request_interval)
            started = monotonic()
            try:
                bars = await ib.reqHistoricalDataAsync(contract, end, duration, bar_size, what, rth,
                                                       formatDate=2, timeout=self.timeout)
            except RequestError as exc:
                code = getattr(exc, "code", None)
                message = str(getattr(exc, "message", str(exc))).lower()
                if code == 162 and "pacing violation" in message and attempt < 3:
                    await asyncio.sleep(60)
                    continue
                if code == 162 and "returned no data" in message:
                    bars = []
                else:
                    # Remember the refusal too: asking the same thing again within 15 s is a pacing violation.
                    error = self._request_error(exc, contract, symbol)
                    session.remember(key, error)
                    raise error from exc
            else:
                if not bars and monotonic() - started >= self.timeout - 1:
                    raise IbkrError(f"IBKR: request timed out for {symbol} ({bar_size}, {what})")
            session.remember(key, bars)
            return bars, session.replies[key][2]

    def fetch(self, symbol, timeframe, start, end, adjusted=True, rth=None) -> pd.DataFrame:
        """Fetch historical bars using venue-local bounds without writing to disk."""
        if timeframe not in _BAR_SIZES:
            raise IbkrError(f"IBKR: unsupported timeframe {timeframe!r}; use {', '.join(_BAR_SIZES)}")
        symbol = symbol.upper()
        if self.exchange == "FX" and not re.fullmatch(r"[A-Z]{6}", symbol):
            raise IbkrError(f"IBKR: FX symbol must be six letters, such as EURUSD: {symbol!r}")
        try:
            with _SESSIONS_LOCK:
                session = _SESSIONS.get(self.address)
                if session is None:
                    session = _SESSIONS[self.address] = _Session(self.address)
            # Each request has a timeout. An intraday walk can make many requests.
            return session.run(lambda: self._fetch(session, symbol, timeframe, start, end, adjusted, rth),
                               timeout=None)
        except IbkrError:
            raise
        except Exception as exc:
            raise IbkrError(f"IBKR: {symbol}/{timeframe}: {exc}") from exc

    async def _fetch(self, session, symbol, timeframe, start, end, adjusted, rth):
        ib = await session.connect()
        contract, timezone = await self._contract(session, ib, symbol)
        daily = timeframe == "1d"
        stock = self.exchange != "FX"
        rth = int(stock) if daily else bool(rth)
        # Daily bounds read like the store reads them (New York); intraday naive bounds are venue-local.
        bound_zone = "America/New_York" if daily else timezone
        start = _bound(start, bound_zone).tz_convert("UTC")
        end = _bound(end, bound_zone, inclusive_date_end=True).tz_convert("UTC")
        now = pd.Timestamp.now("UTC")
        today = now.tz_convert(timezone).date()
        columns = [*_COLUMNS, "vwap", "cnt"] if stock else _COLUMNS
        head_what = "TRADES" if stock else "MIDPOINT"
        head = await self._head(session, contract, head_what, rth)
        eff_start = max(start, head) if head is not None else start
        if eff_start >= min(end, now):
            return pd.DataFrame(columns=columns).astype({"time": "datetime64[ns]"})

        if daily:
            first_day = eff_start.tz_convert(timezone).date()
            days = (today - first_day).days + 2
            duration = f"{days} D" if days <= 365 else f"{ceil(days / 365)} Y"
            what = "ADJUSTED_LAST" if stock and adjusted else head_what
            bars, answered = await self._historical(session, contract, symbol, "", duration, "1 day", what, rth)
            if bars and head is not None:
                first = min(pd.Timestamp(b.date).date() for b in bars)
                if (first - first_day).days > 10:
                    raise IbkrError(
                        f"IBKR returned daily bars from {first} but has data from "
                        f"{head.tz_convert(timezone).date()}; the reply is incomplete, try again"
                    )
        else:
            bars, answered = [], None
            duration, step = _CHUNKS[timeframe]
            step = pd.Timedelta(days=step)
            chunk_end = min(end, now)
            while chunk_end > eff_start:
                chunk, chunk_answered = await self._historical(
                    session, contract, symbol, chunk_end.strftime("%Y%m%d-%H:%M:%S"),
                    duration, _BAR_SIZES[timeframe], head_what, rth)
                answered = answered or chunk_answered   # the newest chunk holds the forming bar
                bars.extend(chunk)
                first = min((pd.Timestamp(b.date) for b in chunk), default=chunk_end)
                chunk_end = first if first < chunk_end else chunk_end - step

        rows = []
        for bar in bars:
            row = (bar.date, symbol, bar.open, bar.high, bar.low, bar.close, bar.volume if stock else float("nan"))
            if stock:
                row += (bar.average, bar.barCount)
            rows.append(row)
        frame = pd.DataFrame.from_records(rows, columns=columns)
        if stock:
            frame[["vwap", "cnt"]] = frame[["vwap", "cnt"]].mask(frame[["vwap", "cnt"]] <= 0)
        times = pd.to_datetime(frame["time"], utc=not daily)
        answered = answered or now
        if daily:
            times = times.dt.normalize()
            start = start.tz_convert(bound_zone).tz_localize(None)
            end = end.tz_convert(bound_zone).tz_localize(None)
            if self.exchange == "US":
                closed = times <= pd.Timestamp(sessions.last_closed_us_equity_session(answered).date())
            else:
                closed = times < pd.Timestamp(answered.tz_convert(timezone).date())
            frame["time"] = times
        else:
            closed = times + pd.Timedelta(timeframe) <= answered
            frame["time"] = times.dt.tz_localize(None)
        return (frame.loc[closed & (times >= start) & (times < end)]
                .drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True))

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        if timeframe != "1d":
            reason = "IBKR intraday is not stored; use photondata.ibkr_bars(symbol, timeframe='5m', ...) to fetch it"
        else:
            try:
                return self.fetch(symbol, timeframe, start, end, adjusted=adjusted)
            except Exception as exc:
                reason = str(exc)
                log.warning("IBKR download failed for %s: %s", symbol, reason)
        frame = pd.DataFrame()
        frame.attrs["_flexdata_failed_symbols"] = {symbol.upper(): reason}
        return frame
