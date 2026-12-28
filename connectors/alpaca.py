"""Standalone Alpaca connector using alpaca-py SDK.

Storage contract (flexdata):
- Daily bars: `time` is a tz-naive date (midnight).
- Intraday bars: `time` is stored as tz-naive UTC (session filtering is applied at read-time).
"""
from __future__ import annotations
import logging
import os
from typing import Optional
import pandas as pd
from photondata.connectors.base import BaseConnector, equity_timestamp_bound_utc, us_equity_session_bars
from photondata.config import get_secret

log = logging.getLogger("flexdata")

_TF_MAP = {
    "1m": (1, "Minute"),
    "2m": (2, "Minute"),
    "5m": (5, "Minute"),
    "10m": (10, "Minute"),
    "15m": (15, "Minute"),
    "30m": (30, "Minute"),
    "1h": (1, "Hour"),
    "2h": (2, "Hour"),
    "4h": (4, "Hour"),
    "1d": (1, "Day"),
    "1w": (1, "Week"),
    "1mo": (1, "Month"),
}
_INTRADAY_UNITS = {"Minute", "Hour"}
# Per-request socket timeout, like the Polygon/EODHD connectors. alpaca-py sends with a
# plain requests.Session and no timeout, so one hung request would block the caller forever.
_HTTP_TIMEOUT_SECONDS = 30.0
_SNAPSHOT_MAX_AGE = pd.Timedelta(minutes=30)


def _with_http_timeout(client):
    import requests

    class _TimeoutSession(requests.Session):
        def request(self, method, url, **kwargs):
            kwargs.setdefault("timeout", _HTTP_TIMEOUT_SECONDS)
            return super().request(method, url, **kwargs)

    client._session = _TimeoutSession()
    return client


def _is_date_only_str(x) -> bool:
    return isinstance(x, str) and len(x) == 10 and x[4] == "-" and x[7] == "-"


def _resolve_timeframe(tf: str):
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    tf = str(tf).lower()
    if tf in _TF_MAP:
        amount, unit_name = _TF_MAP[tf]
        return TimeFrame(amount=amount, unit=getattr(TimeFrameUnit, unit_name))
    if tf.endswith("mo") and tf[:-2].isdigit():
        return TimeFrame(amount=int(tf[:-2]), unit=TimeFrameUnit.Month)
    for suffix, unit_name in (("m", "Minute"), ("h", "Hour"), ("d", "Day"), ("w", "Week")):
        if tf.endswith(suffix) and tf[:-len(suffix)].isdigit():
            return TimeFrame(amount=int(tf[:-len(suffix)]), unit=getattr(TimeFrameUnit, unit_name))
    raise ValueError(f"Unsupported timeframe: {tf}")


def _is_intraday(tf: str) -> bool:
    tf = str(tf).lower()
    if tf in _TF_MAP:
        return _TF_MAP[tf][1] in _INTRADAY_UNITS
    return tf.endswith("m") or tf.endswith("h")


def _alpaca_exclusive_end(end) -> pd.Timestamp:
    """Translate FlexData's date-inclusive/timestamp-exclusive end to Alpaca.

    Alpaca returns a bar stamped exactly at ``end``, so the bound stops one second short of
    it (bars start on whole minutes).
    """
    ts = pd.Timestamp(end)
    if _is_date_only_str(end):
        ts += pd.Timedelta(days=1)
    return equity_timestamp_bound_utc(ts) - pd.Timedelta(seconds=1)


def _alpaca_start(start) -> pd.Timestamp:
    return equity_timestamp_bound_utc(start)


def _segment_bound(day, fallback) -> str:
    """Date-only bound for one ticker-history segment (the request bound when open)."""
    if day is None:
        return fallback
    return str(pd.Timestamp(day).date())


class AlpacaConnector(BaseConnector):
    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        *,
        feed: Optional[str] = None,
        filter_us_regular_hours: bool = True,
        **_kwargs,
    ):
        self.api_key = (
            api_key
            or os.environ.get("ALPACA_API_KEY")
            or os.environ.get("APCA_API_KEY_ID")
            or get_secret("alpaca_api_key", "ALPACA_API_KEY", "APCA_API_KEY_ID")
        )
        self._secret_key = (
            secret_key
            or os.environ.get("ALPACA_SECRET_KEY")
            or os.environ.get("APCA_API_SECRET_KEY")
            or get_secret("alpaca_secret_key", "ALPACA_SECRET_KEY", "APCA_API_SECRET_KEY")
        )
        self.feed = feed.lower() if isinstance(feed, str) and feed else None
        self.filter_us_regular_hours = filter_us_regular_hours
        self._data_client = None
        self._trading_client = None
        if not self.api_key:
            log.warning("ALPACA_API_KEY is not set; AlpacaConnector calls will fail.")
        if self.api_key and not self._secret_key:
            log.warning("ALPACA_SECRET_KEY is not set; AlpacaConnector calls will fail.")

    def _get_data_client(self):
        if self._data_client is None:
            from alpaca.data.historical.stock import StockHistoricalDataClient
            self._data_client = _with_http_timeout(StockHistoricalDataClient(
                api_key=self.api_key,
                secret_key=self._secret_key,
                raw_data=False,
            ))
        return self._data_client

    def _get_trading_client(self):
        if self._trading_client is None:
            from alpaca.trading.client import TradingClient
            self._trading_client = _with_http_timeout(TradingClient(
                api_key=self.api_key,
                secret_key=self._secret_key,
                paper=True,
            ))
        return self._trading_client

    def _feed_enum(self):
        if not self.feed:
            return None
        from alpaca.data.enums import DataFeed
        return DataFeed(self.feed)

    @staticmethod
    def _adjustment_enum(adjusted: bool):
        from alpaca.data.enums import Adjustment
        return Adjustment.ALL if adjusted else Adjustment.RAW

    @staticmethod
    def _as_timestamp(v) -> Optional[pd.Timestamp]:
        if v is None:
            return None
        try:
            return pd.Timestamp(v)
        except Exception:
            return None

    @staticmethod
    def _obj_get(obj, attr: str):
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(attr)
        return getattr(obj, attr, None)

    def download_bars(self, symbol: str, timeframe: str, start: str, end: str, adjusted: bool,
                      *, asof: Optional[str] = None) -> pd.DataFrame:
        """Download bars for ``symbol``.

        ``asof`` (YYYY-MM-DD) asks Alpaca for the company that held ``symbol``
        on that day. Symbols with a reviewed ticker history are composed from
        their segments (see ``photondata.ticker_history``).
        """
        from photondata import ticker_history
        plan = None if asof else ticker_history.download_plan(symbol, timeframe, start, end)
        if plan:
            return ticker_history.compose_segments(
                symbol, plan, adjusted,
                lambda seg, adj: self.download_bars(
                    seg["ticker"], timeframe, _segment_bound(seg["start"], start),
                    _segment_bound(seg["end"], end), adj, asof=seg["asof"],
                ),
            )
        try:
            from alpaca.data.requests import StockBarsRequest
            start_ts = _alpaca_start(start)
            end_ts = _alpaca_exclusive_end(end)
            if end_ts <= start_ts:
                return pd.DataFrame()
            request_kwargs = {
                "symbol_or_symbols": symbol,
                "timeframe": _resolve_timeframe(timeframe),
                "start": start_ts,
                "end": end_ts,
                "adjustment": self._adjustment_enum(adjusted),
            }
            if asof:
                request_kwargs["asof"] = asof
            feed = self._feed_enum()
            if feed is not None:
                request_kwargs["feed"] = feed
            request = StockBarsRequest(**request_kwargs)
            barset = self._get_data_client().get_stock_bars(request)
            df = self._barset_to_df(barset, symbol=symbol, timeframe=timeframe)
            if adjusted:
                df = self._without_wrong_steps(df, symbol, timeframe, start, end, asof=asof)
            return df
        except Exception as e:
            log.warning("Alpaca download failed for %s (%s): %s", symbol, timeframe, e)
            empty = pd.DataFrame()
            empty.attrs["_flexdata_failed_symbols"] = {
                symbol.upper(): f"{type(e).__name__}: {e}"
            }
            return empty

    def download_bars_multi(
        self,
        symbols: list[str],
        timeframe: str,
        start: str,
        end: str,
        adjusted: bool,
        *,
        batch_size: int = 200,
    ) -> pd.DataFrame:
        """Fetch bars for multiple symbols in batched SDK calls.
        Returns stacked DataFrame with columns: time, symbol, open, high, low, close, volume, [vwap], [cnt].
        Symbols with a reviewed ticker history are fetched one by one through ``download_bars``.
        """
        from photondata import ticker_history
        composed = [s for s in symbols if ticker_history.download_plan(s, timeframe, start, end)]
        if composed:
            rest = [s for s in symbols if s not in composed]
            frames = [self.download_bars(s, timeframe, start, end, adjusted) for s in composed]
            if rest:
                frames.append(self.download_bars_multi(
                    rest, timeframe, start, end, adjusted, batch_size=batch_size))
            failed = {}
            for frame in frames:
                failed.update(frame.attrs.get("_flexdata_failed_symbols") or {})
            frames = [f for f in frames if not f.empty]
            result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if failed:
                result.attrs["_flexdata_failed_symbols"] = failed
            return result
        from alpaca.data.requests import StockBarsRequest
        start_ts = _alpaca_start(start)
        end_ts = _alpaca_exclusive_end(end)
        if end_ts <= start_ts:
            return pd.DataFrame()
        base_kwargs = dict(
            timeframe=_resolve_timeframe(timeframe),
            start=start_ts, end=end_ts,
            adjustment=self._adjustment_enum(adjusted),
        )
        feed = self._feed_enum()
        if feed is not None:
            base_kwargs["feed"] = feed
        frames = []
        failed_symbols: dict[str, str] = {}
        for i in range(0, len(symbols), batch_size):
            chunk = symbols[i:i + batch_size]
            try:
                barset, refused = self._ask_without_refused(chunk, lambda names: (
                    self._get_data_client().get_stock_bars(
                        StockBarsRequest(symbol_or_symbols=names, **base_kwargs))))
                failed_symbols.update({s.upper(): reason for s, reason in refused.items()})
                chunk = [s for s in chunk if s not in refused]
                if chunk:
                    self._collect_barset(barset, chunk, timeframe, frames)
            except Exception as e:
                log.warning("Alpaca multi-bar batch %d failed (%s…): %s", i // batch_size, chunk[0], e)
                reason = f"{type(e).__name__}: {e}"
                failed_symbols.update({str(sym).upper(): reason for sym in chunk})
        if adjusted:
            frames = [self._without_wrong_steps(f, f["symbol"].iloc[0], timeframe, start, end)
                      for f in frames]
            for f in frames:
                failed_symbols.update(f.attrs.get("_flexdata_failed_symbols") or {})
            frames = [f for f in frames if not f.empty]
        if not frames:
            result = pd.DataFrame()
        else:
            result = pd.concat(frames, ignore_index=True)
        if failed_symbols:
            result.attrs["_flexdata_failed_symbols"] = failed_symbols
        return result

    @staticmethod
    def _ask_without_refused(symbols, ask):
        """``(ask(names), {refused name: reason})``: one ticker Alpaca does not know (an index such as VIX3M) fails
        the whole request with "invalid symbol: X", so ask again without it, for at most 20 such names."""
        names, refused = [str(s) for s in symbols], {}
        while names:
            try:
                answer = ask(names)
                break
            except Exception as e:
                bad = (str(e).partition("invalid symbol: ")[2].split('"')[0].split("}")[0]
                       .strip().strip("\\n").upper())
                kept = [s for s in names if s.upper() != bad]
                if len(kept) == len(names) or len(refused) == 20:
                    raise
                refused.update({s: f"{type(e).__name__}: {e}" for s in names if s not in kept})
                names = kept
        else:
            answer = None
        if refused:
            log.warning("Alpaca refused %s; asked again without them", ", ".join(refused))
        return answer, refused

    def _without_wrong_steps(self, df, symbol, timeframe, start, end, *, asof=None):
        """Adjusted bars with the reviewed corrections (see photondata._adjusted_repair). Bars with a price <= 0
        carry an impossible corporate-action factor: fetch the raw bars and drop that step. If raw is not
        available the bars are returned as they are, and the store check names them."""
        from photondata._adjusted_repair import brief, correct_known_steps, drop_impossible_steps, has_nonpositive
        df = correct_known_steps(df, symbol, timeframe)
        if df.empty or not has_nonpositive(df):
            return df
        raw = self.download_bars(symbol, timeframe, start, end, False, asof=asof)
        fixed, dropped = drop_impossible_steps(df, raw)
        if has_nonpositive(fixed):
            reason = (f"adjusted prices <= 0 that could not be repaired (raw bars: {len(raw)}); "
                      "the stored file is kept")
            log.warning("Alpaca adjusted %s (%s): %s", symbol, timeframe, reason)
            empty = pd.DataFrame()
            empty.attrs["_flexdata_failed_symbols"] = {str(symbol).upper(): reason}
            return empty
        log.warning("Alpaca adjusted %s (%s) had prices <= 0: dropped impossible factor step(s) at %s",
                    symbol, timeframe, brief(dropped))
        return fixed

    def _collect_barset(self, barset, chunk, timeframe, frames):
        """Extract per-symbol DataFrames from a barset and append to frames list."""
        try:
            bdf = barset.df   # rebuilt from every bar on each access: read it once per batch
        except Exception:
            return
        if bdf is None or bdf.empty:
            return
        if isinstance(bdf.index, pd.MultiIndex) and bdf.index.nlevels >= 2:
            groups = bdf.groupby(level=0, sort=False)
        else:
            groups = [(chunk[0], bdf)]
        for sym, group in groups:
            sub = self._frame_to_df(group, symbol=sym, timeframe=timeframe)
            if not sub.empty:
                frames.append(sub)

    def _barset_to_df(self, barset, *, symbol: str, timeframe: str) -> pd.DataFrame:
        try:
            df = barset.df
        except Exception:
            return pd.DataFrame()
        return self._frame_to_df(df, symbol=symbol, timeframe=timeframe)

    def _frame_to_df(self, df, *, symbol: str, timeframe: str) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.index, pd.MultiIndex) and df.index.nlevels >= 2:
            level0 = df.index.get_level_values(0)
            if symbol in set(level0):
                df = df.xs(symbol, level=0)
            else:
                df = df.reset_index(level=0, drop=True)
        df = df.reset_index()
        if "timestamp" in df.columns:
            time_col = "timestamp"
        elif "time" in df.columns:
            time_col = "time"
        elif "index" in df.columns:
            time_col = "index"
        else:
            return pd.DataFrame()
        df = df.rename(columns={time_col: "time", "trade_count": "cnt"})
        ts_utc = pd.to_datetime(df["time"], utc=True, errors="coerce")
        df = df[ts_utc.notna()].copy()
        if df.empty:
            return pd.DataFrame()
        ts_utc = ts_utc[ts_utc.notna()]
        if _is_intraday(timeframe):
            df["time"] = ts_utc.dt.tz_localize(None)
            df = us_equity_session_bars(df, rth=self.filter_us_regular_hours)
        else:
            df["time"] = ts_utc.dt.tz_localize(None).dt.normalize()
        if df.empty:
            return pd.DataFrame()
        df["symbol"] = symbol
        core = ["time", "symbol", "open", "high", "low", "close", "volume", "vwap", "cnt"]
        extras = [c for c in df.columns if c not in core]
        keep = [c for c in core if c in df.columns] + extras
        return df[keep].sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)

    def snapshot(self, symbols: list[str]) -> pd.DataFrame:
        if not symbols:
            return pd.DataFrame()
        from photondata.sessions import is_us_equity_trading_day

        now_et = pd.Timestamp.now("US/Eastern")
        if not is_us_equity_trading_day(now_et):
            return pd.DataFrame()
        from alpaca.data.requests import StockSnapshotRequest
        try:
            feed = self._feed_enum()
            feed_kwargs = {"feed": feed} if feed is not None else {}
            snapshots, refused = self._ask_without_refused(symbols, lambda names: (
                self._get_data_client().get_stock_snapshot(
                    StockSnapshotRequest(symbol_or_symbols=names, **feed_kwargs))))
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            log.warning("Alpaca snapshot failed: %s", detail)
            empty = pd.DataFrame()
            empty.attrs["_flexdata_snapshot_error"] = detail
            return empty
        if snapshots is None:
            empty = pd.DataFrame()
            empty.attrs["_flexdata_snapshot_error"] = "; ".join(refused.values())
            return empty
        from photondata.sessions import _get_xnys_calendar

        # The daily bar keeps today's date all session even when the feed stopped updating
        # it, so the batch's newest minute bar or trade must also be recent, judged at the
        # close once the session is over. Staleness is judged for the whole response: thin
        # ETFs can go an hour without a print, and their last trade is still today's price.
        session_close = _get_xnys_calendar().closes.get(pd.Timestamp(now_et.date()))
        judged_at = now_et if session_close is None else min(now_et, session_close.tz_convert("US/Eastern"))
        judged_at = judged_at.tz_localize(None)
        candidates = []
        failed_symbols: dict[str, str] = {}
        returned_symbols = {str(sym).upper() for sym in (snapshots or {})}
        for sym in symbols:
            normalized = str(sym).upper()
            if normalized not in returned_symbols:
                failed_symbols[normalized] = (
                    "snapshot response omitted requested symbol"
                )
        for sym, snap in (snapshots or {}).items():
            day = self._obj_get(snap, "daily_bar")
            if day is None:
                failed_symbols[str(sym).upper()] = (
                    "snapshot response missing daily_bar"
                )
                continue
            vendor_time = self._as_timestamp(self._obj_get(day, "timestamp"))
            if vendor_time is None:
                failed_symbols[str(sym).upper()] = "snapshot bar missing vendor timestamp"
                continue
            if vendor_time.tzinfo is None:
                vendor_time = vendor_time.tz_localize("UTC")
            vendor_session = vendor_time.tz_convert("US/Eastern").date()
            expected_session = now_et.date()
            if vendor_session != expected_session:
                failed_symbols[str(sym).upper()] = (
                    f"stale snapshot bar: vendor session {vendor_session}, "
                    f"expected {expected_session}"
                )
                continue
            observed = [
                ts if ts.tzinfo is not None else ts.tz_localize("UTC")
                for ts in (
                    self._as_timestamp(self._obj_get(self._obj_get(snap, "minute_bar"), "timestamp")),
                    self._as_timestamp(self._obj_get(self._obj_get(snap, "latest_trade"), "timestamp")),
                )
                if ts is not None
            ]
            # No minute bar or trade yet but today's daily bar: a thin symbol that has not
            # printed since the open, not a stale feed.
            last_observed = max(observed).tz_convert("US/Eastern").tz_localize(None) if observed else None
            candidates.append((sym, day, last_observed))
        newest = max((seen for _sym, _day, seen in candidates if seen is not None), default=None)
        feed_stale = newest is not None and judged_at - newest > _SNAPSHOT_MAX_AGE
        rows = []
        for sym, day, _seen in candidates:
            if feed_stale:
                failed_symbols[str(sym).upper()] = (
                    f"stale snapshot: newest minute/trade in the response {newest:%Y-%m-%d %H:%M:%S} ET, "
                    f"more than 30 min before {judged_at:%H:%M} ET"
                )
                continue
            rows.append(
                {
                    "symbol": sym,
                    "open": self._obj_get(day, "open"),
                    "high": self._obj_get(day, "high"),
                    "low": self._obj_get(day, "low"),
                    "close": self._obj_get(day, "close"),
                    "volume": self._obj_get(day, "volume"),
                    "vwap": self._obj_get(day, "vwap"),
                    "cnt": self._obj_get(day, "trade_count"),
                }
            )
        if not rows:
            result = pd.DataFrame()
            if failed_symbols:
                result.attrs["_flexdata_failed_symbols"] = failed_symbols
            return result
        df = pd.DataFrame(rows)
        df = df[df["close"].notna() & (df["close"] > 0)]
        if df.empty:
            result = pd.DataFrame()
            if failed_symbols:
                result.attrs["_flexdata_failed_symbols"] = failed_symbols
            return result
        df["time"] = now_et.normalize().tz_localize(None)
        result = df.reset_index(drop=True)
        if failed_symbols:
            result.attrs["_flexdata_failed_symbols"] = failed_symbols
        return result

    def list_symbols(self, market: str = "stocks", type: str = "CS") -> list[dict]:
        if market not in ("stocks", "us_equity", "equities"):
            return []
        try:
            from alpaca.trading.enums import AssetClass, AssetStatus
            from alpaca.trading.requests import GetAssetsRequest
            request = GetAssetsRequest(asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE)
            assets = self._get_trading_client().get_all_assets(request)
            out = []
            for a in assets:
                status_val = self._obj_get(self._obj_get(a, "status"), "value") or self._obj_get(a, "status")
                exch = self._obj_get(self._obj_get(a, "exchange"), "value") or self._obj_get(a, "exchange")
                out.append(
                    {
                        "ticker": self._obj_get(a, "symbol"),
                        "name": self._obj_get(a, "name"),
                        "exchange": exch,
                        "type": type,
                        "active": str(status_val).lower() == "active",
                        "tradable": bool(self._obj_get(a, "tradable")),
                    }
                )
            return [x for x in out if x.get("ticker")]
        except Exception as e:
            log.warning("Alpaca list_symbols failed: %s", e)
            return []

    _TICKER_ACTION_TYPES = (
        "name_change", "stock_merger", "cash_merger", "stock_and_cash_merger", "worthless_removal",
    )

    def fetch_ticker_actions(self, start: str, end: str) -> dict:
        """Return Alpaca corporate actions that change who holds a ticker.

        Keys follow the Alpaca payload (``name_changes``, ``stock_mergers``,
        ``cash_mergers``, ``stock_and_cash_mergers``, ``worthless_removals``).
        Market-wide since 2017 this is about ten paged requests.
        """
        import requests

        headers = {"APCA-API-KEY-ID": self.api_key, "APCA-API-SECRET-KEY": self._secret_key}
        params = {"types": ",".join(self._TICKER_ACTION_TYPES), "start": start, "end": end, "limit": 1000}
        out: dict[str, list] = {}
        for _ in range(1000):
            resp = requests.get(
                "https://data.alpaca.markets/v1/corporate-actions",
                headers=headers, params=params, timeout=60,
            )
            resp.raise_for_status()
            payload = resp.json()
            for kind, rows in (payload.get("corporate_actions") or {}).items():
                out.setdefault(kind, []).extend(rows or [])
            token = payload.get("next_page_token")
            if not token:
                return out
            params["page_token"] = token
        raise RuntimeError("Alpaca corporate actions paging did not finish")

    def download_auction_events_multi(self, *args, **kwargs):
        """Lazy delegation for the opt-in auction path.

        This keeps the default connector import surface unchanged. The auction helper module
        should only be loaded when the feature is explicitly enabled.
        """
        from photondata.connectors.alpaca_auctions import download_auction_events_multi
        return download_auction_events_multi(self, *args, **kwargs)

    def download_primary_auction_daily(self, *args, **kwargs):
        """Lazy delegation for normalized daily primary auction rows."""
        from photondata.connectors.alpaca_auctions import download_primary_auction_daily
        return download_primary_auction_daily(self, *args, **kwargs)
