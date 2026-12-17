"""BaseConnector — interface that all data source connectors must implement."""
from abc import ABC, abstractmethod
import re
import pandas as pd


def us_equity_session_bars(df: pd.DataFrame, rth: bool = False) -> pd.DataFrame:
    """Keep US-equity intraday bars inside 09:30-16:00 (rth) or 04:00-20:00 New York.

    `time` holds tz-naive UTC. Vendors also send the overnight session (2026-12-07); the
    store keeps the extended session, so a fetch of only overnight bars is a fetch of none.
    """
    from photondata.sessions import filter_equities_session_utc
    return filter_equities_session_utc(df, session="rth" if rth else "extended")


def is_date_only_bound(value) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value).strip()))


def exclusive_provider_end(value) -> str:
    """Translate FlexData's end bound for providers with exclusive ends."""
    if is_date_only_bound(value):
        return (pd.Timestamp(value) + pd.Timedelta(days=1)).date().isoformat()
    return pd.Timestamp(value).isoformat()


def equity_timestamp_bound_utc(value) -> pd.Timestamp:
    """Interpret naive US-equity timestamps as New York time, return UTC."""
    bound = pd.Timestamp(value)
    if bound.tzinfo is None:
        bound = bound.tz_localize("America/New_York")
    return bound.tz_convert("UTC")


def equity_timestamp_bound_local(value) -> pd.Timestamp:
    """Return a US-equity bound as New York wall time without a timezone."""
    bound = pd.Timestamp(value)
    if bound.tzinfo is None:
        bound = bound.tz_localize("America/New_York")
    else:
        bound = bound.tz_convert("America/New_York")
    return bound.tz_localize(None)


def equity_session_date(value):
    """Return the New York session date represented by an equity bound."""
    bound = pd.Timestamp(value)
    if bound.tzinfo is None:
        bound = bound.tz_localize("America/New_York")
    else:
        bound = bound.tz_convert("America/New_York")
    return bound.date()


class BaseConnector(ABC):
    @abstractmethod
    def download_bars(self, symbol: str, timeframe: str,
                      start: str, end: str, adjusted: bool) -> pd.DataFrame:
        """Download OHLCV bars for a single symbol.
        Bounds use FlexData semantics: start is inclusive; a timestamp end is
        exclusive; a date-only end includes that date. Connectors translate
        these bounds to each provider's native range convention.
        Must return a DataFrame with columns:
            time, symbol, open, high, low, close, volume
        Optional columns: vwap, cnt
        `time` should be a datetime column (not index). Sorted ascending.
        Returns empty DataFrame on failure (logged internally).
        """
        ...

    @abstractmethod
    def list_symbols(self, market: str = "stocks",
                     type: str = "CS") -> list[dict]:
        """Return list of dicts with at least 'ticker' key.
        Other useful keys: name, market, type, primary_exchange, active.
        """
        ...
