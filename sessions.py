"""Sessions — futures session definitions and session filtering helpers.

Key invariants / gotchas:
- Session filters operate on **ET time-of-day**, but underlying intraday timestamps are
  treated as **UTC** (tz-naive in parquet; localized during filtering).
- Boundaries follow **bar-start semantics**: RTH is `open_t <= t < close_t`.
"""
from datetime import time
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

ET = ZoneInfo("America/New_York")
_EQ_RTH_OPEN = time(9, 30)
_EQ_RTH_CLOSE = time(16, 0)
_EQ_EXTENDED_OPEN = time(4, 0)
_EQ_EXTENDED_CLOSE = time(20, 0)

FUTURES_SYMBOL_MAP = {
    # Equity Index
    "ES": "ES.n.0", "NQ": "NQ.n.0", "YM": "YM.n.0", "RTY": "RTY.n.0",
    # Energy
    "CL": "CL.n.0", "NG": "NG.n.0", "HO": "HO.n.0", "RB": "RB.n.0",
    # Metals
    "GC": "GC.n.0", "SI": "SI.n.0", "HG": "HG.n.0",
    "PA": "PA.n.0", "PL": "PL.n.0",
    # FX (CME)
    "6E": "6E.n.0", "6J": "6J.n.0", "6B": "6B.n.0", "6C": "6C.n.0",
    "6A": "6A.n.0", "6N": "6N.n.0", "6S": "6S.n.0", "6L": "6L.n.0",
    # Ags
    "ZS": "ZS.n.0", "ZC": "ZC.n.0", "ZW": "ZW.n.0",
    # Livestock
    "LE": "LE.n.0", "HE": "HE.n.0",
    # International
    "NIY": "NIY.n.0", "NKD": "NKD.n.0",
    # Fixed Income (CBOT) — extended
    "ZT": "ZT.n.0", "ZF": "ZF.n.0", "ZN": "ZN.n.0", "ZB": "ZB.n.0",
    "TN": "TN.n.0", "UB": "UB.n.0",
    # Ags — extended
    "ZM": "ZM.n.0", "ZL": "ZL.n.0", "ZO": "ZO.n.0", "ZR": "ZR.n.0",
    "KE": "KE.n.0",
    # Energy — extended
    "BZ": "BZ.n.0",
    # FX — extended
    "6M": "6M.n.0",
    # Livestock — extended
    "GF": "GF.n.0",
    # Interest Rates
    "SR1": "SR1.n.0", "SR3": "SR3.n.0",
}
FUTURES_SYMBOL_REVERSE = {v: k for k, v in FUTURES_SYMBOL_MAP.items()}

FUTURES_MAIN_SESSION_TIMES = {
    # Equity Index (US RTH)
    "ES":  (time( 9, 30), time(16,  0)),
    "NQ":  (time( 9, 30), time(16,  0)),
    "YM":  (time( 9, 30), time(16,  0)),
    "RTY": (time( 9, 30), time(16,  0)),
    # Energy (NYMEX core)
    "CL":  (time( 9,  0), time(14, 30)),
    "NG":  (time( 9,  0), time(14, 30)),
    "HO":  (time( 9,  0), time(14, 30)),
    "RB":  (time( 9,  0), time(14, 30)),
    # Metals (COMEX/NYMEX + London overlap)
    "GC":  (time( 8,  0), time(13, 30)),
    "SI":  (time( 8,  0), time(13, 25)),
    "HG":  (time( 8,  0), time(13,  0)),
    "PA":  (time( 8,  0), time(13,  0)),
    "PL":  (time( 8,  0), time(13,  5)),
    # FX (CME)
    "6E":  (time( 8, 20), time(15,  0)),
    "6J":  (time( 8, 20), time(15,  0)),
    "6B":  (time( 8, 20), time(15,  0)),
    "6C":  (time( 8, 20), time(15,  0)),
    "6A":  (time( 8, 20), time(15,  0)),
    "6N":  (time( 8, 20), time(15,  0)),
    "6S":  (time( 8, 20), time(15,  0)),
    "6L":  (time( 7,  0), time(15,  0)),
    # Ags (CBOT)
    "ZS":  (time( 9, 30), time(14, 20)),
    "ZC":  (time( 9, 30), time(14, 20)),
    "ZW":  (time( 9, 30), time(14, 20)),
    # Livestock (CME)
    "LE":  (time( 9, 30), time(14,  5)),
    "HE":  (time( 9, 30), time(14,  5)),
    # International
    "NIY": (time( 8, 30), time(16,  0)),
    "NKD": (time( 8, 30), time(16,  0)),
    # Fixed Income (CBOT)
    "ZT":  (time( 8, 20), time(15,  0)),
    "ZF":  (time( 8, 20), time(15,  0)),
    "ZN":  (time( 8, 20), time(15,  0)),
    "ZB":  (time( 8, 20), time(15,  0)),
    "TN":  (time( 8, 20), time(15,  0)),
    "UB":  (time( 8, 20), time(15,  0)),
    # Ags — extended
    "ZM":  (time( 9, 30), time(14, 20)),
    "ZL":  (time( 9, 30), time(14, 20)),
    "ZO":  (time( 9, 30), time(14, 20)),
    "ZR":  (time( 9, 30), time(14, 20)),
    "KE":  (time( 9, 30), time(14, 20)),
    # Energy — Brent
    "BZ":  (time( 9,  0), time(14, 30)),
    # FX — MXN
    "6M":  (time( 8, 20), time(15,  0)),
    # Livestock — Feeder Cattle
    "GF":  (time( 9, 30), time(14,  5)),
    # Interest Rates
    "SR1": (time( 8, 20), time(15,  0)),
    "SR3": (time( 8, 20), time(15,  0)),
}

DATABENTO_DATASET = "GLBX.MDP3"
DATABENTO_EQUITIES_DATASET = "XNAS.ITCH"
DATABENTO_EQUITIES_SOURCE = "databento/equities"

_XNYS_CALENDAR = None
_XNYS_SESSIONS = None

def _get_xnys_calendar():
    global _XNYS_CALENDAR
    if _XNYS_CALENDAR is None:
        import exchange_calendars as xcals

        _XNYS_CALENDAR = xcals.get_calendar("XNYS", start="2000-01-01", end="2050-12-31")
    return _XNYS_CALENDAR

def _get_xnys_sessions():
    global _XNYS_SESSIONS
    if _XNYS_SESSIONS is None:
        _XNYS_SESSIONS = set(_get_xnys_calendar().sessions.date)
    return _XNYS_SESSIONS

def is_us_equity_trading_day(dt=None) -> bool:
    """Check if a date is an XNYS exchange session."""
    if dt is None:
        dt = pd.Timestamp.now("US/Eastern")
    dt = pd.Timestamp(dt)
    if dt.tzinfo is not None:
        dt = dt.tz_convert(ET)
    return dt.date() in _get_xnys_sessions()


def last_closed_us_equity_session(now=None) -> pd.Timestamp:
    """Return the date of the latest XNYS session that had closed at ``now``.

    A daily bar dated after it is still forming. ``now`` defaults to the current
    time; a naive ``now`` is New York time. Closes come from the XNYS calendar,
    so early-close days end at 13:00. Returns a tz-naive midnight Timestamp.

    Only the precomputed ``closes`` are read: exchange-calendars 4.11 under pandas 3 rejects every date passed to a calendar method.
    """
    now = pd.Timestamp.now(ET) if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize(ET)
    closes = _get_xnys_calendar().closes
    return pd.Timestamp(closes.index[closes.searchsorted(now, side="right") - 1])


def last_us_equity_sessions(day, count: int) -> pd.DatetimeIndex:
    """The ``count`` XNYS sessions up to and including ``day``."""
    sessions = _get_xnys_calendar().closes.index
    return sessions[:sessions.searchsorted(pd.Timestamp(day), side="right")][-count:]


def resolve_db_symbol(ticker: str) -> str:
    """'ES' → 'ES.n.0' for Databento API."""
    return FUTURES_SYMBOL_MAP.get(ticker.upper(), f"{ticker.upper()}.n.0")


def root_from_db_symbol(db_symbol: str) -> str:
    """'ES.n.0' → 'ES' for display."""
    if db_symbol in FUTURES_SYMBOL_REVERSE:
        return FUTURES_SYMBOL_REVERSE[db_symbol]
    return db_symbol.split(".")[0].upper()


def filter_session(df: pd.DataFrame, ticker: str,
                   session: str = "rth") -> pd.DataFrame:
    """Filter 1m bars by session type. Expects 'time' column or index in UTC."""
    if session == "full":
        return df
    times = _get_session_times(ticker)
    if times is None:
        return df
    open_t, close_t = times
    local = _to_et_time(df)
    if session == "rth":
        mask = (local >= open_t) & (local < close_t)
    elif session == "eth":
        mask = (local < open_t) | (local >= close_t)
    else:
        raise ValueError(f"Unknown session type: {session!r}. Use 'rth', 'full', or 'eth'.")
    return df[mask]


def et_to_trade_date(et_times: pd.DatetimeIndex, ticker: str,
                     sessions=None) -> pd.DatetimeIndex:
    """Map ET datetimes to RTH trade dates.
    Bars at or after RTH close → next business day.
    Bars before RTH close → same calendar day.
    Unknown products → calendar date (no shift).
    With ``sessions`` (sorted dates that have a daily bar), each date steps forward
    to the first session on or after it, so holidays land on the next open session.
    """
    et_wall = et_times.tz_localize(None) if et_times.tz is not None else et_times
    times = FUTURES_MAIN_SESSION_TIMES.get(ticker.upper())
    dates = et_wall.normalize()
    if times is not None:
        close_t = times[1]
        after_close = (et_wall - dates) >= pd.Timedelta(hours=close_t.hour, minutes=close_t.minute)
        dates = dates.where(~after_close, dates + pd.offsets.BDay(1))
    if sessions is not None and len(sessions):
        sessions = pd.DatetimeIndex(sessions)
        pos = sessions.searchsorted(dates)
        known = pos < len(sessions)
        dates = dates.where(~known, sessions[np.minimum(pos, len(sessions) - 1)])
    return dates


def filter_equities_session_utc(df: pd.DataFrame, session: str = "rth") -> pd.DataFrame:
    """Filter US equities intraday bars by session, assuming `time` index/column is UTC.

    - `session="full"`: return all bars
    - `session="rth"`: 09:30 <= t < 16:00 ET
    - `session="eth"`: complement of RTH
    - `session="extended"`: 04:00 <= t < 20:00 ET (what the store keeps for US-equity intraday)
    """
    if session == "full" or df.empty:
        return df
    if session not in {"rth", "eth", "extended"}:
        raise ValueError(f"Unknown session type: {session!r}. Use 'rth', 'full', 'eth' or 'extended'.")
    if isinstance(df.index, pd.MultiIndex):
        ts = pd.DatetimeIndex(pd.to_datetime(df.index.get_level_values("time")))
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = pd.DatetimeIndex(pd.to_datetime(df.index))
    elif "time" in df.columns:
        ts = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    else:
        raise ValueError("DataFrame must have a DatetimeIndex/MultiIndex or 'time' column")
    utc_ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    t_et = utc_ts.tz_convert(ET).time
    if session == "rth":
        mask = (t_et >= _EQ_RTH_OPEN) & (t_et < _EQ_RTH_CLOSE)
    elif session == "extended":
        mask = (t_et >= _EQ_EXTENDED_OPEN) & (t_et < _EQ_EXTENDED_CLOSE)
    else:
        mask = (t_et < _EQ_RTH_OPEN) | (t_et >= _EQ_RTH_CLOSE)
    return df[mask]


def _get_session_times(ticker: str):
    """Return (open_time, close_time) for a ticker, or None if unknown."""
    from photondata.utils import log
    times = FUTURES_MAIN_SESSION_TIMES.get(ticker.upper())
    if times is None:
        log.warning("No session times defined for %s; returning all bars", ticker)
    return times


def _to_et_time(df: pd.DataFrame):
    """Extract time-of-day in ET from a DataFrame's time index or column."""
    if isinstance(df.index, pd.DatetimeIndex):
        ts = df.index
    elif "time" in df.columns:
        ts = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    else:
        raise ValueError("DataFrame must have a DatetimeIndex or 'time' column")
    utc_ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    return utc_ts.tz_convert(ET).time
