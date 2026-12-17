"""Pure helpers — date parsing, symbol normalization, validation, logging.

Timeframe conventions
---------------------
Timeframes are short strings: "1m", "5m", "15m", "1h", "2h", "1d", "1w", "1mo".
- Intraday: ends with "m" (minutes) or "h" (hours), prefix is a positive integer.
- Daily/weekly/monthly: detected via `is_daily_timeframe`.
- `_tf_to_minutes` converts intraday TF → integer minutes; returns None for daily/unknown.
- `find_best_source_tf` picks the coarsest stored TF that evenly divides a requested TF,
  used by auto-aggregate to minimise source data read.
"""
import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Optional, Union
import pandas as pd

log = logging.getLogger("flexdata")

DateLike = Union[str, pd.Timestamp, date, datetime, None]

# Symbols with filesystem-unsafe chars: BRK/A → BRK_A, BRK.B stays BRK.B (dots are fine)
_SANITIZE_MAP = {"/": "_", "\\": "_", ":": "_", "*": "_", "?": "_", '"': "_", "<": "_", ">": "_", "|": "_"}
_DAILY_SUFFIXES = ("d", "w", "mo")
_SYNC_CONFLICT_RE = re.compile(
    r"\.sync-conflict-\d{8}-\d{6}-.+$",
    re.IGNORECASE,
)


def parse_date(x: DateLike) -> Optional[pd.Timestamp]:
    if x is None:
        return None
    if isinstance(x, pd.Timestamp):
        return x
    return pd.Timestamp(x)


def normalize_symbols(x: Union[str, list[str]]) -> list[str]:
    if isinstance(x, str):
        x = [x]
    return list(dict.fromkeys(s.upper().strip() for s in x))  # deduplicate, preserve order


def sanitize_symbol(s: str) -> str:
    for old, new in _SANITIZE_MAP.items():
        s = s.replace(old, new)
    return s


def unsanitize_symbol(s: str) -> str:
    """Return stored symbol token as-is (sanitization is lossy)."""
    return s


def symbol_from_path(path) -> str:
    """Extract symbol from parquet filename: .../AAPL.parquet → AAPL"""
    return unsanitize_symbol(Path(path).stem)


def is_sync_conflict_artifact(value) -> bool:
    """Return whether a filename/symbol has the timestamped conflict suffix."""
    name = Path(value).name
    if name.endswith(".parquet"):
        name = name[:-len(".parquet")]
    return _SYNC_CONFLICT_RE.search(name) is not None


def exclude_sync_conflict_artifacts(values, *, context: str):
    """Filter recognized conflict names and emit one bounded warning summary."""
    included, excluded = [], []
    for value in values:
        (excluded if is_sync_conflict_artifact(value) else included).append(value)
    if excluded:
        sample = [Path(value).name for value in excluded[:3]]
        log.warning(
            "Ignoring %d timestamped sync-conflict artifact(s) in %s; sample=%s",
            len(excluded), context, sample,
        )
    return included


def is_daily_timeframe(tf: str) -> bool:
    tf_lower = tf.lower()
    return any(tf_lower.endswith(s) for s in _DAILY_SUFFIXES)


def us_market_is_open() -> bool:
    """True if current time is within US regular trading hours (9:30-16:00 ET, weekdays)."""
    now_et = pd.Timestamp.now("US/Eastern")
    if now_et.weekday() >= 5:
        return False
    t = now_et.time()
    from datetime import time as _time
    return _time(9, 30) <= t < _time(16, 0)


def us_trading_day_today() -> bool:
    """True if today is a weekday (simple check; doesn't know about holidays)."""
    return pd.Timestamp.now("US/Eastern").weekday() < 5


EXPECTED_BAR_COLS = {"open", "high", "low", "close", "volume"}


def _tf_to_minutes(tf: str) -> Optional[int]:
    """Convert intraday timeframe string to integer minutes.

    Returns None for daily/weekly/monthly or unrecognised formats.
    '1m'→1, '15m'→15, '1h'→60, '2h'→120, '1d'→None.
    """
    tf = tf.lower().strip()
    if is_daily_timeframe(tf):
        return None
    if tf.endswith("h") and tf[:-1].isdigit():
        return int(tf[:-1]) * 60
    if tf.endswith("m") and tf[:-1].isdigit():
        return int(tf[:-1])
    return None


def _tf_to_pd_freq(tf: str) -> str:
    """Convert intraday timeframe string to pandas frequency alias.

    '15m'→'15min', '1h'→'1h'. Raises ValueError for daily or unrecognised.
    Not used by the internal auto-aggregate algorithm (which uses vectorised
    bucket keys), but provided as a convenience for callers wanting pd.resample.
    """
    tf = tf.lower().strip()
    if tf.endswith("h") and tf[:-1].isdigit():
        return f"{tf[:-1]}h"
    if tf.endswith("m") and tf[:-1].isdigit():
        return f"{tf[:-1]}min"
    raise ValueError(f"Cannot convert timeframe to pandas freq: {tf!r}")


def find_best_source_tf(requested_tf: str, available_tfs: Iterable[str]) -> Optional[str]:
    """Return the coarsest stored TF that evenly divides into requested_tf (in minutes).

    Picks the coarsest (largest) qualifying divisor to minimise source data read.
    Returns None if no suitable TF exists: non-divisible, nothing finer stored, or
    requested_tf is daily.

    Example: requested_tf='15m', available_tfs=['1m','5m'] → '5m' (3× fewer bars than 1m).
    """
    req_mins = _tf_to_minutes(requested_tf)
    if req_mins is None:
        return None
    candidates: list[tuple[int, str]] = []
    for tf in available_tfs:
        m = _tf_to_minutes(tf)
        if m is not None and 0 < m < req_mins and req_mins % m == 0:
            candidates.append((m, tf))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])[1]


def validate_bars(df: pd.DataFrame) -> list[str]:
    """Return list of warning strings about data quality issues. Does not raise."""
    warnings = []
    if df.empty:
        return warnings
    missing = EXPECTED_BAR_COLS - set(df.columns)
    if missing:
        warnings.append(f"Missing expected columns: {missing}")
        return warnings
    if (df["close"] < 0).any():
        n = (df["close"] < 0).sum()
        warnings.append(f"{n} rows with negative close price")
    if (df["volume"] < 0).any():
        n = (df["volume"] < 0).sum()
        warnings.append(f"{n} rows with negative volume")
    mask_hl = df["high"] < df["low"]
    if mask_hl.any():
        warnings.append(f"{mask_hl.sum()} rows where high < low")
    if "time" in df.columns:
        t = pd.to_datetime(df["time"])
        if getattr(t.dtype, "tz", None) is not None:
            t = t.dt.tz_convert("UTC").dt.tz_localize(None)
        future = t > pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta("2D")
        if future.any():
            warnings.append(f"{future.sum()} rows with future dates")
    return warnings
