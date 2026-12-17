"""Volume estimation — estimate full-day volume from partial intraday observations.

Two modes:
  - Linear: simple time-proportional scaling (no extra data needed).
  - Profile: uses a historical intraday volume curve for accuracy.

Provider-agnostic: works on any stored intraday bars regardless of data source.
"""
import numpy as np
import pandas as pd

_OPEN_SECONDS = 9 * 3600 + 30 * 60  # 09:30 ET
_CLOSE_SECONDS = 16 * 3600           # 16:00 ET
_SESSION_SECONDS = _CLOSE_SECONDS - _OPEN_SECONDS  # 6.5 hours


def _time_to_seconds(t) -> float:
    if isinstance(t, pd.Timestamp):
        t = t.time()
    return t.hour * 3600 + t.minute * 60 + t.second


def elapsed_fraction(as_of: pd.Timestamp) -> float:
    """Fraction of US regular session elapsed [0.0, 1.0]."""
    s = _time_to_seconds(as_of)
    if s <= _OPEN_SECONDS:
        return 0.0
    if s >= _CLOSE_SECONDS:
        return 1.0
    return (s - _OPEN_SECONDS) / _SESSION_SECONDS


def estimate_eod_volume(
    partial_volume: float,
    as_of: pd.Timestamp,
    profile: pd.Series = None,
) -> float:
    """Estimate full-day volume from a partial observation.

    Args:
        partial_volume: cumulative volume observed so far today.
        as_of: current timestamp (tz-aware US/Eastern or tz-naive ET assumed).
        profile: optional cumulative-fraction curve from build_volume_profile().
                 If None, falls back to linear time-proportional scaling.
    """
    if pd.isna(partial_volume) or partial_volume <= 0:
        return np.nan
    if profile is not None:
        return _estimate_with_profile(partial_volume, as_of, profile)
    return _estimate_linear(partial_volume, as_of)


def _estimate_linear(partial_volume: float, as_of: pd.Timestamp) -> float:
    frac = elapsed_fraction(as_of)
    return partial_volume / frac if frac > 0 else np.nan


def _estimate_with_profile(
    partial_volume: float, as_of: pd.Timestamp, profile: pd.Series,
) -> float:
    t = as_of.time() if isinstance(as_of, pd.Timestamp) else as_of
    valid = profile.index[profile.index <= t]
    if len(valid) == 0:
        return _estimate_linear(partial_volume, as_of)
    frac = profile.loc[valid[-1]]
    if pd.isna(frac) or frac <= 0:
        return np.nan
    return partial_volume / frac


def build_volume_profile(
    intraday_df: pd.DataFrame,
    lookback_days: int = 20,
    method: str = "median",
) -> pd.Series:
    """Build cumulative intraday volume fraction curve from historical bars.

    Args:
        intraday_df: DataFrame with DatetimeIndex and 'volume' column.
                     May contain multiple symbols (aggregated across symbols).
        lookback_days: number of recent trading days to use.
        method: 'median' or 'mean' aggregation across days.

    Returns:
        Series indexed by datetime.time, values = cumulative fraction [0, 1].
        Last entry should be ~1.0 for a full trading day.
    """
    if intraday_df.empty or "volume" not in intraday_df.columns:
        return pd.Series(dtype=float)
    idx = intraday_df.index
    if isinstance(idx, pd.MultiIndex):
        time_vals = idx.get_level_values("time")
    else:
        time_vals = idx
    vol = intraday_df["volume"].values
    dates = time_vals.date
    tods = time_vals.time
    tmp = pd.DataFrame({"date": dates, "tod": tods, "volume": vol})
    # Sum volume across symbols per (date, tod) bucket
    pivot = tmp.pivot_table(values="volume", index="tod", columns="date", aggfunc="sum")
    recent = sorted(pivot.columns)[-lookback_days:]
    pivot = pivot[recent]
    # Drop days with zero total volume (data gaps, halted tickers)
    daily_totals = pivot.sum()
    pivot = pivot.loc[:, daily_totals > 0]
    if pivot.empty:
        return pd.Series(dtype=float)
    cum = pivot.cumsum()
    cum_frac = cum.div(cum.iloc[-1])
    if method == "median":
        return cum_frac.median(axis=1).rename("volume_fraction")
    return cum_frac.mean(axis=1).rename("volume_fraction")


def estimate_volumes(
    rt_df: pd.DataFrame,
    as_of: pd.Timestamp,
    profile: pd.Series = None,
) -> pd.DataFrame:
    """Estimate EOD volume for all rows in a realtime snapshot DataFrame.
    Modifies the 'volume' column in-place on a copy.
    """
    if "volume" not in rt_df.columns:
        return rt_df
    df = rt_df.copy()
    df["volume"] = df["volume"].apply(
        lambda v: estimate_eod_volume(v, as_of, profile)
    )
    return df
