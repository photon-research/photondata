"""Second-source check for refreshed adjusted daily bars (2026-12-22).

Alpaca can lack a payout, or carry only part of it, and it can drop a payout it had before (SPXL 9.986 on
2026-12-10). So a refreshed history replaces the stored one only when every PAST ex-date step on which the two differ
agrees with Yahoo. The newest step (today's ex-date) is taken from the provider: before the open no second source
has it yet.

A "factor" is adjusted close / raw close; the "step" at a session is the factor of the session before over its own
(0.98 = a 2% payout on that ex-date). ``old``, ``new`` and ``raw`` are close series on the session date.
"""
import pandas as pd

TOLERANCE = 0.002


def _tolerance(*prices) -> pd.Series:
    """0.2% plus the cent rounding of the closes that make up a step."""
    low = pd.concat(prices, axis=1).min(axis=1)
    return TOLERANCE + 0.011 / pd.concat([low, low.shift(1)], axis=1).min(axis=1)


def _step(factor: pd.Series) -> pd.Series:
    return factor.shift(1) / factor


def closes(df: pd.DataFrame) -> pd.Series:
    times = pd.to_datetime(df["time"] if "time" in df.columns else df.index)
    out = pd.Series(df["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(times).normalize())
    return out[~out.index.duplicated(keep="last")].sort_index()


def compare(old: pd.Series, new: pd.Series, raw: pd.Series) -> tuple[pd.DatetimeIndex, float | None]:
    """Return (past ex-dates whose step differs between stored and fresh, newest shift).

    The newest shift is the factor that today's ex-date puts on all stored bars before the last shared one. It is
    None when it cannot be told from the bars; then nothing but a full replacement is possible.
    """
    j = pd.concat([old, new, raw], axis=1, keys=["old", "new", "raw"], join="inner").dropna()
    j = j[(j > 0).all(axis=1)]
    if len(j) < 3:
        return pd.DatetimeIndex([]), None
    ratio, tol = j.new / j.old, _tolerance(j.new, j.old)
    differs = (_step(ratio) - 1).abs() > tol
    today, before = j.new.iloc[-1] / j.raw.iloc[-1], ratio.iloc[-2]
    # Older bars moved by exactly today's step, or not at all. A last stored bar that was appended with today's
    # factor already in it (the missed-dividend fault) is then no ex-date.
    if min(abs(before / today - 1), abs(before - 1)) <= tol.iloc[-1]:
        differs.iloc[-1] = False
        return j.index[differs], float(before)
    return j.index[differs], None


def disagreements(dates, factor: pd.Series, second: pd.Series, price: pd.Series) -> dict:
    """{date: (own step, second source's step)} for the dates on which the two do not agree."""
    f, s = _step(factor), _step(second.reindex(factor.index))
    tol = _tolerance(price.reindex(factor.index))
    return {d: (f[d], s[d]) for d in dates if not abs(f[d] / s[d] - 1) <= tol[d]}


def describe(wrong: dict, own: str) -> str:
    def pct(step):
        return "no bar" if pd.isna(step) else f"{1 - step:.2%}"
    return ", ".join(f"{d.date()} {own} {pct(a)} Yahoo {pct(b)}" for d, (a, b) in wrong.items())


def outside_range(bar: pd.Series, reference: pd.DataFrame) -> str:
    """Names the high or low of a stored raw bar that is more than 3% outside the second source's bar."""
    day = pd.Timestamp(bar["time"]).normalize()
    if day not in reference.index:
        return ""
    other, room = reference.loc[day], 0.03 + 0.011 / float(bar["close"])
    out = []
    if bar["high"] > other["high"] * (1 + room):
        out.append(f"high {bar['high']:g} Yahoo {other['high']:.4g}")
    if bar["low"] < other["low"] * (1 - room):
        out.append(f"low {bar['low']:g} Yahoo {other['low']:.4g}")
    return f"{day.date()} {', '.join(out)}" if out else ""


def shifted(stored: pd.DataFrame, fresh: pd.DataFrame, shift: float) -> pd.DataFrame:
    """The stored history with only today's step applied; the last shared bar and later ones are the fresh ones."""
    last = min(stored["time"].max(), fresh["time"].max())
    out = stored[stored["time"] < last].copy()
    cols = [c for c in ("open", "high", "low", "close", "vwap") if c in out.columns]
    out[cols] = out[cols].astype(float) * shift
    return pd.concat([out, fresh.loc[fresh["time"] >= last, [c for c in fresh.columns if c in stored.columns]]],
                     ignore_index=True)
