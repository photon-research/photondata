"""Adjusted bars never go to or below zero (2026-12-19).

Alpaca's adjusted bars back-adjust each corporate action by a factor. For a spin-off the factor is
1 - (value handed out per share) / (price before), and Alpaca has priced some hand-outs in the wrong unit:
International Paper's DS Smith spin-off (0.36 ADS per share, distributed 2026-12-07) came out as a factor of
about -1.31, so every adjusted IP price before 2026-12-07 turned negative (JTAI and LDTC carry the same kind of
step). A factor at or below zero cannot be real: no hand-out is worth the whole share.

``drop_impossible_steps`` keeps every real step (splits, dividends, sane spin-offs) and replaces each
impossible one with 1, so the history before it is no longer adjusted for that one action. The step between two
sessions is read from the adjusted/raw close ratio of the same provider.

``correct_known_steps`` mends the steps that are possible but wrong: a split or spin-off Alpaca lacks or has in
the wrong size (IGSB's 2:1 of 2018-08-08 read as -50%). They are listed by hand in ``data/alpaca_corrections.json``:
``given`` is Alpaca's step (adjusted/raw before the day over after it), ``right`` the true one, ``volume`` the
multiplier of the older volume. An entry needs two other sources and a sane move on the day.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from photondata.storage import _file_lock, atomic_replace
from photondata.utils import is_daily_timeframe

PRICE_COLUMNS = ("open", "high", "low", "close", "vwap")


def brief(dates: list) -> str:
    """'a, b' or 'a .. z (n steps)': a run of zero prices drops one step per session."""
    return ", ".join(dates) if len(dates) <= 3 else f"{dates[0]} .. {dates[-1]} ({len(dates)} steps)"


def has_nonpositive(df: pd.DataFrame) -> bool:
    cols = [c for c in ("open", "high", "low", "close") if c in df.columns]
    return bool(cols) and bool((df[cols] <= 0).any().any())


def drop_impossible_steps(adjusted: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Return (adjusted with impossible factor steps set to 1, dates whose step was dropped).

    Both frames have ``time`` and ``close``; the step at a date is the factor between it and the next date
    both frames share. Rows without a raw bar take the multiplier of the next shared date.
    """
    if adjusted.empty or raw.empty:
        return adjusted, []
    adj = adjusted.sort_values("time").reset_index(drop=True)
    r = raw.drop_duplicates("time", keep="last").set_index("time")["close"]
    ratio = (adj.set_index("time")["close"] / r).dropna()
    ratio = ratio[np.isfinite(ratio)]
    if ratio.empty:
        return adj, []
    vals = ratio.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = vals[:-1] / vals[1:]
    # Two ratios of the same sign give a real step (a dividend inside a negative run is kept); a sign change
    # or a zero ratio (a factor so small the price rounds to 0.00) is the impossible step.
    bad = ~(np.isfinite(steps) & (steps > 0))
    if not bad.any() and vals[-1] > 0:
        return adj, []
    if vals[-1] <= 0:
        # The window ends inside the impossible run: a later real step (a split) is not in it, so the right
        # factor is unknown. Leave the bars as they are; the caller refuses them.
        return adj, []
    steps = np.where(bad, 1.0, steps)
    new = np.empty_like(vals)
    new[-1] = vals[-1]
    for i in range(len(vals) - 2, -1, -1):
        new[i] = new[i + 1] * steps[i]
    # Shared dates are rebuilt as raw x the kept factor (a price rounded to 0.00 cannot be scaled back up);
    # adjusted rows without a raw bar are scaled like the next shared date.
    rawi = raw.drop_duplicates("time", keep="last").set_index("time").reindex(ratio.index)
    out = adj.set_index("time")
    out = out.astype({c: float for c in PRICE_COLUMNS if c in out.columns})
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = pd.Series(np.where(vals != 0, new / vals, np.nan), index=ratio.index)
    m = mult.reindex(out.index).bfill().ffill().to_numpy()
    shared = out.index.isin(ratio.index)
    for col in PRICE_COLUMNS:
        if col not in out.columns:
            continue
        col_out = out[col].to_numpy(dtype=float) * m
        if col in rawi.columns:
            col_out[shared] = (rawi[col].to_numpy(dtype=float) * new)[ratio.index.get_indexer(out.index[shared])]
        out[col] = col_out
    out = out.reset_index()[adj.columns]
    return out, [str(pd.Timestamp(t).date()) for t in ratio.index[:-1][bad]]


@lru_cache(maxsize=1)
def known_corrections() -> dict:
    return json.loads((Path(__file__).with_name("data") / "alpaca_corrections.json").read_text(encoding="utf-8"))


def _correct(bars: pd.DataFrame, entry: dict, timeframe: str) -> pd.DataFrame:
    day = pd.Timestamp(entry["date"])
    if not is_daily_timeframe(timeframe):    # intraday times are UTC, the new basis starts at midnight New York
        day = day.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    older = bars["time"] < day
    scales = dict.fromkeys(PRICE_COLUMNS, entry["right"] / entry["given"]) | {"volume": entry["volume"]}
    return bars.assign(**{c: bars[c].where(~older, bars[c] * k) for c, k in scales.items() if c in bars and k != 1})


def correct_known_steps(bars: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
    """Alpaca's adjusted bars with the reviewed corrections. Goes by the date alone, so any window agrees.

    Weekly and monthly bars stay as they are: the one that holds the day mixes both bases."""
    if timeframe.lower().endswith(("w", "mo")):
        return bars
    for entry in known_corrections().get(str(symbol).upper(), ()) if not bars.empty else ():
        bars = _correct(bars, entry, timeframe)
    return bars


def _correct_stored(adjusted_path: Path, raw_path: Path, entries: list) -> dict:
    """Apply the corrections a stored daily file still lacks; name a step that is neither Alpaca's old one nor right."""
    table = pq.read_table(adjusted_path)
    bars, done = table.to_pandas(), []
    if not raw_path.exists():
        return {"file": adjusted_path.name, "error": "no raw file: corrections cannot be checked"}
    raw = pd.read_parquet(raw_path, columns=["time", "close"]).set_index("time")["close"]
    for entry in entries:
        factor = (bars.set_index("time")["close"] / raw).dropna()
        older, newer = factor[:pd.Timestamp(entry["date"]) - pd.Timedelta(days=1)], factor[entry["date"]:]
        if older.empty:
            continue
        if newer.empty:
            return {"file": adjusted_path.name, "error": f"stored bars end before {entry['date']}: cannot be checked, "
                    "download the history again"}
        step = older.iloc[-1] / newer.iloc[0]
        if abs(step / entry["right"] - 1) < 0.01:
            continue
        if abs(step / entry["given"] - 1) >= 0.01:
            return {"file": adjusted_path.name, "error": f"{entry['date']}: stored step {step:.4f}, right is "
                    f"{entry['right']}, Alpaca's was {entry['given']}: check data/alpaca_corrections.json"}
        bars = _correct(bars, entry, "1d")
        done.append(entry["date"])
    if not done:
        return {}
    _write_back(adjusted_path, table, bars)
    return {"file": adjusted_path.name, "rows": table.num_rows, "corrected": done}


def repair_file(adjusted_path, raw_path) -> dict:
    """Repair one stored adjusted file in place (atomic, read back) from its raw sibling."""
    adjusted_path = Path(adjusted_path)
    table = pq.read_table(adjusted_path)
    before = table.to_pandas()
    raw = pd.read_parquet(raw_path)
    fixed, dropped = drop_impossible_steps(before, raw)
    if has_nonpositive(fixed):
        raise ValueError(f"{adjusted_path}: prices still <= 0 after dropping steps {dropped}")
    _write_back(adjusted_path, table, fixed)
    return {"file": adjusted_path.name, "rows": table.num_rows, "steps_dropped": brief(dropped)}


def _write_back(adjusted_path: Path, table: pa.Table, fixed: pd.DataFrame) -> None:
    out = pa.Table.from_pandas(fixed, schema=table.schema, preserve_index=False)
    with atomic_replace(adjusted_path) as tmp:
        pq.write_table(out, tmp)
        staged = pq.read_table(tmp)
        if staged.num_rows != table.num_rows or not staged.schema.equals(table.schema):
            raise ValueError(f"{adjusted_path}: staged file does not read back")


def repair_store(root, source: str = "alpaca") -> list:
    """Repair every daily adjusted file of ``source`` under ``root`` that has a price <= 0, and apply the reviewed
    corrections to stored Alpaca files that lack them. A second run changes nothing."""
    source_dir = Path(root) / source
    base = source_dir / "bars" / "1d"
    out = []
    for path in sorted((base / "adjusted").glob("*.parquet")):
        raw = base / "raw" / path.name
        entries = known_corrections().get(path.stem, []) if source == "alpaca" else []
        if entries:
            with _file_lock(source_dir, path):
                if row := _correct_stored(path, raw, entries):
                    out.append(row)
        cols = [c for c in ("open", "high", "low", "close") if c in pq.read_schema(path).names]
        if not has_nonpositive(pd.read_parquet(path, columns=cols)):
            continue
        if not raw.exists():
            out.append({"file": path.name, "error": "no raw file"})
            continue
        with _file_lock(source_dir, path):    # the same lock a sync holds across its read-merge-write
            out.append(repair_file(path, raw))
    return out
