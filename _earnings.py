"""US earnings dates from Yahoo Finance (yfinance), one parquet per symbol.

``<root>/yahoo/earnings/<SYMBOL>.parquet`` holds one row per announcement:
``report_date`` (the New York calendar day), ``time`` (the announcement instant in UTC as Yahoo
gives it), ``before_after_market`` ("BeforeMarket" before 09:30 New York, "AfterMarket" from
16:00, empty inside the session or at 00:00, Yahoo's unknown time: never guessed), ``eps_estimate``, ``eps_actual`` and
``surprise_pct``. ``state.json`` beside the files keeps each symbol's ``last_fetched`` day and
its last error.

A fetch is the truth over the days it covers: rows from its first day on are replaced (so a moved
date leaves no ghost), older stored rows stay. A failed or empty fetch changes nothing, so the last
good copy is always what a reader gets. A row still pending (no reported EPS) dated on or after the
last good fetch is dropped by the next good fetch even when that fetch starts later (a new listing that
Yahoo knows only one date for), so a postponed date never stays. A symbol is asked again after 7 days, or every day while
one of its dates is within 3 days back or 14 days ahead.
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from photondata.storage import PARQUET_COMPRESSION, _file_lock, atomic_replace


INDEX = "GSPC.INDX"            # default symbols: the S&P 500 members on the stored index events
FIRST_LIMIT, LIMIT = 100, 12   # quarters asked on a symbol's first fetch, and afterwards
REFETCH_DAYS = 7
NEAR_BACK, NEAR_AHEAD = 3, 14
COLUMNS = ["report_date", "time", "before_after_market", "eps_estimate", "eps_actual", "surprise_pct"]


def _dir(db) -> Path:
    return Path(db.path) / "yahoo" / "earnings"


def _day(value) -> pd.Timestamp:
    """A day argument as a New York calendar day (an aware instant is read in New York)."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    return stamp.normalize()


def _yfinance_fetch(symbol: str, limit: int) -> pd.DataFrame:
    import yfinance
    major = int(str(yfinance.__version__).split(".")[0])
    if major < 1:
        # 0.2.x reads a Yahoo page whose earnings list stopped moving in mid-2025.
        raise RuntimeError(f"yfinance {yfinance.__version__} returns stale earnings dates; need 1.x")
    return yfinance.Ticker(symbol).get_earnings_dates(limit=limit)


def _side(local: pd.DatetimeIndex) -> list[str]:
    minutes = local.hour * 60 + local.minute
    # 00:00 is how Yahoo writes an unknown time: no side, never a guessed BeforeMarket.
    return ["" if m == 0 else "BeforeMarket" if m < 570 else "AfterMarket" if m >= 960 else ""
            for m in minutes]


def _rows(raw) -> pd.DataFrame:
    if raw is None or len(raw) == 0 or pd.isna(raw.index).all():
        return pd.DataFrame(columns=COLUMNS)
    raw = raw[pd.notna(raw.index)]  # a row without a date says nothing and must not replace history
    local = pd.DatetimeIndex(raw.index)
    local = (local.tz_localize("America/New_York") if local.tz is None
             else local.tz_convert("America/New_York"))
    out = pd.DataFrame({
        "report_date": local.tz_localize(None).normalize(),
        "time": local.tz_convert("UTC"),
        "before_after_market": _side(local),
        "eps_estimate": pd.to_numeric(raw.get("EPS Estimate"), errors="coerce").to_numpy(),
        "eps_actual": pd.to_numeric(raw.get("Reported EPS"), errors="coerce").to_numpy(),
        "surprise_pct": pd.to_numeric(raw.get("Surprise(%)"), errors="coerce").to_numpy(),
    })
    return out.drop_duplicates("report_date", keep="first").sort_values("report_date")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLUMNS)


def _write(path: Path, frame: pd.DataFrame) -> None:
    table = pa.Table.from_pandas(frame[COLUMNS].reset_index(drop=True), preserve_index=False)
    with atomic_replace(path) as tmp:
        pq.write_table(table, tmp, compression=PARQUET_COMPRESSION)


def _due(stored: pd.DataFrame, last: str | None, today: pd.Timestamp) -> bool:
    if last is None or pd.Timestamp(last) <= today - pd.Timedelta(days=REFETCH_DAYS):
        return True
    days = pd.to_datetime(stored["report_date"])
    return bool(((days >= today - pd.Timedelta(days=NEAR_BACK))
                 & (days <= today + pd.Timedelta(days=NEAR_AHEAD))).any())


def update_earnings(db, symbols=None, *, today=None, fetch=None) -> dict:
    """Fetch the due symbols (default: today's S&P 500 members) and store what changed."""
    today = _day(today if today is not None else pd.Timestamp.now("UTC"))
    if symbols is None:
        symbols = db.index_members(INDEX, as_of=today, offline=True)
    fetch = fetch or _yfinance_fetch
    folder = _dir(db)
    state_path = folder / "state.json"
    out = {"asked": 0, "stored": 0, "not_due": 0, "failed": {}}
    with _file_lock(folder.parent, state_path):
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        for symbol in dict.fromkeys(symbols):
            path = folder / f"{symbol}.parquet"
            stored = _read(path)
            entry = state.get(symbol, {})
            if not _due(stored, entry.get("last_fetched"), today):
                out["not_due"] += 1
                continue
            out["asked"] += 1
            try:
                new = _rows(fetch(symbol.replace(".", "-"),
                                  LIMIT if entry.get("last_fetched") else FIRST_LIMIT))
            except Exception as exc:  # one symbol's failure is named, never the night's end
                new, error = None, f"{type(exc).__name__}: {exc}"[:200]
            else:
                error = None if len(new) else "no earnings dates returned"
            if error:
                out["failed"][symbol] = error
                state[symbol] = {**entry, "last_error": error}
                continue
            # Older rows stay, except a pending one dated on or after the last good fetch: the new
            # fetch is the truth about what is still to come, so a postponed date leaves no ghost.
            days = pd.to_datetime(stored["report_date"])
            last = entry.get("last_fetched")
            superseded = stored["eps_actual"].isna() & (days >= pd.Timestamp(last or pd.Timestamp.max))
            kept = stored[(days < new["report_date"].min()) & ~superseded]
            frame = pd.concat([kept, new], ignore_index=True) if len(kept) else new
            _write(path, frame)
            out["stored"] += 1
            state[symbol] = {"last_fetched": str(today.date())}
        with atomic_replace(state_path) as tmp:
            tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
    return out


def earnings(db, symbols=None, *, start=None, end=None) -> pd.DataFrame:
    """Stored earnings rows with a ``symbol`` column, by report day then symbol."""
    folder = _dir(db)
    paths = ([folder / f"{s}.parquet" for s in symbols] if symbols is not None
             else sorted(folder.glob("*.parquet")))
    frames = [_read(p).assign(symbol=p.stem) for p in paths if p.exists()]
    if not frames:
        return pd.DataFrame(columns=["symbol", *COLUMNS])
    out = pd.concat(frames, ignore_index=True)[["symbol", *COLUMNS]]
    out["report_date"] = pd.to_datetime(out["report_date"])
    if start is not None:
        out = out[out["report_date"] >= _day(start)]
    if end is not None:
        out = out[out["report_date"] <= _day(end)]
    return out.sort_values(["report_date", "symbol"], kind="stable").reset_index(drop=True)
