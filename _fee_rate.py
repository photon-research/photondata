"""IBKR daily borrow-fee history (TWS API ``FEE_RATE``) and a backtest reader.

History comes from one TWS API request per conid (back to 2013-11-18); the
daily short-stock file archive (``_shortstock``) carries the series forward.
Both are stored and returned in percent per year.
"""
import asyncio
from collections import Counter
import json
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from photondata.storage import atomic_replace, PARQUET_COMPRESSION


log = logging.getLogger(__name__)

_METADATA_KEY = b"photondata.ibkr_fee_rate"
# 162 "HMDS query returned no data", 200 "No security definition": asking again will not help.
_NO_DATA_CODES = {162, 200}
DEFAULT_CLIENT_ID = 991


def _dir(db) -> Path:
    return db.path / "ibkr" / "fee_rate"


def _universe(db) -> pd.DataFrame:
    from photondata._shortstock import shortstock
    rows = shortstock(db, max_age="3650D")
    if rows.empty:
        raise ValueError("IBKR fee rate: no short-stock snapshot; run download_shortstock() first")
    rows = rows[rows.currency == "USD"].drop_duplicates("conid")
    return rows[["conid", "symbol"]].reset_index(drop=True)


def _write(db, conid, symbol, bars, outcome) -> Path:
    frame = pd.DataFrame({
        "date": pd.to_datetime(pd.Series([b.date for b in bars], dtype=object)).astype("datetime64[ns]"),
        "fee_rate": pd.Series([round(b.close * 100, 6) for b in bars], dtype=float),
    })
    table = pa.Table.from_pandas(frame, preserve_index=False)
    info = {"conid": int(conid), "symbol": symbol, "outcome": outcome,
            "downloaded_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "source": "TWS API reqHistoricalData FEE_RATE 1 day", "unit": "percent per year"}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           _METADATA_KEY: json.dumps(info).encode("utf-8")})
    path = _dir(db) / f"{int(conid)}.parquet"
    with atomic_replace(path) as temporary:
        pq.write_table(table, temporary, compression=PARQUET_COMPRESSION)
    return path


async def _backfill(db, ib, rows, make_contract, *, concurrency, timeout) -> dict:
    """Fetch and store each row's history; stop when the connection drops."""
    errors = {}

    def on_error(req_id, code, message, contract=None, *_):
        if contract is not None and getattr(contract, "conId", 0):
            errors[contract.conId] = (code, message)

    ib.errorEvent += on_error
    counts = Counter()
    gate = asyncio.Semaphore(concurrency)
    total = len(rows)

    async def one(conid, symbol):
        async with gate:
            if not ib.isConnected():
                counts["not_connected"] += 1
                return
            errors.pop(conid, None)
            try:
                bars = await ib.reqHistoricalDataAsync(
                    make_contract(conid), "", "20 Y", "1 day", "FEE_RATE", False, 1, timeout=timeout)
            except Exception as exc:  # any failure: no file, so the next run asks again
                log.warning("IBKR fee rate %s %s: %s", conid, symbol, exc)
                bars, errors[conid] = [], (None, str(exc))
            code, message = errors.pop(conid, (None, ""))
            pacing = "pacing" in message.lower()
            if bars:
                _write(db, conid, symbol, bars, "ok")
                counts["ok"] += 1
            elif code in _NO_DATA_CODES and not pacing:
                _write(db, conid, symbol, [], f"{code}: {message}")
                counts["no_data"] += 1
            else:
                counts["retry_later"] += 1
                if pacing:
                    await asyncio.sleep(60)
            done = counts["ok"] + counts["no_data"] + counts["retry_later"]
            if done % 200 == 0:
                log.info("IBKR fee rate: %d/%d done %s", done, total, dict(counts))

    try:
        await asyncio.gather(*(one(int(c), s) for c, s in zip(rows.conid, rows.symbol)))
    finally:
        ib.errorEvent -= on_error
    counts["todo"] = total
    return dict(counts)


def download_fee_rate_history(db, *, host="127.0.0.1", port=7497, client_id=DEFAULT_CLIENT_ID,
                              conids=None, refresh=False, concurrency=1, timeout=120) -> dict:
    """Store full daily FEE_RATE history per USD conid of the latest short-stock file.

    Read-only TWS connection. Conids with a stored file are skipped unless
    ``refresh``; rerun after a disconnect to resume. Returns outcome counts.
    """
    rows = _universe(db)
    if conids is not None:
        rows = rows[rows.conid.isin([int(c) for c in conids])]
    if not refresh:
        stored = {int(p.stem) for p in _dir(db).glob("*.parquet")}
        rows = rows[~rows.conid.isin(stored)]
    if rows.empty:
        return {"todo": 0}
    from ib_async import IB, Contract  # optional extra: photondata[ibkr]

    ib = IB()
    ib.connect(host, port, clientId=client_id, readonly=True, timeout=30)
    try:
        return ib.run(_backfill(db, ib, rows, lambda conid: Contract(conId=conid, exchange="SMART"),
                                concurrency=concurrency, timeout=timeout))
    finally:
        ib.disconnect()


def _daily_file_history(db) -> pd.DataFrame:
    """Last daily-file fee per (conid, New York date), USD rows only."""
    paths = sorted((db.path / "ibkr" / "shortstock").glob("*/*.parquet"))
    columns = ["symbol", "currency", "conid", "fee_rate", "file_timestamp"]
    if not paths:
        return pd.DataFrame(columns=["date", "conid", "symbol", "fee_rate"])
    rows = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
    rows = rows[rows.currency == "USD"]
    rows["date"] = rows.file_timestamp.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    rows = rows.sort_values("file_timestamp").drop_duplicates(["conid", "date"], keep="last")
    return rows[["date", "conid", "symbol", "fee_rate"]].reset_index(drop=True)


def fee_rate(db, symbols, *, start=None, end=None, fill=0.25) -> pd.DataFrame:
    """Daily borrow fee in percent per year: business days x symbols. Local only.

    A symbol maps to the conid of the latest daily file that lists it. API
    history wins where both sources have a date; gaps are forward-filled.
    Cells with no value at all get ``fill`` and are True in
    ``attrs["filled"]``; ``fill=None`` leaves them NaN.
    """
    symbols = [symbols] if isinstance(symbols, str) else list(symbols)
    daily = _daily_file_history(db)
    conid_of = daily.sort_values("date").drop_duplicates("symbol", keep="last").set_index("symbol").conid
    series = {}
    for symbol in symbols:
        if symbol not in conid_of.index:
            series[symbol] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            continue
        conid = int(conid_of[symbol])
        from_file = daily[daily.conid == conid].set_index("date").fee_rate
        path = _dir(db) / f"{conid}.parquet"
        from_api = pd.read_parquet(path).set_index("date").fee_rate if path.exists() else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        series[symbol] = from_api.combine_first(from_file).astype(float)
    known = [s.index for s in series.values() if len(s)]
    first = pd.Timestamp(start) if start is not None else min((i.min() for i in known), default=None)
    last = pd.Timestamp(end) if end is not None else max((i.max() for i in known), default=None)
    if first is None or last is None:
        frame = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=symbols, dtype=float)
    else:
        days = pd.bdate_range(first.normalize(), last.normalize(), name="date")
        frame = pd.DataFrame({s: v.sort_index() for s, v in series.items()}, columns=symbols, dtype=float)
        frame = frame.reindex(frame.index.union(days)).sort_index().ffill().reindex(days)
    filled = frame.isna()
    if fill is not None:
        frame = frame.fillna(fill)
    frame.attrs = {"filled": filled, "unit": "percent per year"}
    return frame
