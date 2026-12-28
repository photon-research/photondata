"""Stored index end dates are the last member day (S&P 500 fix, 2026-12-18).

EODHD dates a leaver's ``end_date`` on the index change's effective day, the first session the name is OUT
(S&P: "prior to the open on Monday 21-Dec-2026" -> ARE and MOS end 2026-12-21). Every reader (this package,
older frozen copies, PhotonTest) reads ``start_date <= day <= end_date``, so each dropped name stayed
a member one session too long. The fix is in the data, not the readers: vendor rows are stored with
``end_date`` = the day before (the last member day under the inclusive reading), and our own SPY-holdings
continuation already writes a leaver's last member day. A day-granular reader needs no calendar: an exit
effective Monday ends on Sunday, so Friday is the last member session.

Delisted members in the vendor history stop trading the day before their end date (175 of 178 checked against
Polygon daily bars). Of the other three, HNZ and PGN were still replaced the session before their last trade
(S&P: GM for HNZ after 2013-06-06, STX for PGN after 2012-06-29), so they follow the rule; PEAK is a rename:
Healthpeak traded as PEAK through Friday 2024-03-01 and as DOC from Monday 2024-03-04, so PEAK ends 2024-03-03 and
the DOC row starts 2024-03-04.

Removals our SPY-holdings continuation wrote (meta ``spy_changes``) already end on the last member day and are
kept as they are.

A converted file carries ``photondata.end_date = last_day_in`` in its Parquet schema metadata, so the mark is
written with the data in one atomic replace; a converted file is never converted again.
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from photondata.storage import atomic_replace

MARK_KEY, MARK = b"photondata.end_date", b"last_day_in"
_END_FIXES = {("PEAK", "2024-03-01"): "2024-03-03"}     # rename: DOC from Monday 2024-03-04
_START_FIXES = {("DOC", "2024-03-01"): "2024-03-04"}   # Physicians Realty held DOC until Healthpeak took it
_LAST_REAL_END = pd.Timestamp("2200-01-01")             # later ends are the open-end placeholder


def to_last_day_in(events: pd.DataFrame, keep=frozenset()) -> pd.DataFrame:
    """Vendor events (symbol, start_date, end_date[, is_active_now]) with each real end moved to the last member
    day. Open ends (missing or far future), active rows and the (symbol, "YYYY-MM-DD") ends in `keep` (already the
    last member day) are kept as they are."""
    out = events.copy()
    end = pd.to_datetime(out["end_date"], errors="coerce")
    start = pd.to_datetime(out["start_date"], errors="coerce")
    sym = out["symbol"].astype(str)
    real = end.notna() & (end < _LAST_REAL_END)
    if "is_active_now" in out.columns:
        real &= ~pd.to_numeric(out["is_active_now"], errors="coerce").eq(1)
    key = [(s, str(e.date()) if pd.notna(e) else "") for s, e in zip(sym, end)]
    kept = pd.Series([k in keep for k in key], index=out.index)
    end = end.mask(real & ~kept, end - pd.Timedelta(days=1))
    for (s, old), new in _END_FIXES.items():
        end = end.mask(pd.Series([k == (s, old) for k in key], index=out.index), pd.Timestamp(new))
    out["end_date"] = end
    for (s, old), new in _START_FIXES.items():
        start = start.mask((sym == s) & (start == pd.Timestamp(old)), pd.Timestamp(new))
    out["start_date"] = start
    return out


def is_marked(schema: pa.Schema) -> bool:
    return (schema.metadata or {}).get(MARK_KEY) == MARK


def marked_table(df: pd.DataFrame, schema: pa.Schema | None = None) -> pa.Table:
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    return table.replace_schema_metadata({**(table.schema.metadata or {}), MARK_KEY: MARK})


def convert_file(path) -> dict:
    """Convert one stored vendor events file in place (atomic, read back). Refuses a file already marked."""
    path = Path(path)
    schema = pq.read_schema(path)
    if is_marked(schema):
        raise ValueError(f"{path}: end dates already stored as the last member day; not converted again")
    meta_p = path.parent / f"{path.stem}.meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    ours = {(s, c["as_of"]) for c in meta.get("spy_changes", []) for s in c.get("removed", [])}
    before = pq.read_table(path).to_pandas()
    after = to_last_day_in(before, keep=ours)
    table = marked_table(after[schema.names], schema)
    with atomic_replace(path) as tmp:
        pq.write_table(table, tmp)
        staged = pq.read_table(tmp)
        if not is_marked(staged.schema) or staged.num_rows != len(before) \
                or not staged.schema.remove_metadata().equals(schema.remove_metadata()):
            raise ValueError(f"{path}: staged file did not read back as built; not converted")
    old, new = (pd.to_datetime(x["end_date"], errors="coerce") for x in (before, after))
    moved = int((old.notna() & (old != new)).sum())
    return {"file": str(path), "rows": len(before), "ends_moved": moved}


def convert_store(root) -> list[dict]:
    """Convert every unmarked EODHD index events file under <root>/indices/eodhd; marked files are skipped."""
    out = []
    for path in sorted((Path(root) / "indices" / "eodhd").glob("*.parquet")):
        schema = pq.read_schema(path)
        if not {"symbol", "start_date", "end_date"}.issubset(schema.names):
            continue
        out.append({"file": str(path), "skipped": "already converted"} if is_marked(schema) else convert_file(path))
    return out
