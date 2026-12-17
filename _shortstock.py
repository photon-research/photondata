"""IBKR public US short-stock file: validated, lossless parquet snapshots."""
from datetime import datetime
from ftplib import FTP
import json
from pathlib import Path
import re
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from photondata.storage import atomic_replace, PARQUET_COMPRESSION


HOST = "ftp2.interactivebrokers.com"
_SOURCE_COLUMNS = ["SYM", "CUR", "NAME", "CON", "ISIN", "REBATERATE",
                   "FEERATE", "AVAILABLE", "FIGI"]
_PARSED_COLUMNS = ["symbol", "currency", "name", "conid", "isin",
                   "available_shares", "available_at_least", "fee_rate",
                   "rebate_rate", "file_timestamp", "downloaded_at"]
_METADATA_KEY = b"flexdata.ibkr_shortstock"


def _now():
    return pd.Timestamp.now(tz="UTC")


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("IBKR shortstock: timestamp cannot be NaT")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
        if pd.isna(stamp):
            raise ValueError("IBKR shortstock: ambiguous or nonexistent New York local time")
    return stamp.tz_convert("UTC")


def parse_shortstock(payload: bytes, *, downloaded_at) -> pd.DataFrame:
    """Parse a complete UTF-8 file; keep source fields/lines verbatim as text.

    The observed BOF clock is New York local time. Rates are percentage points;
    ``NA`` means unknown. Unknown additional named source columns are retained.
    """
    try:
        lines = payload.decode("utf-8").splitlines()
        if len(lines) < 3 or not re.fullmatch(r"#BOF\|\d{4}\.\d{2}\.\d{2}\|\d{2}:\d{2}:\d{2}", lines[0]):
            raise ValueError("missing or invalid #BOF header")
        file_time = _utc(datetime.strptime(lines[0][5:], "%Y.%m.%d|%H:%M:%S"))
        footer = re.fullmatch(r"#EOF\|(\d+)", lines[-1])
        if footer is None:
            raise ValueError("missing or invalid #EOF footer")
        row_count = int(footer[1])
        if row_count != len(lines) - 3:
            raise ValueError(f"#EOF row count {row_count} does not match {len(lines) - 3} rows")
        if not lines[1].startswith("#") or not lines[1].endswith("|"):
            raise ValueError("invalid column header")
        columns = lines[1][1:-1].split("|")
        if (columns[:len(_SOURCE_COLUMNS)] != _SOURCE_COLUMNS
                or len(set(columns)) != len(columns) or any(not c for c in columns)):
            raise ValueError("invalid source columns")
        records = []
        for number, line in enumerate(lines[2:-1], start=3):
            fields = line.split("|")
            if len(fields) != len(columns) + 1 or fields[-1] != "":
                raise ValueError(f"line {number}: invalid column count or missing trailing delimiter")
            if not fields[0] or not fields[1] or not re.fullmatch(r"[1-9]\d*", fields[3]):
                raise ValueError(f"line {number}: missing symbol/currency or invalid conid")
            if not re.fullmatch(r">?\d+", fields[7]):
                raise ValueError(f"line {number}: invalid AVAILABLE")
            for index in (5, 6):
                if fields[index] != "NA" and not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", fields[index]):
                    raise ValueError(f"line {number}: invalid {columns[index]}")
            records.append(fields[:-1])
        raw = pd.DataFrame(records, columns=[f"raw_{c}" for c in columns], dtype=str)
        raw["raw_line"] = lines[2:-1]
        for source, target in (("SYM", "symbol"), ("CUR", "currency"),
                               ("NAME", "name"), ("ISIN", "isin")):
            raw[target] = raw[f"raw_{source}"]
        raw["conid"] = pd.Series([int(x) for x in raw.raw_CON], dtype="int64")
        raw["available_shares"] = pd.Series([int(x.lstrip(">")) for x in raw.raw_AVAILABLE], dtype="int64")
        raw["available_at_least"] = raw.raw_AVAILABLE.str.startswith(">")
        for source, target in (("FEERATE", "fee_rate"), ("REBATERATE", "rebate_rate")):
            raw[target] = pd.to_numeric(raw[f"raw_{source}"].replace("NA", float("nan"))).astype(float)
        downloaded = _utc(downloaded_at)
        raw["file_timestamp"] = pd.Series(file_time, index=raw.index, dtype="datetime64[ns, UTC]")
        raw["downloaded_at"] = pd.Series(downloaded, index=raw.index, dtype="datetime64[ns, UTC]")
        raw.attrs = {"source_header": lines[0], "source_columns": lines[1],
                     "source_footer": lines[-1], "source_host": HOST,
                     "source_file": "usa.txt", "source_timezone": "America/New_York",
                     "file_timestamp": file_time.isoformat(),
                     "downloaded_at": downloaded.isoformat(), "row_count": row_count}
        return raw
    except (ValueError, UnicodeError, OverflowError) as exc:
        raise ValueError(f"IBKR shortstock: {exc}") from exc


def download_shortstock(db, *, timeout=30) -> Path:
    """Download once, validate completely, and atomically archive one parquet."""
    payload = bytearray()
    with FTP(HOST, timeout=timeout) as ftp:
        ftp.login("shortstock", "")
        ftp.retrbinary("RETR usa.txt", payload.extend)
    downloaded = _now()
    rows = parse_shortstock(bytes(payload), downloaded_at=downloaded)
    # Download time partitions the archive; file time determines as-of reads.
    path = (db.path / "ibkr" / "shortstock" / downloaded.strftime("%Y-%m-%d")
            / f"{downloaded.strftime('%H%M%S%f')}_{uuid4().hex}.parquet")
    table = pa.Table.from_pandas(rows, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[_METADATA_KEY] = json.dumps(rows.attrs).encode("utf-8")
    table = table.replace_schema_metadata(metadata)
    with atomic_replace(path) as temporary:
        pq.write_table(table, temporary, compression=PARQUET_COMPRESSION)
    return path


def shortstock(db, *, asof=None, max_age="1D") -> pd.DataFrame:
    """Local-only latest file timestamp <= asof; status is in DataFrame.attrs.

    Naive asof is New York time. Archive download time is exposed separately;
    this reader selects by vendor time, not historical local receipt time.
    """
    cutoff = _now() if asof is None else _utc(asof)
    age_limit = pd.Timedelta(max_age)
    if pd.isna(age_limit) or age_limit < pd.Timedelta(0):
        raise ValueError("IBKR shortstock: max_age must be a nonnegative duration")
    paths = list((db.path / "ibkr" / "shortstock").glob("*/*.parquet"))
    candidates = []
    for path in paths:
        metadata = pq.read_metadata(path).metadata or {}
        if _METADATA_KEY not in metadata:
            raise ValueError(f"IBKR shortstock: snapshot metadata missing: {path}")
        info = json.loads(metadata[_METADATA_KEY])
        file_time = _utc(info["file_timestamp"])
        if file_time <= cutoff:
            candidates.append((file_time, _utc(info["downloaded_at"]), str(path), info))
    if not candidates:
        rows = pd.DataFrame(columns=[f"raw_{c}" for c in _SOURCE_COLUMNS] + ["raw_line"] + _PARSED_COLUMNS)
        rows.attrs = {"stale": True, "reason": "no_snapshots" if not paths else "no_snapshot_at_or_before_asof",
                      "asof": cutoff.isoformat(), "file_timestamp": None,
                      "downloaded_at": None, "age": None, "snapshot_path": None}
        return rows
    file_time, _, path, info = max(candidates, key=lambda c: c[:3])
    rows = pd.read_parquet(path)
    age = cutoff - file_time
    stale = bool(age > age_limit)
    rows.attrs = {**info, "asof": cutoff.isoformat(), "age": age,
                  "stale": stale, "snapshot_path": path,
                  "reason": "stale" if stale else ("empty_snapshot" if rows.empty else "ok")}
    return rows
