"""IBKR fee-rate history: offline, with a fake TWS session and synthetic daily file."""
import asyncio
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest

import photondata as fd
from photondata import _fee_rate


SAMPLE = (Path(__file__).parent / "fixtures/ibkr_shortstock/synthetic_usa.txt").read_bytes()


def bar(day, close):
    return SimpleNamespace(date=day, close=close)


class Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def __isub__(self, handler):
        self.handlers.remove(handler)
        return self


class FakeIB:
    """Answers per conid: a bar list, or (code, message) for an IBKR error."""

    def __init__(self, answers, connected=True):
        self.answers, self.connected, self.errorEvent, self.asked = answers, connected, Event(), []

    def isConnected(self):
        return self.connected

    async def reqHistoricalDataAsync(self, contract, end, duration, bar_size, what, rth, fmt, timeout):
        assert (duration, bar_size, what) == ("20 Y", "1 day", "FEE_RATE")
        self.asked.append(contract.conId)
        answer = self.answers.get(contract.conId, [])
        if isinstance(answer, tuple):
            for handler in self.errorEvent.handlers:
                handler(1, *answer, contract)
            return []
        return answer


def backfill(db, ib, rows):
    rows = pd.DataFrame(rows, columns=["conid", "symbol"])
    return asyncio.run(_fee_rate._backfill(
        db, ib, rows, lambda conid: SimpleNamespace(conId=conid), concurrency=2, timeout=5))


@pytest.fixture
def db(tmp_path):
    return fd.open(tmp_path)


def test_public_api_exists():
    assert hasattr(fd, "download_fee_rate_history")
    assert hasattr(fd, "fee_rate")


def test_backfill_stores_percent_and_marks_outcomes(db):
    ib = FakeIB({
        1: [bar(date(2024, 1, 2), 0.0025), bar(date(2024, 1, 3), 0.003)],
        2: (162, "Historical Market Data Service error message:HMDS query returned no data"),
        3: (200, "No security definition has been found for the request"),
        4: (162, "Historical Market Data Service error message:Historical data request pacing violation"),
        5: [],  # timeout: ib_async returns an empty list without an error
    })
    counts = backfill(db, ib, [(1, "AAA"), (2, "BBB"), (3, "CCC"), (5, "EEE")])
    assert counts == {"ok": 1, "no_data": 2, "retry_later": 1, "todo": 4}
    stored = pd.read_parquet(db.path / "ibkr/fee_rate/1.parquet")
    assert stored.fee_rate.tolist() == [0.25, 0.3]
    assert stored.date.tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert pd.read_parquet(db.path / "ibkr/fee_rate/2.parquet").empty
    assert (db.path / "ibkr/fee_rate/3.parquet").exists()
    assert not (db.path / "ibkr/fee_rate/5.parquet").exists()
    meta = pq.read_metadata(db.path / "ibkr/fee_rate/3.parquet").metadata[b"photondata.ibkr_fee_rate"]
    assert b'"outcome": "200: No security definition' in meta


def test_pacing_violation_is_retried_later_not_marked(db, monkeypatch):
    async def no_sleep(seconds):
        pass
    monkeypatch.setattr(_fee_rate.asyncio, "sleep", no_sleep)
    ib = FakeIB({4: (162, "Historical data request pacing violation")})
    assert backfill(db, ib, [(4, "DDD")])["retry_later"] == 1
    assert not (db.path / "ibkr/fee_rate/4.parquet").exists()


def test_backfill_stops_asking_when_disconnected(db):
    ib = FakeIB({1: [bar(date(2024, 1, 2), 0.01)]}, connected=False)
    assert backfill(db, ib, [(1, "AAA")]) == {"not_connected": 1, "todo": 1}
    assert ib.asked == []


def test_download_skips_stored_conids(db, monkeypatch):
    from photondata import _shortstock
    universe = _shortstock.parse_shortstock(SAMPLE, downloaded_at="2026-10-13T13:27:46Z")
    monkeypatch.setattr(_fee_rate, "_universe", lambda db: universe[["conid", "symbol"]])
    for conid in universe.conid:
        _fee_rate._write(db, conid, "X", [], "ok")
    assert fd.open(db.path).download_fee_rate_history() == {"todo": 0}


def daily_file(db, day, rows):
    """Write one daily-file snapshot as download_shortstock would (only the columns the reader needs)."""
    frame = pd.DataFrame(rows, columns=["symbol", "conid", "fee_rate"])
    frame["currency"] = "USD"
    frame["file_timestamp"] = pd.Timestamp(f"{day} 09:25", tz="America/New_York").tz_convert("UTC")
    path = db.path / "ibkr/shortstock" / day / "000000_x.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)


def test_reader_joins_api_history_with_daily_file(db):
    _fee_rate._write(db, 10, "AAA", [bar(date(2026, 10, 12), 0.003), bar(date(2026, 10, 14), 0.004)], "ok")
    daily_file(db, "2026-10-14", [("AAA", 10, 9.0)])        # API wins on the same date
    daily_file(db, "2026-10-16", [("AAA", 10, 0.5), ("NEW", 20, 7.5)])
    fees = fd.open(db.path).fee_rate(["AAA", "NEW", "GONE"], start="2026-10-09", end="2026-10-16")
    assert list(fees.index.strftime("%m-%d")) == ["10-09", "10-12", "10-13", "10-14", "10-15", "10-16"]
    assert fees.AAA.tolist() == [0.25, 0.3, 0.3, 0.4, 0.4, 0.5]
    assert fees.NEW.tolist() == [0.25] * 5 + [7.5]
    assert fees.GONE.tolist() == [0.25] * 6
    assert fees.attrs["filled"].AAA.tolist() == [True] + [False] * 5
    assert fees.attrs["unit"] == "percent per year"
    raw = fd.open(db.path).fee_rate("AAA", fill=None)
    assert raw.index[0] == pd.Timestamp("2026-10-12") and raw.AAA.notna().all()


def test_reader_symbol_follows_latest_daily_file(db):
    daily_file(db, "2026-10-14", [("OLD", 10, 1.0)])
    daily_file(db, "2026-10-15", [("OLD", 30, 2.0)])  # ticker reused by another conid
    fees = fd.open(db.path).fee_rate("OLD", start="2026-10-14", end="2026-10-15", fill=None)
    assert fees.OLD.tolist()[1] == 2.0 and pd.isna(fees.OLD.iloc[0])


def test_clear_keeps_fee_rate_history(db):
    _fee_rate._write(db, 10, "AAA", [bar(date(2026, 10, 12), 0.003)], "ok")
    fd.open(db.path).clear(confirm=True)
    assert (db.path / "ibkr/fee_rate/10.parquet").exists()
