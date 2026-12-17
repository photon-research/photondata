"""Two writers on ONE futures root: the nightly sync and a book's own ``sync=True`` pass.

REVIEW-1129 asked for this before any sync timer writes a trading host's store. On such a host both
of these touch `databento/futures` at the same moment:

* ``photondata sync --dataset futures_daily``, which calls ``update_futures`` for each root, and
* a trading book that calls ``fd.get(..., sync=True)`` for its last seven days.

Both go through ``update_futures``: upsert the 1m lane, then rebuild the daily and roll lanes from it.
The two writers here fetch DISJOINT days, so a lost update is visible: whichever day is missing at the
end was overwritten by the other writer's read-merge-write. The derived lanes must also agree with the
1m lane they were built from, which is only true if the rebuild cannot run while the other writer is
upserting.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import time

import pandas as pd
import pytest

from photondata import storage as storage_module
from photondata.connectors.databento import DatabentoConnector
from photondata.storage import ParquetStore

SOURCE = "databento/futures"
ROOT_SYMBOL = "ES"
SEED_DAY = "2026-12-01"
DAY_A = "2026-12-02"
DAY_B = "2026-12-03"


def _bars_for(day: str) -> pd.DataFrame:
    """Ten 1m bars inside the regular session of one day, with a contract id."""
    times = pd.date_range(f"{day} 14:30", periods=10, freq="1min")
    return pd.DataFrame({
        "time": times, "symbol": ROOT_SYMBOL,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "volume": 10.0, "instrument_id": 4001,
    })


def _fake_download(self, tickers, start, end):      # noqa: ARG001 - the window is ignored on purpose
    """Whatever window is asked for, this writer only ever has its own day.

    The pause is the point: a vendor call takes time, so both writers are inside their chunk loop at
    once and one of them reaches the upsert while the other is still fetching.
    """
    time.sleep(0.4)
    return _bars_for(os.environ["PHOTONDATA_TEST_DAY"])


def _fake_resolve(self, instrument_ids, reference_date, **kw):   # noqa: ARG001
    return {int(i): "ESZ6" for i in instrument_ids}


def _seed(root):
    store = ParquetStore(root)
    store.ensure_dirs(SOURCE, "1m", False)
    store.write_symbol(SOURCE, ROOT_SYMBOL, _bars_for(SEED_DAY), "1m", False)
    state_path = store._state_path(SOURCE)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({ROOT_SYMBOL: {"1m": {"raw": {
        "start": f"{SEED_DAY} 14:30:00", "end": f"{SEED_DAY} 14:39:00", "rows": 10}}}}))


def _writer(root, day, barrier):
    """One writer: exactly what a sync run or a book's sync=True pass does to this root."""
    import photondata as fd

    os.environ["PHOTONDATA_TEST_DAY"] = day
    barrier.wait(timeout=30)        # both writers start their pass on the same root together
    client = fd.open(root)
    client._show_progress = False
    result = client.update_futures([ROOT_SYMBOL], chunk_days=None, max_workers=1, retries=1)
    if result.get("failed"):
        raise AssertionError(f"writer for {day} failed: {result}")


@pytest.mark.skipif(storage_module.fcntl is None, reason="process file locking requires POSIX fcntl")
def test_two_writers_on_one_root_lose_no_day_and_leave_the_derived_lanes_agreeing(tmp_path, monkeypatch):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("this test forks so the children inherit the fake connector")
    monkeypatch.setattr(DatabentoConnector, "download_1min", _fake_download)
    monkeypatch.setattr(DatabentoConnector, "resolve_instrument_ids", _fake_resolve, raising=False)
    root = str(tmp_path)
    _seed(root)

    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(2)
    writers = [ctx.Process(target=_writer, args=(root, day, barrier)) for day in (DAY_A, DAY_B)]
    for process in writers:
        process.start()
    for process in writers:
        process.join(timeout=120)
        assert not process.is_alive(), "a writer did not finish; the per-file lock may be deadlocked"
        assert process.exitcode == 0, f"writer exited {process.exitcode}"

    store = ParquetStore(root)
    minutes = pd.read_parquet(store._symbol_path(SOURCE, "1m", False, ROOT_SYMBOL))
    times = pd.to_datetime(minutes["time"])
    days = sorted({str(d.date()) for d in times})
    assert days == [SEED_DAY, DAY_A, DAY_B], f"a day was lost by a read-merge-write: {days}"
    assert not times.duplicated().any(), "the 1m lane has duplicate bars"

    daily = pd.read_parquet(store._symbol_path(SOURCE, "1d", False, ROOT_SYMBOL))
    from photondata.futures import aggregate_1m_to_daily

    rebuilt = aggregate_1m_to_daily(minutes.assign(time=times), ROOT_SYMBOL, None)
    # The stored daily lane names the day in ``time``; the aggregator returns it as ``date``.
    assert [str(d) for d in pd.to_datetime(daily["time"]).dt.date] == \
           [str(d) for d in pd.to_datetime(rebuilt["date"]).dt.date], \
        "the stored daily lane does not match the 1m lane it is built from"

    state = json.loads(store._state_path(SOURCE).read_text())
    assert state[ROOT_SYMBOL]["1m"]["raw"]["end"] == str(times.max()), \
        "state.json records an end the 1m file does not have"
    assert store._symbol_path(SOURCE, "1d", True, ROOT_SYMBOL).exists(), "no adjusted daily lane"
    assert (store._source_dir(SOURCE) / "rolls" / f"{ROOT_SYMBOL}.parquet").exists(), "no rolls lane"
