"""Concurrency and failure-atomicity coverage for ParquetStore writes."""
from __future__ import annotations

import multiprocessing
import stat
import glob
import threading
import time
from queue import Empty

import numpy as np
import pandas as pd
import pytest

from photondata import storage as storage_module
from photondata.storage import ParquetStore


SOURCE = "test"
SYMBOL = "SAME"
TIMEFRAME = "1d"


def _bars(closes, start="2024-01-01"):
    closes = list(closes)
    return pd.DataFrame({
        "time": pd.date_range(start, periods=len(closes), freq="D"),
        "symbol": SYMBOL,
        "open": closes,
        "high": np.asarray(closes, dtype=float) + 1,
        "low": np.asarray(closes, dtype=float) - 1,
        "close": closes,
        "volume": np.full(len(closes), 100.0),
    })


def _mp_writer(root, worker_id, iterations):
    store = ParquetStore(root)
    for iteration in range(iterations):
        version = worker_id * 1000 + iteration
        store.write_symbol(SOURCE, SYMBOL, _bars([version] * 24), TIMEFRAME, True)


def _mp_reader(root, stop, errors):
    store = ParquetStore(root)
    deadline = time.monotonic() + 15
    try:
        while not stop.is_set() and time.monotonic() < deadline:
            frame = store.read_symbol(SOURCE, SYMBOL, TIMEFRAME, True)
            versions = frame["close"].unique()
            if len(versions) != 1 or len(frame) != 24:
                raise AssertionError(
                    f"reader observed a mixed or incomplete snapshot: rows={len(frame)}, "
                    f"versions={versions.tolist()}"
                )
    except BaseException as exc:
        errors.put(repr(exc))


@pytest.mark.skipif(storage_module.fcntl is None, reason="process file locking requires POSIX fcntl")
def test_multiprocess_wholesale_writes_are_atomic_for_readers_and_final_snapshot(tmp_path):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("multiprocess lock test uses fork")
    ctx = multiprocessing.get_context("fork")
    root = str(tmp_path)
    store = ParquetStore(root)
    store.write_symbol(SOURCE, SYMBOL, _bars([-1] * 24), TIMEFRAME, True)
    stop = ctx.Event()
    errors = ctx.Queue()
    reader = ctx.Process(target=_mp_reader, args=(root, stop, errors))
    writers = [ctx.Process(target=_mp_writer, args=(root, worker, 20)) for worker in range(3)]
    reader.start()
    for process in writers:
        process.start()
    try:
        for process in writers:
            process.join(timeout=20)
            assert not process.is_alive(), "writer process did not finish"
            assert process.exitcode == 0
    finally:
        stop.set()
        reader.join(timeout=10)
        if reader.is_alive():
            reader.terminate()
            reader.join(timeout=5)
    assert reader.exitcode == 0
    try:
        error = errors.get_nowait()
    except Empty:
        error = None
    assert error is None, error

    final = store.read_symbol(SOURCE, SYMBOL, TIMEFRAME, True)
    versions = final["close"].unique()
    assert len(final) == 24
    assert len(versions) == 1
    assert int(versions[0]) == -1 or any(
        int(versions[0]) == worker * 1000 + iteration
        for worker in range(3)
        for iteration in range(20)
    )


def test_concurrent_disjoint_upserts_serialize_read_modify_write(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    store.write_symbol(SOURCE, SYMBOL, _bars([10], "2024-01-01"), TIMEFRAME, True)
    original_read = storage_module.pd.read_parquet
    active_reads = 0
    max_active_reads = 0
    counter_lock = threading.Lock()

    def tracked_read(*args, **kwargs):
        nonlocal active_reads, max_active_reads
        with counter_lock:
            active_reads += 1
            max_active_reads = max(max_active_reads, active_reads)
        try:
            # Give an unlocked competing upsert time to enter its read section.
            time.sleep(0.08)
            return original_read(*args, **kwargs)
        finally:
            with counter_lock:
                active_reads -= 1

    monkeypatch.setattr(storage_module.pd, "read_parquet", tracked_read)
    start = threading.Barrier(3)

    def upsert(bar):
        start.wait(timeout=5)
        store.upsert_symbol(SOURCE, SYMBOL, bar, TIMEFRAME, True)

    first = _bars([20], "2024-01-02")
    second = _bars([30], "2024-01-03")
    threads = [threading.Thread(target=upsert, args=(bar,)) for bar in (first, second)]
    for thread in threads:
        thread.start()
    start.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive(), "upsert thread did not finish"

    assert max_active_reads == 1
    final = store.read_symbol(SOURCE, SYMBOL, TIMEFRAME, True)
    assert final["close"].to_dict() == {
        pd.Timestamp("2024-01-01"): 10,
        pd.Timestamp("2024-01-02"): 20,
        pd.Timestamp("2024-01-03"): 30,
    }


def test_concurrent_ticker_merges_retain_union(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    store.write_tickers(SOURCE, pd.DataFrame([{"ticker": "BASE", "type": "CS"}]))
    original_read = storage_module.pd.read_parquet

    def delayed_read(*args, **kwargs):
        result = original_read(*args, **kwargs)
        time.sleep(0.04)
        return result

    monkeypatch.setattr(storage_module.pd, "read_parquet", delayed_read)
    count = 8
    start = threading.Barrier(count + 1)

    def merge(index):
        start.wait(timeout=5)
        store.write_tickers(
            SOURCE,
            pd.DataFrame([{"ticker": f"T{index}", "type": "CS"}]),
        )

    threads = [threading.Thread(target=merge, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    start.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive(), "ticker merge thread did not finish"

    assert set(store.read_tickers(SOURCE)["ticker"]) == {"BASE", *(f"T{i}" for i in range(count))}


@pytest.mark.parametrize("failure_point", ["parquet", "replace"])
def test_failed_atomic_write_preserves_original_and_cleans_temp(tmp_path, monkeypatch, failure_point):
    store = ParquetStore(tmp_path)
    store.write_symbol(SOURCE, SYMBOL, _bars([10, 11]), TIMEFRAME, True)
    destination = store._symbol_path(SOURCE, TIMEFRAME, True, SYMBOL)
    original_bytes = destination.read_bytes()

    if failure_point == "parquet":
        def partial_then_fail(self, path, **kwargs):
            with open(path, "wb") as stream:
                stream.write(b"partial parquet payload")
            raise RuntimeError("injected parquet write failure")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", partial_then_fail)
    else:
        def fail_replace(*args, **kwargs):
            raise OSError("injected replace failure")

        monkeypatch.setattr(storage_module.os, "replace", fail_replace)

    with pytest.raises((RuntimeError, OSError), match="injected"):
        store.write_symbol(SOURCE, SYMBOL, _bars([99, 100]), TIMEFRAME, True)

    assert destination.read_bytes() == original_bytes
    assert not [path for path in destination.parent.iterdir() if path.name.endswith(".tmp")]


def test_inflight_parquet_temp_is_invisible_to_symbol_discovery_and_state_rebuild(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    original_write = pd.DataFrame.to_parquet
    write_paused = threading.Event()
    release_write = threading.Event()
    errors = []

    def pause_after_real_parquet_write(self, path, **kwargs):
        result = original_write(self, path, **kwargs)
        write_paused.set()
        if not release_write.wait(timeout=10):
            raise TimeoutError("test did not release paused parquet write")
        return result

    monkeypatch.setattr(pd.DataFrame, "to_parquet", pause_after_real_parquet_write)

    def write():
        try:
            store.write_symbol(SOURCE, SYMBOL, _bars([10, 11]), TIMEFRAME, True)
        except BaseException as exc:  # relay worker failures to the test thread
            errors.append(exc)

    thread = threading.Thread(target=write)
    thread.start()
    try:
        assert write_paused.wait(timeout=10), "parquet write did not reach its pause point"
        directory = store._bars_dir(SOURCE, TIMEFRAME, True)
        temps = [path for path in directory.iterdir() if path.name.endswith(".tmp")]
        assert len(temps) == 1
        assert temps[0].name.startswith(".")
        assert store.list_symbols(SOURCE, TIMEFRAME, True) == []
        assert glob.glob(store.glob_path(SOURCE, TIMEFRAME, True)) == []
        assert store.rebuild_state(SOURCE) == {}
    finally:
        release_write.set()
        thread.join(timeout=10)
    assert not thread.is_alive(), "writer did not finish after release"
    assert errors == []
    assert store.list_symbols(SOURCE, TIMEFRAME, True) == [SYMBOL]


def _mp_upserter(root, worker_id, days, start):
    original_read = storage_module.pd.read_parquet

    def slow_read(*args, **kwargs):
        result = original_read(*args, **kwargs)
        time.sleep(0.02)   # widen the read-merge-write window so an unlocked merge would lose bars
        return result

    storage_module.pd.read_parquet = slow_read
    store = ParquetStore(root)
    start.wait(timeout=10)
    for day in days:
        store.upsert_symbol(SOURCE, SYMBOL, _bars([worker_id * 1000 + day.day], str(day.date())), TIMEFRAME, True)


def test_multiprocess_disjoint_upserts_keep_every_bar(tmp_path):
    # Two processes refreshing the same symbol must not drop each other's bars.
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("fork start method unavailable")
    ctx = multiprocessing.get_context("fork")
    root = str(tmp_path)
    ParquetStore(root).write_symbol(SOURCE, SYMBOL, _bars([1], "2024-01-01"), TIMEFRAME, True)
    days = pd.date_range("2024-02-01", periods=24, freq="D")
    workers = 4
    start = ctx.Barrier(workers)
    procs = [ctx.Process(target=_mp_upserter, args=(root, w + 1, days[w::workers], start)) for w in range(workers)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0
    final = ParquetStore(root).read_symbol(SOURCE, SYMBOL, TIMEFRAME, True)
    assert set(final.index) == {pd.Timestamp("2024-01-01"), *days}


def test_atomic_writes_keep_readable_permissions(tmp_path):
    store = ParquetStore(tmp_path)
    store.write_symbol(SOURCE, SYMBOL, _bars([1], "2024-01-01"), TIMEFRAME, True)
    path = store._symbol_path(SOURCE, TIMEFRAME, True, SYMBOL)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    path.chmod(0o640)
    store.write_symbol(SOURCE, SYMBOL, _bars([2], "2024-01-02"), TIMEFRAME, True)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
