"""Red tests for the 2026-12-07 research/ops review fixes (#2 #4 #6 #7 #10 #11 #15, Op2)."""

import shutil
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import photondata.archive as archive_module
from photondata.archive import resolve_selection
from photondata.connectors.binance_vision import BinanceVisionConnector
from photondata.core import FlexData
from photondata.storage import ParquetStore
from tests.test_archive import _bars as _archive_bars, _manager as _archive_manager, requires_rclone
from tests.test_core import FakeConnector
from tests.test_crypto import _make_crypto_bars
from tests.test_fundamentals_api import _aapl_db
from tests.test_ranked_universe_cache import _cache_policy, _ranked_volume_spec, _seed_daily


# #2: a 09:30 start must not drop that day's daily adjustment factor.
def test_adjust_intraday_timestamp_start_keeps_first_day_factor(tmp_path):
    st = ParquetStore(tmp_path)
    t = pd.date_range("2024-07-01 13:30", periods=60, freq="1min")  # UTC naive = 09:30 ET
    bars = pd.DataFrame({"time": t, "symbol": "AAPL", "open": 100.0, "high": 100.0,
                         "low": 100.0, "close": 100.0, "volume": 10.0})
    st.write_symbol("alpaca", "AAPL", bars, "1m", False)
    day = pd.DataFrame({"time": [pd.Timestamp("2024-07-01")], "symbol": "AAPL", "open": 100.0,
                        "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0})
    st.write_symbol("alpaca", "AAPL", day, "1d", False)
    adj = day.copy()
    adj[["open", "high", "low", "close"]] = 50.0
    st.write_symbol("alpaca", "AAPL", adj, "1d", True)
    st.set_intraday_time_basis_utc("alpaca")
    db = FlexData(str(tmp_path), show_progress=False)
    kw = dict(end="2024-07-01", timeframe="1m", source="alpaca", sync=False, realtime=False, columns="close")
    midnight = db.get("AAPL", start="2024-07-01", **kw)
    timed = db.get("AAPL", start="2024-07-01 09:30", **kw)
    assert len(timed) == 60 and timed["close"].notna().all()
    assert (timed["close"] == 50.0).all()
    pd.testing.assert_series_equal(timed["close"], midnight["close"])


# #4: clear(timeframe=..., adjusted=True) must keep the raw variant.
def test_clear_adjusted_timeframe_keeps_other_variant(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with patch("photondata.core.get_connector", return_value=FakeConnector()):
        db.download(["AAPL"], source="polygon")
    raw = db._store._symbol_path("polygon", "1d", False, "AAPL")
    adj = db._store._symbol_path("polygon", "1d", True, "AAPL")
    assert raw.exists() and adj.exists()
    db.clear(timeframe="1d", adjusted=True, source="polygon")
    assert raw.exists()
    assert not adj.exists()
    assert set(db._store.read_state("polygon")["AAPL"]["1d"]) == {"raw"}
    # adjusted without symbols/timeframe is refused before any deletion
    with pytest.raises(ValueError):
        db.clear(adjusted=True, source="polygon", confirm=True)
    with pytest.raises(ValueError):
        db.clear(adjusted=False, confirm=True)
    assert raw.exists()


# #6: the newest row of a price-dependent fundamentals join is filled.
def test_fundamentals_join_fills_last_row(tmp_path):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    j = db.get(symbols=["AAPL"], start="2025-01-06", end="2025-01-08", timeframe="1d", adjusted=False,
               stack=True, realtime=False, sync=False, source="polygon",
               fundamentals=["market_cap", "close_raw"])
    last = j.iloc[-1]
    assert j.index.get_level_values("time").max() == pd.Timestamp("2025-01-08")
    assert np.isfinite(last["close_raw"]) and np.isfinite(last["market_cap"])


# #7: required crypto sync with stored history starting after the requested start.
def test_crypto_require_backfills_missing_prefix(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    seed = _make_crypto_bars(n=2, start="2024-06-03")
    db._store.upsert_symbol("binance/crypto", "BTCUSDT", seed, "1d", False)
    db._apply_state_updates("binance/crypto", [("BTCUSDT", "1d", False, "2024-06-03", "2024-06-04")])
    calls = []
    listed_from = {"start": "2024-01-01"}

    def chunked(self, sym, tf, start, end, **kw):
        calls.append((str(start), str(end)))
        bars = _make_crypto_bars(n=400, start=listed_from["start"])
        t = bars["time"]
        bars = bars[(t >= pd.Timestamp(start)) & (t <= pd.Timestamp(end))]
        if not bars.empty:
            yield ("chunk", bars)

    with patch.object(BinanceVisionConnector, "download_klines_chunked", chunked):
        r = db.get("BTCUSDT", market="crypto", start="2024-01-01", end="2024-01-03",
                   sync="require", realtime=False)
    assert calls and pd.Timestamp(calls[0][0]) == pd.Timestamp("2024-01-01")
    assert len(r) == 3
    assert r.attrs["flexdata_sync_outcome"]["success"] == 1

    # Nothing exists in the window (listing later): the required outcome must fail.
    db2 = FlexData(str(tmp_path / "late"), show_progress=False)
    db2._store.upsert_symbol("binance/crypto", "BTCUSDT", seed, "1d", False)
    db2._apply_state_updates("binance/crypto", [("BTCUSDT", "1d", False, "2024-06-03", "2024-06-04")])
    listed_from["start"] = "2024-06-03"
    with patch.object(BinanceVisionConnector, "download_klines_chunked", chunked):
        try:
            r2 = db2.get("BTCUSDT", market="crypto", start="2024-01-01", end="2024-01-03",
                         sync="require", realtime=False)
            outcome = r2.attrs["flexdata_sync_outcome"]
        except Exception as exc:  # a raised required-sync failure is also honest
            outcome = {"success": 0, "failed": 1, "error": str(exc)}
    assert outcome["success"] == 0 and outcome["failed"] == 1


# #10: a tz-aware end must not crash the crypto realtime gate; timestamp ends are exclusive.
def test_crypto_realtime_gate_handles_tz_aware_end():
    f = FlexData._should_fetch_realtime_crypto
    assert f(pd.Timestamp("2024-07-02", tz="UTC")) is False
    assert f("2024-07-02T00:00:00+00:00") is False
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    assert f(str(today.date())) is True
    assert f(today + pd.Timedelta(days=1)) is True
    assert f((today + pd.Timedelta(days=1)).tz_localize("UTC")) is True
    assert f(today) is False  # exclusive midnight end excludes today's candle


# #11: the ranked cache must honour the original bounds like the uncached read.
def test_ranked_cache_matches_uncached_for_timestamp_end(tmp_path):
    st = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=10, freq="B")
    for i, s in enumerate(["SYM0", "SYM1", "SYM2"]):
        _seed_daily(st, "polygon", s, dates, volumes=[10_000.0 - 3000 * i] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    for end in (pd.Timestamp("2024-01-10"), "2024-01-10"):
        kw = dict(universe=_ranked_volume_spec(), start="2024-01-02", end=end, timeframe="1d",
                  membership="filter", realtime=False, sync=False, source="polygon")
        u = db.get(**kw)
        c = db.get(universe_materialization=_cache_policy(), **kw)
        pd.testing.assert_frame_equal(c, u, check_like=True)


# #15: storage summary ignores Syncthing conflict copies.
def test_storage_summary_ignores_sync_conflict_copies(tmp_path):
    s = ParquetStore(tmp_path)
    d = pd.DataFrame({"time": pd.bdate_range("2024-01-02", periods=2), "symbol": "AAPL",
                      "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    s.write_symbol("alpaca", "AAPL", d, "1d", True)
    p = s._symbol_path("alpaca", "1d", True, "AAPL")
    shutil.copy(p, p.with_name("AAPL.sync-conflict-20261201-101010-ABCDEFG.parquet"))
    rows = s.get_summary("alpaca", "1d", True)[["symbols", "rows"]].to_dict("records")
    assert rows == [{"symbols": 1, "rows": 2}]


# Op2: restoring one symbol of a full-dataset archive.
@requires_rclone
def test_archive_subset_restore_uses_full_dataset_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(archive_module, "load_local_config", lambda: {})
    root = tmp_path / "data"
    store = ParquetStore(root)
    for s in ("AAPL", "MSFT"):
        store.write_symbol("databento/equities", s, _archive_bars(s), "1m", False)
    store.write_meta("databento/equities", {"schema_version": 2, "intraday_time_basis": "UTC"})
    store.apply_state_updates(
        "databento/equities",
        [(s, "1m", False, "2024-01-02", "2024-01-02 00:02:00") for s in ("AAPL", "MSFT")],
        download_start="2018-01-01",
    )
    m = _archive_manager(tmp_path, root)
    sel = resolve_selection("databento-equities-1m")
    assert sel.symbols is None
    pushed = m.push(sel)
    aapl = store._symbol_path("databento/equities", "1m", False, "AAPL")
    msft = store._symbol_path("databento/equities", "1m", False, "MSFT")
    aapl.unlink()
    msft.unlink()
    r = m.restore(sel.with_symbols(["AAPL"]))
    assert r.files == 1
    assert aapl.exists() and not msft.exists()
    # an explicit archive_id resolves under the full-dataset manifest too
    aapl.unlink()
    r = m.restore(sel.with_symbols(["AAPL"]), archive_id=pushed.manifest.archive_id)
    assert r.files == 1 and aapl.exists() and not msft.exists()


# ── Codex follow-up on the batch-2 fixes ─────────────────────────────

def _crypto_db_stored_june(root):
    db = FlexData(str(root), show_progress=False)
    seed = _make_crypto_bars(n=2, start="2024-06-03")
    db._store.upsert_symbol("binance/crypto", "BTCUSDT", seed, "1d", False)
    db._apply_state_updates("binance/crypto", [("BTCUSDT", "1d", False, "2024-06-03", "2024-06-04")])
    return db


def _vision_chunks(calls, listed_from="2024-01-01"):
    """Binance Vision stand-in: like the connector, it keeps only the calendar date of each bound."""
    def chunked(self, sym, tf, start, end, **kw):
        calls.append((start, end))
        bars = _make_crypto_bars(n=400, start=listed_from)
        d = bars["time"].dt.date
        bars = bars[(d >= pd.Timestamp(start).date()) & (d <= pd.Timestamp(end).date())]
        if not bars.empty:
            yield ("chunk", bars)
    return chunked



# #7 (follow-up): the prefix backfill hands Binance Vision UTC dates, not local calendar dates.
def test_crypto_require_prefix_backfill_uses_utc_dates(tmp_path):
    db = _crypto_db_stored_june(tmp_path)
    calls = []
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _vision_chunks(calls)):
        r = db.get("BTCUSDT", market="crypto", start="2023-12-31 16:00-08:00",
                   end="2023-12-31 17:00-08:00", sync="require", realtime=False)
    assert calls
    assert pd.Timestamp(calls[0][0]).date() == pd.Timestamp("2024-01-01").date()
    assert pd.Timestamp(calls[0][1]).date() == pd.Timestamp("2024-01-01").date()
    assert len(r) == 1
    assert r.attrs["flexdata_sync_outcome"]["success"] == 1


# #11 (follow-up): valid membership but no output bars returns the uncached empty frame.
def test_ranked_cache_without_output_bars_returns_empty(tmp_path):
    st = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=10, freq="B")
    for i, s in enumerate(["SYM0", "SYM1"]):
        _seed_daily(st, "polygon", s, dates, volumes=[10_000.0 - 3000 * i] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    kw = dict(universe=_ranked_volume_spec(), start="2024-01-02", end="2024-01-10", timeframe="1d",
              membership="filter", realtime=False, sync=False, source="alpaca")
    u = db.get(**kw)
    c = db.get(universe_materialization=_cache_policy(), **kw)
    assert u.empty and c.empty
    pd.testing.assert_frame_equal(c, u)


# #4 (follow-up): clearing the only variant of a timeframe removes the timeframe dir.
def test_clear_only_variant_removes_timeframe_dir(tmp_path):
    st = ParquetStore(tmp_path)
    t = pd.date_range("2024-07-01 13:30", periods=10, freq="1min")
    bars = pd.DataFrame({"time": t, "symbol": "AAPL", "open": 1.0, "high": 1.0,
                         "low": 1.0, "close": 1.0, "volume": 1.0})
    st.write_symbol("alpaca", "AAPL", bars, "1m", False)
    st.write_symbol("alpaca", "AAPL", bars.iloc[::5], "5m", False)
    db = FlexData(str(tmp_path), show_progress=False)
    db.clear(timeframe="5m", adjusted=False, source="alpaca")
    assert not (tmp_path / "alpaca" / "bars" / "5m").exists()
    assert "5m" not in db._store.list_timeframes("alpaca")
    assert "1m" in db._store.list_timeframes("alpaca")


# Op2 (follow-up): an explicit full-dataset archive_id still restores once a subset manifest exists.
@requires_rclone
def test_archive_subset_restore_full_archive_id_with_subset_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(archive_module, "load_local_config", lambda: {})
    root = tmp_path / "data"
    store = ParquetStore(root)
    for s in ("AAPL", "MSFT"):
        store.write_symbol("databento/equities", s, _archive_bars(s), "1m", False)
    store.write_meta("databento/equities", {"schema_version": 2, "intraday_time_basis": "UTC"})
    store.apply_state_updates(
        "databento/equities",
        [(s, "1m", False, "2024-01-02", "2024-01-02 00:02:00") for s in ("AAPL", "MSFT")],
        download_start="2018-01-01",
    )
    m = _archive_manager(tmp_path, root)
    sel = resolve_selection("databento-equities-1m")
    full = m.push(sel)
    m.push(sel.with_symbols(["AAPL"]))
    aapl = store._symbol_path("databento/equities", "1m", False, "AAPL")
    aapl.unlink()
    r = m.restore(sel.with_symbols(["AAPL"]), archive_id=full.manifest.archive_id)
    assert r.files == 1 and aapl.exists()


# #7 (Codex round 3): one unreadable backfilled symbol fails alone, not the whole required batch.
def test_crypto_require_prefix_check_unreadable_symbol_fails_alone(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    seed = _make_crypto_bars(n=2, start="2024-06-03")
    for sym in ("BTCUSDT", "ETHUSDT"):
        db._store.upsert_symbol("binance/crypto", sym, seed.assign(symbol=sym), "1d", False)
        db._apply_state_updates("binance/crypto", [(sym, "1d", False, "2024-06-03", "2024-06-04")])
    real_read = db._store.read_symbol

    def read(source, sym, *a, **k):
        if sym == "BTCUSDT":
            raise OSError("corrupt parquet page")
        return real_read(source, sym, *a, **k)

    with patch.object(BinanceVisionConnector, "download_klines_chunked", _vision_chunks([])), \
            patch.object(db._store, "read_symbol", read):
        try:
            r = db.get(["BTCUSDT", "ETHUSDT"], market="crypto", start="2024-01-01", end="2024-01-03",
                       sync="require", realtime=False)
            outcome = r.attrs["flexdata_sync_outcome"]
        except Exception as exc:
            raise AssertionError(f"one unreadable symbol aborted the batch: {exc}")
    assert "ETHUSDT" not in outcome["failed_symbols"]
    assert "BTCUSDT" in outcome["failed_symbols"]
