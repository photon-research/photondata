"""Shared live-read path: universe snapshot gate (#1) and daily variant coverage (#16)."""

import json
from unittest.mock import patch

import pandas as pd

from photondata.core import FlexData
from photondata.storage import ParquetStore


# ── #1: a universe read merges today's snapshot only for a daily read that reaches today ──

def _today_et() -> pd.Timestamp:
    return pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)


def _write_bars(store, sym, dates, timeframe="1d"):
    df = pd.DataFrame({
        "time": dates, "symbol": sym,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0,
    })
    store.write_symbol("polygon", sym, df, timeframe, False)
    if timeframe == "1d":
        store.write_symbol("polygon", sym, df, timeframe, True)


def _universe_db(tmp_path, monkeypatch, dates, timeframe="1d"):
    monkeypatch.setenv("EODHD_API_KEY", "test")   # universe="sp500" reads EODHD only with a key
    store = ParquetStore(tmp_path)
    _write_bars(store, "AAPL", dates, timeframe)
    db = FlexData(str(tmp_path), show_progress=False)
    first = pd.Timestamp(dates[0]).normalize()
    monkeypatch.setattr(db._get_connector("eodhd"), "get_constituents_history", lambda index_symbol: [
        {"Code": "AAPL", "StartDate": str(first.date()), "EndDate": None, "IsActiveNow": 1},
    ])
    calls = []

    def fake_snapshot(source, syms, columns):
        calls.append(list(syms))
        return pd.DataFrame({"time": [_today_et()], "symbol": ["AAPL"], "close": [150.0]})

    monkeypatch.setattr(db, "_fetch_realtime_candle", fake_snapshot)
    return db, calls


def _universe_get(db, start, end, timeframe="1d", **kw):
    with patch("photondata.sessions.is_us_equity_trading_day", return_value=True):
        return db.get(universe="sp500", start=start, end=end, timeframe=timeframe,
                      membership="column", sync=False, source="polygon", columns="close",
                      stale=None, **kw)


def test_historical_universe_window_gets_no_snapshot_row(tmp_path, monkeypatch):
    dates = pd.bdate_range("2010-01-04", periods=4)
    db, calls = _universe_db(tmp_path, monkeypatch, dates)
    out = _universe_get(db, str(dates[0].date()), str(dates[-1].date()))
    times = pd.DatetimeIndex(out.index.get_level_values("time"))
    assert times.max() <= dates[-1]
    assert (out["close"] != 150.0).all()
    assert calls == []


def test_intraday_universe_read_gets_no_daily_snapshot_row(tmp_path, monkeypatch):
    day = _today_et() - pd.offsets.BDay(1)
    minutes = pd.date_range(day + pd.Timedelta(hours=14, minutes=30), periods=5, freq="1min")  # UTC
    db, calls = _universe_db(tmp_path, monkeypatch, minutes, timeframe="1m")
    db._store.set_intraday_time_basis_utc("polygon")
    out = _universe_get(db, str(day.date()), None, timeframe="1m", adjusted=False)
    times = pd.DatetimeIndex(out.index.get_level_values("time"))
    assert _today_et() not in set(times)
    assert (out["close"] != 150.0).all()
    assert calls == []


def test_daily_universe_read_to_today_still_merges_snapshot(tmp_path, monkeypatch):
    today = _today_et()
    dates = pd.bdate_range(end=today - pd.Timedelta(days=1), periods=4)
    db, calls = _universe_db(tmp_path, monkeypatch, dates)
    out = _universe_get(db, str(dates[0].date()), str(today.date()))
    assert calls == [["AAPL"]]
    assert out.loc[(today, "AAPL"), "close"] == 150.0
    assert bool(out.loc[(today, "AAPL"), "is_in_universe"]) is True


# ── #16: daily sync='require' must cover the requested adjustment variant ──

END = "2026-12-04"


def _variant_db(tmp_path, variants):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2026-11-02", END)
    df = pd.DataFrame({"time": dates, "symbol": "MCRI", "open": 1.0, "high": 1.0,
                       "low": 1.0, "close": 1.0, "volume": 1.0})
    entry = {"last_updated": END, "start": "2003-09-10 00:00:00", "end": f"{END} 00:00:00"}
    for adjusted in variants:
        store.write_symbol("polygon", "MCRI", df, "1d", adjusted)
    (tmp_path / "polygon").mkdir(exist_ok=True)
    (tmp_path / "polygon" / "meta.json").write_text(json.dumps({
        "schema_version": 2, "intraday_time_basis": "UTC",
        "adj_refreshed_date": pd.Timestamp.now().date().isoformat()}))
    (tmp_path / "polygon" / "state.json").write_text(json.dumps({
        "MCRI": {"1d": {("adjusted" if a else "raw"): entry for a in variants}}}))
    db = FlexData(str(tmp_path), show_progress=False)
    downloads = []

    def fake_download(symbols, **kwargs):
        downloads.append(list(symbols))
        # Reports success without writing anything, as a provider that served nothing would.
        return {"success": len(symbols), "failed": 0, "failed_symbols": [], "failure_reasons": {}}

    db.download = fake_download
    db._has_api_credentials = lambda source, market: True
    return db, downloads


def _required_read(db, symbols):
    return db.get(symbols, start="2026-11-02", end=END, source="polygon", adjusted=True,
                  sync="require", realtime=False)


def test_raw_only_state_adjusted_require_read_downloads_symbol(tmp_path):
    db, downloads = _variant_db(tmp_path, [False])
    _required_read(db, ["MCRI"])
    assert downloads == [["MCRI"]]


def test_both_variants_present_require_read_does_not_download(tmp_path):
    db, downloads = _variant_db(tmp_path, [True, False])
    out = _required_read(db, ["MCRI"])
    raw = db.get(["MCRI"], start="2026-11-02", end=END, source="polygon", adjusted=False,
                 sync="require", realtime=False)
    assert downloads == []
    assert len(out) == len(raw) == len(pd.bdate_range("2026-11-02", END))
    assert out.attrs["flexdata_sync_outcome"]["success"] == 1


def test_required_list_read_with_local_read_failure_is_not_reported_success(tmp_path):
    db, _ = _variant_db(tmp_path, [False])
    out = _required_read(db, ["MCRI"])
    assert "MCRI" in (out.attrs.get("_flexdata_failed_symbols") or {})
    outcome = out.attrs["flexdata_sync_outcome"]
    assert outcome["success"] == 0
    assert outcome["failed"] == 1
    assert outcome["failed_symbols"] == ["MCRI"]


def test_unreadable_variant_path_does_not_abort_required_sync(tmp_path):
    # A path check that cannot stat (permission error) means "not covered", never an exception for the batch.
    db, downloads = _variant_db(tmp_path, [False])
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        with patch.object(db._store, "_symbol_path", lambda *a, **k: locked / "MCRI.parquet"):
            _required_read(db, ["MCRI"])
    finally:
        locked.chmod(0o700)
    assert downloads == [["MCRI"]]


def test_local_read_failure_counts_even_when_rows_for_the_symbol_exist():
    from photondata.core import _attach_sync_outcome
    df = pd.DataFrame({"close": [1.0]},
                      index=pd.MultiIndex.from_tuples([(pd.Timestamp(END), "MCRI")], names=["time", "symbol"]))
    df.attrs["_flexdata_failed_symbols"] = {"MCRI": "corrupt parquet"}
    out = _attach_sync_outcome(df, {"success": 1, "failed": 0, "failed_symbols": [], "failure_reasons": {}},
                               ["MCRI"])
    assert out.attrs["flexdata_sync_outcome"]["failed_symbols"] == ["MCRI"]
    assert out.attrs["flexdata_sync_outcome"]["success"] == 0
