"""Integration-style tests for key end-to-end behavior."""
from pathlib import Path
import pandas as pd
import pytest
from photondata.core import FlexData


def _daily(symbol: str, close: float, dt: str, volume: float = 1_000.0) -> pd.DataFrame:
    return pd.DataFrame({
        "time": [pd.Timestamp(dt)],
        "symbol": [symbol],
        "open": [close],
        "high": [close],
        "low": [close],
        "close": [close],
        "volume": [volume],
    })


def _intraday(symbol: str, day: str) -> pd.DataFrame:
    # Intraday storage contract: UTC tz-naive. Treat test timestamps as ET session times.
    t0 = pd.Timestamp(f"{day} 10:00:00").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    t1 = pd.Timestamp(f"{day} 11:00:00").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    return pd.DataFrame({
        "time": [t0, t1],
        "symbol": [symbol, symbol],
        "open": [9.0, 10.0],
        "high": [11.0, 12.0],
        "low": [8.0, 9.0],
        "close": [10.0, 11.0],
        "volume": [100.0, 120.0],
    })


def test_intraday_adjustment_ratio(tmp_path):
    db = FlexData(str(tmp_path))
    store = db._store
    sym = "AAPL"
    day = "2024-01-02"
    store.write_symbol("polygon", sym, _daily(sym, close=10.0, dt=day), "1d", False)
    store.write_symbol("polygon", sym, _daily(sym, close=20.0, dt=day), "1d", True)
    store.write_symbol("polygon", sym, _intraday(sym, day), "1h", False)
    store.set_intraday_time_basis_utc("polygon")
    out = db.get(sym, timeframe="1h", adjusted=True, source="polygon", sync=False)
    assert out["close"].tolist() == [20.0, 22.0]
    assert out["open"].tolist() == [18.0, 20.0]
    assert out["volume"].tolist() == [100.0, 120.0]


def test_intraday_adjustment_requires_daily(tmp_path):
    db = FlexData(str(tmp_path))
    sym = "AAPL"
    db._store.write_symbol("polygon", sym, _intraday(sym, "2024-01-02"), "1h", False)
    db._store.set_intraday_time_basis_utc("polygon")
    with pytest.raises(FileNotFoundError, match="Daily adjusted\\+raw data required"):
        db.get(sym, timeframe="1h", adjusted=True, source="polygon", sync=False)


def test_intraday_adjustment_no_cross_day_ratio_fill(tmp_path):
    db = FlexData(str(tmp_path))
    store = db._store
    sym = "AAPL"
    store.write_symbol("polygon", sym, _daily(sym, close=10.0, dt="2024-01-02"), "1d", False)
    store.write_symbol("polygon", sym, _daily(sym, close=20.0, dt="2024-01-02"), "1d", True)
    intraday = pd.concat([_intraday(sym, "2024-01-02"), _intraday(sym, "2024-01-03")], ignore_index=True)
    store.write_symbol("polygon", sym, intraday, "1h", False)
    store.set_intraday_time_basis_utc("polygon")
    out = db.get(sym, timeframe="1h", adjusted=True, source="polygon", sync=False)
    out_0202 = out.loc["2024-01-02"]
    out_0203 = out.loc["2024-01-03"]
    assert out_0202["close"].tolist() == [20.0, 22.0]
    assert out_0203["close"].isna().all()


def test_rebuild_state_after_deletion(tmp_path):
    db = FlexData(str(tmp_path))
    store = db._store
    sym = "MSFT"
    store.write_symbol("polygon", sym, _daily(sym, close=100.0, dt="2024-01-03"), "1d", True)
    store.write_symbol("polygon", sym, _daily(sym, close=95.0, dt="2024-01-03"), "1d", False)
    state_path = store._state_path("polygon")
    if state_path.exists():
        state_path.unlink()
    rebuilt = store.rebuild_state("polygon")
    assert sym in rebuilt
    assert "1d" in rebuilt[sym]
    assert "adjusted" in rebuilt[sym]["1d"]
    assert "raw" in rebuilt[sym]["1d"]
    store.write_state("polygon", rebuilt)
    restored = store.read_state("polygon")
    assert sym in restored
