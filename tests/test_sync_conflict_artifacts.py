"""Regression coverage for timestamped sync-conflict parquet artifacts."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from photondata import query as Q
from photondata.core import FlexData
from photondata.storage import ParquetStore


CONFLICT_SUFFIX = ".sync-conflict-20260917-123456-test-device"


def _bars(symbol: str, *, close: float = 100.0, periods: int = 2) -> pd.DataFrame:
    dates = pd.bdate_range("2026-09-14", periods=periods)
    return pd.DataFrame({
        "time": dates,
        "symbol": symbol,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": 1_000.0,
    })


def _write_conflict_file(store: ParquetStore, symbol: str, df: pd.DataFrame, *,
                         source: str = "polygon", timeframe: str = "1d",
                         adjusted: bool = False):
    directory = store._bars_dir(source, timeframe, adjusted)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{symbol}{CONFLICT_SUFFIX}.parquet"
    df.to_parquet(path, index=False)
    return path


def _state_entry(*, adjusted: bool = False) -> dict:
    key = "adjusted" if adjusted else "raw"
    return {
        "1d": {
            key: {
                "last_updated": "2026-09-16",
                "start": "2026-09-14",
                "end": "2026-09-15",
            }
        }
    }


def test_symbol_discovery_and_state_rebuild_ignore_only_recognized_conflicts(tmp_path):
    store = ParquetStore(tmp_path)
    valid_symbols = [
        "BRK.B",
        "BF-B",
        "NQ.n.0",
        "LEGIT.sync-conflict-20260917-12345-device",
    ]
    for symbol in valid_symbols:
        store.write_symbol("polygon", symbol, _bars(symbol), "1d", False)

    conflict_path = _write_conflict_file(store, "ALF", _bars("ALF"))

    assert store.list_symbols("polygon", "1d", False) == sorted(valid_symbols)
    assert set(store.rebuild_state("polygon")) == set(valid_symbols)
    assert conflict_path.exists()


def test_filter_warning_is_one_bounded_summary(tmp_path, caplog):
    store = ParquetStore(tmp_path)
    first = _write_conflict_file(store, "ALF", _bars("ALF"))
    second = _write_conflict_file(store, "BHF", _bars("BHF"))

    with caplog.at_level("WARNING", logger="flexdata"):
        assert store.list_symbols("polygon", "1d", False) == []

    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1
    assert "Ignoring 2 timestamped sync-conflict artifact(s)" in warnings[0]
    assert first.name in warnings[0]
    assert second.name in warnings[0]


def test_conflict_only_file_does_not_satisfy_explicit_canonical_read(tmp_path):
    store = ParquetStore(tmp_path)
    conflict_path = _write_conflict_file(store, "ALF", _bars("ALF"))

    with pytest.raises(FileNotFoundError, match="ALF not found"):
        store.read_symbol("polygon", "ALF", "1d", False)

    assert conflict_path.exists()


def test_wildcard_queries_exclude_conflict_rows_and_core_bars_placeholder(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    canonical = _bars("AAPL", close=100.0)
    conflict = _bars("AAPL", close=999.0, periods=3)
    db._store.write_symbol("polygon", "AAPL", canonical, "1d", False)
    conflict_path = _write_conflict_file(db._store, "AAPL", conflict)
    glob_path = db._store.glob_path("polygon", "1d", False)

    direct = Q.sql(
        glob_path,
        "SELECT count(*) AS rows, count(DISTINCT time) AS dates, max(close) AS max_close FROM data",
    )
    placeholder = db.sql(
        "SELECT count(*) AS rows, max(close) AS max_close FROM read_parquet($bars)",
        source="polygon",
        adjusted=False,
    )

    assert direct.iloc[0].to_dict() == {"rows": 2, "dates": 2, "max_close": 100.0}
    assert placeholder.iloc[0].to_dict() == {"rows": 2, "max_close": 100.0}
    assert conflict_path.exists()


def test_all_conflict_wildcard_is_no_data(tmp_path):
    store = ParquetStore(tmp_path)
    conflict_path = _write_conflict_file(store, "ALF", _bars("ALF"))
    glob_path = store.glob_path("polygon", "1d", False)

    with pytest.raises(FileNotFoundError, match="No parquet files"):
        Q.sql(glob_path, "SELECT * FROM data")
    assert Q.universe_top_n(glob_path, n=1).empty
    assert Q.parquet_columns(glob_path) == set()
    assert conflict_path.exists()


def test_all_conflict_intraday_input_does_not_trip_legacy_schema_guard(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    conflict_path = _write_conflict_file(
        db._store, "ALF", _bars("ALF"), timeframe="5m",
    )

    with pytest.raises(FileNotFoundError, match="No parquet files"):
        db.sql("SELECT * FROM data", timeframe="5m", adjusted=False, source="polygon")

    assert conflict_path.exists()


def test_state_derived_update_ignores_conflict_key_without_erasing_state(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    conflict_symbol = f"ALF{CONFLICT_SUFFIX}".upper()
    state = {
        "AAPL": _state_entry(),
        conflict_symbol: _state_entry(),
    }
    db._store.write_state("polygon", state)
    connector = MagicMock()
    connector.download_bars.return_value = _bars("AAPL", periods=3).tail(1)

    now = pd.Timestamp("2026-09-17 17:00", tz="America/New_York")
    with patch.object(pd.Timestamp, "now", return_value=now), \
         patch.object(db, "_get_connector", return_value=connector):
        result = db.update(source="polygon", use_grouped=False, max_workers=1)

    assert result["success"] == 1
    assert [call.args[0] for call in connector.download_bars.call_args_list] == ["AAPL"]
    assert conflict_symbol in db._store.read_state("polygon")


def test_source_wide_adjusted_refresh_ignores_conflict_state_key(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    conflict_symbol = f"ALF{CONFLICT_SUFFIX}".upper()
    state = {
        "AAPL": _state_entry(adjusted=True),
        conflict_symbol: _state_entry(adjusted=True),
    }
    db._store.write_state("polygon", state)
    connector = MagicMock()

    with patch.object(db, "_get_connector", return_value=connector), \
         patch.object(db, "_diff_detect_changed_symbols", return_value=[]) as diff_detect:
        result = db.refresh_adjusted(sources="polygon", force=True)

    assert result["polygon"] == {"status": "ok", "refreshed": 0, "checked": 1}
    assert diff_detect.call_args.args[2] == ["AAPL"]
    assert conflict_symbol in db._store.read_state("polygon")


def test_futures_automatic_update_ignores_conflict_only_state(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    conflict_symbol = f"NQ{CONFLICT_SUFFIX}".upper()
    db._store.write_state("databento/futures", {conflict_symbol: _state_entry()})

    with patch.object(db, "_get_connector") as get_connector:
        result = db.update_futures()

    assert result == {"success": 0, "failed": 0, "failed_symbols": []}
    get_connector.assert_not_called()
    assert conflict_symbol in db._store.read_state("databento/futures")


def test_futures_contract_resolution_ignores_conflict_only_state(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    conflict_symbol = f"NQ{CONFLICT_SUFFIX}".upper()
    db._store.write_state("databento/futures", {conflict_symbol: _state_entry()})

    class _FakeDatabentoConnector:
        pass

    connector = _FakeDatabentoConnector()
    with patch(
        "photondata.connectors.databento.DatabentoConnector",
        _FakeDatabentoConnector,
    ), patch.object(db, "_get_connector", return_value=connector):
        result = db.resolve_futures_contracts()

    assert result == {}
    assert conflict_symbol in db._store.read_state("databento/futures")


def test_crypto_automatic_update_ignores_conflict_only_state(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    conflict_symbol = f"BTCUSDT{CONFLICT_SUFFIX}".upper()
    db._store.write_state("binance/crypto", {conflict_symbol: _state_entry()})
    connector = MagicMock()

    with patch(
        "photondata.connectors.binance_vision.BinanceVisionConnector",
        return_value=connector,
    ):
        result = db.update_crypto(ccxt=False)

    assert result == {"success": 0, "failed": 0, "failed_symbols": []}
    connector.download_klines_chunked.assert_not_called()
    assert conflict_symbol in db._store.read_state("binance/crypto")
