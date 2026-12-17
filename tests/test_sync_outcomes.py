"""Require-mode outcome reporting and legacy sync-path regressions."""

import logging
from unittest.mock import patch

import pandas as pd
import pandas.testing as pdt
import pytest

from photondata import SyncUnavailable
from photondata.connectors.base import BaseConnector
from photondata.core import FlexData


def _bars(symbol: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-08-01 14:30:00", "2026-08-01 14:35:00"]),
            "symbol": symbol,
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [10.0, 20.0],
        }
    )


class _Connector(BaseConnector):
    api_key = "test"

    def __init__(self, failures=None):
        self.failures = failures or {}

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        failure = self.failures.get(symbol)
        if failure is not None:
            raise failure
        return _bars(symbol)

    def list_symbols(self, **kwargs):
        return []


class _DiagnosticConnector(BaseConnector):
    def download_bars(self, symbol, timeframe, start, end, adjusted):
        if symbol == "MSFT":
            frame = pd.DataFrame()
            frame.attrs["_flexdata_failed_symbols"] = {
                "MSFT": "RuntimeError: provider timeout"
            }
            return frame
        return _bars(symbol)

    def list_symbols(self, **kwargs):
        return []


def _seed_stale_raw(db: FlexData, symbols):
    state = {}
    for symbol in symbols:
        db._store.write_symbol("polygon", symbol, _bars(symbol), "5m", False)
        state[symbol] = {
            "5m": {
                "raw": {
                    "last_updated": "2020-01-01",
                    "start": "2026-08-01 14:30:00",
                    "end": "2020-01-01 14:35:00",
                }
            }
        }
    db._store.set_intraday_time_basis_utc("polygon")
    db._store.write_state("polygon", state)


def test_require_raises_sync_unavailable_without_credentials(tmp_path, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_stale_raw(db, ["AAPL"])

    with caplog.at_level(logging.WARNING, logger="flexdata"), patch.object(
        db, "_has_api_credentials", return_value=False
    ):
        with pytest.raises(SyncUnavailable):
            db.get(
                "AAPL",
                timeframe="5m",
                adjusted=False,
                realtime=False,
                sync="require",
            )

    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 0


def test_require_raises_sync_unavailable_when_connector_import_fails(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_stale_raw(db, ["AAPL"])

    with patch.object(db, "_get_connector", side_effect=ImportError("connector missing")):
        with pytest.raises(SyncUnavailable):
            db.get(
                "AAPL",
                timeframe="5m",
                adjusted=False,
                realtime=False,
                sync="require",
            )


def test_default_missing_credentials_keeps_frame_content_shape_and_one_warning(tmp_path, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_stale_raw(db, ["AAPL"])
    expected = db.get(
        "AAPL", source="polygon", timeframe="5m", adjusted=False, session="full", realtime=False, sync=False
    )

    with caplog.at_level(logging.WARNING, logger="flexdata"), patch.object(
        db, "_has_api_credentials", return_value=False
    ):
        actual = db.get(
            "AAPL", source="polygon", timeframe="5m", adjusted=False, session="full", realtime=False, sync=True
        )

    pdt.assert_frame_equal(actual, expected)
    assert type(actual) is type(expected)
    assert "flexdata_sync_outcome" not in actual.attrs
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1


def test_default_missing_credentials_keeps_missing_data_exception_type(tmp_path, caplog):
    db = FlexData(str(tmp_path), show_progress=False)

    with caplog.at_level(logging.WARNING, logger="flexdata"), patch.object(
        db, "_has_api_credentials", return_value=False
    ):
        with pytest.raises(FileNotFoundError):
            db.get(
                "AAPL", timeframe="5m", adjusted=False, realtime=False, sync=True
            )

    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1


def test_require_partial_failure_warns_once_and_reports_served_stale(tmp_path, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_stale_raw(db, ["AAPL", "MSFT"])
    connector = _Connector({"MSFT": RuntimeError("provider timeout")})

    with caplog.at_level(logging.WARNING, logger="flexdata"), patch(
        "photondata.core.get_connector", return_value=connector
    ):
        result = db.get(
            ["AAPL", "MSFT"], source="polygon",
            timeframe="5m",
            adjusted=False,
            session="full",
            realtime=False,
            sync="require",
        )

    assert set(result.index.get_level_values("symbol")) == {"AAPL", "MSFT"}
    assert result.attrs["flexdata_sync_outcome"] == {
        "success": 1,
        "failed": 1,
        "failed_symbols": ["MSFT"],
        "failure_reasons": {"MSFT": "RuntimeError: provider timeout"},
        "served_stale": ["MSFT"],
    }
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1


def test_default_partial_failure_keeps_frame_and_result_metadata_unchanged(tmp_path, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_stale_raw(db, ["AAPL", "MSFT"])
    expected = db.get(
        ["AAPL", "MSFT"], source="polygon",
        timeframe="5m",
        adjusted=False,
        session="full",
        realtime=False,
        sync=False,
    )
    connector = _Connector({"MSFT": RuntimeError("provider timeout")})

    with caplog.at_level(logging.WARNING, logger="flexdata"), patch(
        "photondata.core.get_connector", return_value=connector
    ):
        actual = db.get(
            ["AAPL", "MSFT"], source="polygon",
            timeframe="5m",
            adjusted=False,
            session="full",
            realtime=False,
            sync=True,
        )

    pdt.assert_frame_equal(actual, expected)
    assert "flexdata_sync_outcome" not in actual.attrs
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1


def test_update_consumes_connector_diagnostic_and_keeps_healthy_symbol(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_stale_raw(db, ["AAPL", "MSFT"])

    with patch("photondata.core.get_connector", return_value=_DiagnosticConnector()):
        result = db.update(
            ["AAPL", "MSFT"], timeframe="5m", source="polygon",
            use_grouped=False, detailed=True,
        )

    assert result["success"] == 1
    assert result["failed"] == 1
    assert result["failed_symbols"] == ["MSFT"]
    assert result["failure_reasons"] == {
        "MSFT": "RuntimeError: provider timeout"
    }
