"""Require-mode raw bootstrap and opt-in detailed-result regressions."""

import logging
from unittest.mock import patch

import pandas as pd

from photondata.connectors.base import BaseConnector
from photondata.core import FlexData


def _bars(symbol: str, *, start: str = "2026-08-10 14:30:00") -> pd.DataFrame:
    times = pd.date_range(start, periods=2, freq="5min")
    return pd.DataFrame(
        {
            "time": times,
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
        self.calls = []

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.calls.append((symbol, timeframe, adjusted))
        failure = self.failures.get(symbol)
        if failure is not None:
            raise failure
        return _bars(symbol)

    def list_symbols(self, **kwargs):
        return []


def _seed_intraday(db: FlexData, symbol: str, *, adjusted: bool, stale: bool = False):
    frame = _bars(symbol, start="2026-08-01 14:30:00")
    db._store.write_symbol("polygon", symbol, frame, "5m", adjusted)
    db._store.set_intraday_time_basis_utc("polygon")
    end = "2020-01-01 14:35:00" if stale else "2099-01-01 14:35:00"
    variant = "adjusted" if adjusted else "raw"
    state = db._store.read_state("polygon")
    state.setdefault(symbol, {}).setdefault("5m", {})[variant] = {
        "last_updated": "2026-08-13",
        "start": "2026-08-01 14:30:00",
        "end": end,
    }
    db._store.write_state("polygon", state)


def test_require_bootstraps_missing_exact_raw_intraday_variant(tmp_path, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_intraday(db, "AAPL", adjusted=True)
    connector = _Connector()

    with caplog.at_level(logging.INFO, logger="flexdata"), patch(
        "photondata.core.get_connector", return_value=connector
    ):
        result = db.get(
            "AAPL", source="polygon",
            timeframe="5m",
            adjusted=False,
            session="full",
            realtime=False,
            sync="require",
        )

    assert not result.empty
    assert connector.calls == [("AAPL", "5m", False)]
    assert db._store._symbol_path("polygon", "5m", False, "AAPL").exists()
    assert result.attrs["flexdata_sync_outcome"] == {
        "success": 1,
        "failed": 0,
        "failed_symbols": [],
        "failure_reasons": {},
        "served_stale": [],
    }
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 0


def test_default_missing_raw_behavior_keeps_exception_and_warning_count(tmp_path, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_intraday(db, "AAPL", adjusted=True)
    connector = _Connector()

    with caplog.at_level(logging.WARNING, logger="flexdata"), patch(
        "photondata.core.get_connector", return_value=connector
    ):
        try:
            db.get(
                "AAPL", source="polygon",
                timeframe="5m",
                adjusted=False,
                session="full",
                realtime=False,
                sync=True,
            )
        except Exception as exc:
            caught = exc
        else:  # pragma: no cover - documents the legacy exception contract
            raise AssertionError("missing raw data must still raise")

    assert type(caught) is FileNotFoundError
    assert connector.calls == []
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 0


def test_download_detailed_adds_reasons_without_changing_default_shape(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    connector = _Connector({"FAIL": RuntimeError("provider timeout")})

    with patch("photondata.core.get_connector", return_value=connector):
        default = db.download("FAIL", timeframe="5m")
        detailed = db.download("FAIL", timeframe="5m", detailed=True)

    assert default == {"success": 0, "failed": 1, "failed_symbols": ["FAIL"]}
    assert detailed == {
        "success": 0,
        "failed": 1,
        "failed_symbols": ["FAIL"],
        "failure_reasons": {"FAIL": "RuntimeError: provider timeout"},
    }


def test_update_detailed_adds_reasons_without_changing_default_shape(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_intraday(db, "FAIL", adjusted=False, stale=True)
    connector = _Connector({"FAIL": RuntimeError("provider timeout")})

    with patch("photondata.core.get_connector", return_value=connector):
        default = db.update("FAIL", source="polygon", timeframe="5m")
        detailed = db.update("FAIL", source="polygon", timeframe="5m", detailed=True)

    assert default == {"success": 0, "failed": 1, "failed_symbols": ["FAIL"]}
    assert detailed == {
        "success": 0,
        "failed": 1,
        "failed_symbols": ["FAIL"],
        "failure_reasons": {"FAIL": "RuntimeError: provider timeout"},
    }
