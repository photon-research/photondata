"""Realtime snapshot merge and require-mode outcome regressions."""
import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest

import photondata


def _today():
    return pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)


def _hist_multi():
    today = _today()
    idx = pd.MultiIndex.from_tuples(
        [(today - pd.Timedelta(days=1), "AAPL"), (today - pd.Timedelta(days=1), "MSFT"),
         (today, "AAPL"), (today, "MSFT")],
        names=["time", "symbol"],
    )
    return pd.DataFrame({"open": 1.0, "close": 1.0}, index=idx)


def _seed_daily(db, symbols):
    yesterday = _today() - pd.Timedelta(days=1)
    for symbol in symbols:
        db._store.write_symbol(
            "alpaca",
            symbol,
            pd.DataFrame(
                {
                    "time": [yesterday],
                    "open": [1.0],
                    "high": [1.0],
                    "low": [1.0],
                    "close": [1.0],
                    "volume": [1.0],
                }
            ),
            "1d",
            False,
        )


def _successful_sync(symbols):
    return {
        "success": len(symbols),
        "failed": 0,
        "failed_symbols": [],
        "failure_reasons": {},
    }


def test_partial_snapshot_preserves_omitted_symbols_today_row():
    fd = photondata.FlexData.__new__(photondata.FlexData)
    rt = pd.DataFrame({"time": [_today()], "symbol": ["AAPL"], "open": [2.0], "close": [2.0]})

    merged = fd._merge_realtime(_hist_multi(), rt, single=False, syms=["AAPL", "MSFT"])

    symbols_today = merged.loc[
        merged.index.get_level_values("time") == _today()
    ].index.get_level_values("symbol").tolist()
    assert sorted(symbols_today) == ["AAPL", "MSFT"]
    # AAPL's today row is the realtime one (wins over historical)
    assert merged.loc[(_today(), "AAPL"), "close"] == 2.0
    # MSFT's historical today row survived untouched
    assert merged.loc[(_today(), "MSFT"), "close"] == 1.0


def test_covered_symbol_today_row_is_replaced_not_duplicated():
    fd = photondata.FlexData.__new__(photondata.FlexData)
    rt = pd.DataFrame({"time": [_today()], "symbol": ["AAPL"], "open": [2.0], "close": [2.0]})

    merged = fd._merge_realtime(_hist_multi(), rt, single=False, syms=["AAPL", "MSFT"])

    assert not merged.index.duplicated().any()


def test_crypto_partial_snapshot_preserves_omitted_symbols_today_row():
    fd = photondata.FlexData.__new__(photondata.FlexData)
    rt = pd.DataFrame(
        {"time": [_today()], "symbol": ["AAPL"], "open": [2.0], "close": [2.0]}
    )

    merged = fd._merge_crypto_realtime(
        _hist_multi(), rt, single=False, syms=["AAPL", "MSFT"]
    )

    symbols_today = merged.loc[
        merged.index.get_level_values("time") == _today()
    ].index.get_level_values("symbol").tolist()
    assert sorted(symbols_today) == ["AAPL", "MSFT"]
    assert merged.loc[(_today(), "AAPL"), "close"] == 2.0
    assert merged.loc[(_today(), "MSFT"), "close"] == 1.0


def test_snapshot_error_warns_and_default_mode_proceeds(tmp_path, monkeypatch, caplog):
    db = photondata.FlexData(str(tmp_path), show_progress=False)
    _seed_daily(db, ["AAPL"])
    connector = MagicMock()
    connector.snapshot.side_effect = RuntimeError("feed entitlement denied")
    monkeypatch.setattr(db, "_get_connector", lambda source: connector)
    monkeypatch.setattr(db, "_ensure_data", lambda *args, **kwargs: None)
    monkeypatch.setattr(db, "_should_fetch_realtime", lambda end: True)

    with caplog.at_level(logging.WARNING, logger="flexdata"):
        result = db.get(
            "AAPL", source="alpaca", adjusted=False, sync=True, realtime=True
        )

    assert not result.empty
    assert "flexdata_sync_outcome" not in result.attrs
    assert "Realtime snapshot failed: RuntimeError: feed entitlement denied" in caplog.text


def test_snapshot_error_is_reported_as_require_mode_request_failure(
    tmp_path, monkeypatch
):
    db = photondata.FlexData(str(tmp_path), show_progress=False)
    _seed_daily(db, ["AAPL"])
    connector = MagicMock()
    snapshot_error = pd.DataFrame()
    snapshot_error.attrs["_flexdata_snapshot_error"] = (
        "RuntimeError: feed entitlement denied"
    )
    connector.snapshot.return_value = snapshot_error
    monkeypatch.setattr(db, "_get_connector", lambda source: connector)
    monkeypatch.setattr(
        db, "_ensure_data", lambda *args, **kwargs: _successful_sync(["AAPL"])
    )
    monkeypatch.setattr(db, "_should_fetch_realtime", lambda end: True)

    result = db.get(
        "AAPL", source="alpaca", adjusted=False, sync="require", realtime=True
    )

    assert result.attrs["flexdata_sync_outcome"] == {
        "success": 1,
        "failed": 0,
        "failed_symbols": [],
        "failure_reasons": {},
        "request_failures": [
            {
                "kind": "snapshot_error",
                "detail": "RuntimeError: feed entitlement denied",
            }
        ],
        "served_stale": [],
    }


def test_symbol_absent_from_successful_snapshot_keeps_require_outcome_unchanged(
    tmp_path, monkeypatch
):
    db = photondata.FlexData(str(tmp_path), show_progress=False)
    _seed_daily(db, ["AAPL", "MSFT"])
    connector = MagicMock()
    connector.snapshot.return_value = pd.DataFrame(
        {
            "time": [_today()],
            "symbol": ["AAPL"],
            "open": [2.0],
            "high": [2.0],
            "low": [2.0],
            "close": [2.0],
            "volume": [2.0],
        }
    )
    monkeypatch.setattr(db, "_get_connector", lambda source: connector)
    monkeypatch.setattr(
        db,
        "_ensure_data",
        lambda *args, **kwargs: _successful_sync(["AAPL", "MSFT"]),
    )
    monkeypatch.setattr(db, "_should_fetch_realtime", lambda end: True)

    result = db.get(
        ["AAPL", "MSFT"],
        source="alpaca",
        adjusted=False,
        sync="require",
        realtime=True,
    )

    assert result.attrs["flexdata_sync_outcome"] == {
        "success": 2,
        "failed": 0,
        "failed_symbols": [],
        "failure_reasons": {},
        "served_stale": [],
    }


def test_stale_snapshot_symbol_is_distinct_from_genuine_absence(
    tmp_path, monkeypatch
):
    db = photondata.FlexData(str(tmp_path), show_progress=False)
    _seed_daily(db, ["AAPL", "MSFT"])
    snapshot = pd.DataFrame({
        "time": [_today()], "symbol": ["MSFT"],
        "open": [2.0], "high": [2.0], "low": [2.0], "close": [2.0],
        "volume": [1.0],
    })
    snapshot.attrs["_flexdata_failed_symbols"] = {
        "AAPL": "stale snapshot bar: vendor session 2026-08-13, expected 2026-08-14"
    }
    connector = MagicMock()
    connector.snapshot.return_value = snapshot
    monkeypatch.setattr(db, "_get_connector", lambda source: connector)
    monkeypatch.setattr(
        db, "_ensure_data", lambda symbols, **kwargs: _successful_sync(symbols)
    )
    monkeypatch.setattr(db, "_should_fetch_realtime", lambda end: True)

    result = db.get(
        ["AAPL", "MSFT"], source="alpaca", adjusted=False,
        sync="require", realtime=True,
    )

    outcome = result.attrs["flexdata_sync_outcome"]
    assert outcome["failed_symbols"] == ["AAPL"]
    assert outcome["failure_reasons"]["AAPL"].startswith("stale snapshot bar")
    assert outcome["served_stale"] == ["AAPL"]


def _merge_inputs(stacked):
    today = _today()
    yesterday = today - pd.Timedelta(days=1)
    row = {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}
    live = pd.DataFrame([{**row, "time": today, "symbol": "AAPL"}])
    if stacked:
        index = pd.MultiIndex.from_tuples(
            [(yesterday, "AAPL"), (yesterday, "MSFT")], names=["time", "symbol"]
        )
        return pd.DataFrame([row, row], index=index), live
    return pd.DataFrame([row], index=pd.DatetimeIndex([yesterday], name="time")), live


@pytest.mark.parametrize("single", [True, False])
def test_merge_keeps_the_failure_notes_of_the_historical_read(tmp_path, single):
    db = photondata.FlexData(str(tmp_path), show_progress=False)
    historical, live = _merge_inputs(stacked=not single)
    outcome = {"failed": 1, "failed_symbols": ["MSFT"],
               "failure_reasons": {"MSFT": "refresh failed"}}
    historical.attrs["flexdata_sync_outcome"] = outcome
    historical.attrs["_flexdata_failed_symbols"] = {"MSFT": "not found"}

    merged = db._merge_realtime(
        historical, live, single=single, syms=["AAPL"] if single else ["AAPL", "MSFT"]
    )

    assert len(merged) == (2 if single else 3)
    assert merged.attrs["flexdata_sync_outcome"] == outcome
    assert merged.attrs["_flexdata_failed_symbols"] == {"MSFT": "not found"}
