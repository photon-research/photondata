from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from photondata.connectors.base import BaseConnector
from photondata.core import FlexData


AUCTION_STORAGE_COLUMNS = [
    "time",
    "symbol",
    "open_auction",
    "close_auction",
    "open_auction_volume",
    "close_auction_volume",
    "open_auction_ts",
    "close_auction_ts",
    "open_auction_exchange",
    "close_auction_exchange",
    "open_auction_condition",
    "close_auction_condition",
    "open_auction_flags",
    "close_auction_flags",
    "open_auction_candidate_count",
    "close_auction_candidate_count",
]


def _seed_daily_pair(db: FlexData, symbol: str, closes: list[float], *, start: str = "2024-01-02", ratio: float = 2.0):
    dates = pd.bdate_range(start, periods=len(closes), freq="B")
    raw = pd.DataFrame(
        {
            "time": dates,
            "symbol": symbol,
            "open": [value - 1 for value in closes],
            "high": [value + 1 for value in closes],
            "low": [value - 2 for value in closes],
            "close": closes,
            "volume": [1_000.0 + idx * 100 for idx in range(len(closes))],
        }
    )
    adjusted = raw.copy()
    for column in ("open", "high", "low", "close"):
        adjusted[column] = adjusted[column] * ratio
    db._store.write_symbol("alpaca", symbol, raw, "1d", False)
    db._store.write_symbol("alpaca", symbol, adjusted, "1d", True)
    return raw, adjusted


def _write_auction_cache(db: FlexData, symbol: str, rows: list[dict], *, complete_through: str | None = None):
    source_root = Path(db.path) / "alpaca"
    raw_dir = source_root / "auctions" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).copy()
    if frame.empty:
        frame = pd.DataFrame(columns=AUCTION_STORAGE_COLUMNS)
    for column in AUCTION_STORAGE_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame["symbol"] = symbol
    frame["time"] = pd.to_datetime(frame["time"]).dt.normalize()
    frame = frame[AUCTION_STORAGE_COLUMNS].sort_values("time")
    frame.to_parquet(raw_dir / f"{symbol}.parquet", index=False)

    state_path = source_root / "auction_state.json"
    state = {}
    if state_path.exists():
        with open(state_path) as handle:
            state = json.load(handle) or {}
    state[symbol] = {
        "last_updated": "2026-05-17",
        "complete_through": complete_through or str(frame["time"].max().date()),
    }
    with open(state_path, "w") as handle:
        json.dump(state, handle, indent=2)


def _seed_update_state(db: FlexData, symbol: str, *, start: str, end: str):
    state = {
        symbol: {
            "1d": {
                "adjusted": {"start": start, "end": end, "last_updated": end},
                "raw": {"start": start, "end": end, "last_updated": end},
            }
        }
    }
    db._store.write_state("alpaca", state)


class _SimpleAlpacaConnector(BaseConnector):
    def __init__(self, data: pd.DataFrame | None = None):
        self._data = data
        self.feed = "sip"
        self.api_key = "key"
        self._secret_key = "secret"
        self.download_primary_auction_daily = MagicMock()

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        if self._data is not None:
            out = self._data.copy()
            out["symbol"] = symbol
            return out
        dates = pd.bdate_range("2024-01-02", periods=3, freq="B")
        close = [10.0, 11.0, 12.0]
        return pd.DataFrame(
            {
                "time": dates,
                "symbol": symbol,
                "open": [value - 1 for value in close],
                "high": [value + 1 for value in close],
                "low": [value - 2 for value in close],
                "close": close,
                "volume": [1_000.0, 1_100.0, 1_200.0],
            }
        )

    def list_symbols(self, market="stocks", type="CS"):
        return []


def test_default_get_ignores_existing_auction_cache_and_does_not_import_module(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _, adjusted = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    _write_auction_cache(
        db,
        "AAPL",
        [
            {
                "time": adjusted["time"].iloc[0],
                "open_auction": 100.0,
                "close_auction": 101.0,
                "open_auction_volume": 10.0,
                "close_auction_volume": 11.0,
            }
        ],
    )
    sys.modules.pop("photondata.connectors.alpaca_auctions", None)
    out = db.get("AAPL", source="alpaca", timeframe="1d", adjusted=True, realtime=False, sync=False)
    assert "open_auction" not in out.columns
    assert "photondata.connectors.alpaca_auctions" not in sys.modules
    assert db._store.list_timeframes("alpaca") == ["1d"]


def test_default_get_keeps_auction_source_opts_inert(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    sys.modules.pop("photondata.connectors.alpaca_auctions", None)
    out = db.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        adjusted=True,
        realtime=False,
        sync=False,
        source_opts={"auction_strict": True, "auction_include_diagnostics": True},
    )
    assert "open_auction" not in out.columns
    assert "photondata.connectors.alpaca_auctions" not in sys.modules


def test_get_true_auction_prices_joins_local_cache_and_adjusts(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, adjusted = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    _write_auction_cache(
        db,
        "AAPL",
        [
            {
                "time": raw["time"].iloc[0],
                "open_auction": 7.0,
                "close_auction": 8.0,
                "open_auction_volume": 100.0,
                "close_auction_volume": 200.0,
            }
        ],
    )
    out = db.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        adjusted=True,
        realtime=False,
        sync=False,
        get_true_open_close_auction_prices=True,
    )
    first_date = adjusted["time"].iloc[0]
    assert out.loc[first_date, "open_auction"] == 14.0
    assert out.loc[first_date, "close_auction"] == 16.0
    assert out.loc[first_date, "open_auction_volume"] == 100.0
    assert "open_auction_ts" not in out.columns


def test_swap_uses_available_side_and_final_projection_respects_requested_columns(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    _write_auction_cache(
        db,
        "AAPL",
        [
            {
                "time": raw["time"].iloc[0],
                "open_auction": 77.0,
                "close_auction": pd.NA,
                "open_auction_volume": 10.0,
                "close_auction_volume": pd.NA,
            }
        ],
    )
    swapped = db.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        adjusted=False,
        realtime=False,
        sync=False,
        get_true_open_close_auction_prices=True,
        swap_open_close_with_true_auction_prices=True,
    )
    first_date = raw["time"].iloc[0]
    assert swapped.loc[first_date, "open"] == 77.0
    assert swapped.loc[first_date, "close"] == raw.loc[0, "close"]
    projected = db.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        adjusted=False,
        realtime=False,
        sync=False,
        get_true_open_close_auction_prices=True,
        swap_open_close_with_true_auction_prices=True,
        columns=["open_auction"],
    )
    assert list(projected.columns) == ["open_auction"]


def test_invalid_auction_request_surfaces_clear_value_errors(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="source='alpaca'"):
        db.get("AAPL", source="polygon", timeframe="1d", sync=False, get_true_open_close_auction_prices=True)
    with pytest.raises(ValueError, match="timeframe='1d'"):
        db.get("AAPL", source="alpaca", timeframe="5m", sync=False, get_true_open_close_auction_prices=True)


def test_sync_true_without_credentials_skips_auction_network_and_uses_local_cache_only(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    fake_connector = _SimpleAlpacaConnector()
    fake_connector.download_primary_auction_daily = MagicMock()
    with patch.object(db, "_has_api_credentials", return_value=False), patch.object(db, "_get_connector", return_value=fake_connector):
        out = db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=True,
            get_true_open_close_auction_prices=True,
        )
    fake_connector.download_primary_auction_daily.assert_not_called()
    assert "open_auction" in out.columns
    assert out["open_auction"].isna().all()


def test_sync_true_without_credentials_logs_local_cache_only_warning(caplog, tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    fake_connector = _SimpleAlpacaConnector()
    with caplog.at_level(logging.WARNING, logger="flexdata"), patch.object(db, "_has_api_credentials", return_value=False), patch.object(db, "_get_connector", return_value=fake_connector):
        db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=True,
            get_true_open_close_auction_prices=True,
        )
    assert any("local auction cache only" in record.message for record in caplog.records)


def test_sync_false_never_downloads_auction_network_and_returns_nan_without_cache(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    fake_connector = _SimpleAlpacaConnector()
    fake_connector.download_primary_auction_daily = MagicMock()
    with patch.object(db, "_get_connector", return_value=fake_connector):
        out = db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=False,
            get_true_open_close_auction_prices=True,
        )
    fake_connector.download_primary_auction_daily.assert_not_called()
    assert out["open_auction"].isna().all()


def test_sync_true_runs_bar_sync_before_auction_backfill_and_writes_separate_state(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    call_order = []
    fake_connector = _SimpleAlpacaConnector()

    def _fake_ensure_data(*args, **kwargs):
        call_order.append("ensure_data")

    def _fake_download(symbols, start, end, **kwargs):
        call_order.append("download_primary_auction_daily")
        return {
            "daily": pd.DataFrame(
                {
                    "time": [raw["time"].iloc[0]],
                    "symbol": ["AAPL"],
                    "open_auction": [77.0],
                    "close_auction": [88.0],
                    "open_auction_volume": [100.0],
                    "close_auction_volume": [200.0],
                }
            ),
            "processed_symbols": ["AAPL"],
            "coverage_updates": {"AAPL": pd.Timestamp(raw["time"].iloc[0])},
        }

    fake_connector.download_primary_auction_daily.side_effect = _fake_download
    with patch.object(db, "_ensure_data", side_effect=_fake_ensure_data), patch.object(db, "_get_connector", return_value=fake_connector), patch.object(db, "_has_api_credentials", return_value=True):
        out = db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=True,
            get_true_open_close_auction_prices=True,
        )
    assert call_order[:2] == ["ensure_data", "download_primary_auction_daily"]
    assert out.loc[raw["time"].iloc[0], "open_auction"] == 77.0
    assert (Path(db.path) / "alpaca" / "auction_state.json").exists()
    assert not (Path(db.path) / "alpaca" / "state.json").exists()


def test_strict_mode_raises_for_missing_requested_auction_side(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    _write_auction_cache(
        db,
        "AAPL",
        [{"time": raw["time"].iloc[0], "open_auction": 77.0, "open_auction_volume": 10.0}],
    )
    with pytest.raises(ValueError, match="close_auction"):
        db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=False,
            get_true_open_close_auction_prices=True,
            columns=["close_auction"],
            source_opts={"auction_strict": True},
        )


def test_current_day_adjusted_realtime_row_does_not_join_or_swap_auction_prices(monkeypatch, tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 60.0], start="2024-01-02")
    _write_auction_cache(
        db,
        "AAPL",
        [
            {
                "time": pd.Timestamp("2024-01-03"),
                "open_auction": 70.0,
                "close_auction": 80.0,
                "open_auction_volume": 10.0,
                "close_auction_volume": 10.0,
            }
        ],
        complete_through="2024-01-03",
    )
    fixed_now = pd.Timestamp("2024-01-03 12:00:00", tz="US/Eastern")

    def _fake_now(tz=None):
        if tz is None:
            return fixed_now.tz_localize(None)
        return fixed_now.tz_convert(tz)

    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))
    with patch.object(
        db,
        "_fetch_realtime_candle",
        return_value=pd.DataFrame(
            {
                "time": [pd.Timestamp("2024-01-03")],
                "symbol": ["AAPL"],
                "open": [50.0],
                "high": [61.0],
                "low": [49.0],
                "close": [60.0],
                "volume": [1_500.0],
            }
        ),
    ):
        out = db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=True,
            realtime=True,
            sync=False,
            get_true_open_close_auction_prices=True,
            swap_open_close_with_true_auction_prices=True,
        )
    today = pd.Timestamp("2024-01-03")
    assert pd.isna(out.loc[today, "open_auction"])
    assert out.loc[today, "open"] == 50.0


def test_warning_summary_logs_once_for_large_diffs(caplog, tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    _write_auction_cache(
        db,
        "AAPL",
        [{
            "time": raw["time"].iloc[0],
            "open_auction": 100.0,
            "close_auction": 120.0,
            "open_auction_volume": 10.0,
            "close_auction_volume": 20.0,
        }],
    )
    with caplog.at_level(logging.WARNING, logger="flexdata"), patch.object(db, "_get_connector", return_value=_SimpleAlpacaConnector()):
        db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=False,
            get_true_open_close_auction_prices=True,
        )
    warnings = [record.message for record in caplog.records if record.message.startswith("Alpaca auctions:")]
    assert len(warnings) == 1
    assert "warn_open=1" in warnings[0]
    assert "warn_close=1" in warnings[0]


def test_include_diagnostics_keeps_metadata_and_diff_columns(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    _write_auction_cache(
        db,
        "AAPL",
        [{
            "time": raw["time"].iloc[0],
            "open_auction": 12.0,
            "close_auction": 13.0,
            "open_auction_volume": 10.0,
            "close_auction_volume": 20.0,
            "open_auction_ts": pd.Timestamp("2024-01-02T14:30:00Z"),
            "close_auction_ts": pd.Timestamp("2024-01-02T21:00:00Z"),
            "open_auction_exchange": "Q",
            "close_auction_exchange": "Q",
            "open_auction_condition": "Q",
            "close_auction_condition": "M",
        }],
    )
    with patch.object(db, "_get_connector", return_value=_SimpleAlpacaConnector()):
        out = db.get(
            "AAPL",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=False,
            get_true_open_close_auction_prices=True,
            source_opts={"auction_include_diagnostics": True},
        )
    assert "open_auction_ts" in out.columns
    assert "close_auction_condition" in out.columns
    assert "open_auction_diff_bps" in out.columns


def test_stack_false_with_single_auction_column_returns_wide_frame(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw_aapl, _ = _seed_daily_pair(db, "AAPL", [10.0, 12.0], start="2024-01-02")
    raw_msft, _ = _seed_daily_pair(db, "MSFT", [9.0, 9.5], start="2024-01-02")
    _write_auction_cache(
        db,
        "AAPL",
        [{"time": raw_aapl["time"].iloc[0], "open_auction": 20.0, "close_auction": 21.0}],
    )
    _write_auction_cache(
        db,
        "MSFT",
        [{"time": raw_msft["time"].iloc[0], "open_auction": 15.0, "close_auction": 16.0}],
    )
    with patch.object(db, "_get_connector", return_value=_SimpleAlpacaConnector()):
        out = db.get(
            ["AAPL", "MSFT"],
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=False,
            get_true_open_close_auction_prices=True,
            columns=["open_auction"],
            stack=False,
        )
    assert list(out.columns) == ["AAPL", "MSFT"]
    assert out.loc[raw_aapl["time"].iloc[0], "AAPL"] == 20.0
    assert out.loc[raw_msft["time"].iloc[0], "MSFT"] == 15.0


def test_universe_membership_path_preserves_auction_columns(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw_aapl, _ = _seed_daily_pair(db, "AAPL", [10.0, 12.0], start="2024-01-02")
    raw_msft, _ = _seed_daily_pair(db, "MSFT", [9.0, 9.5], start="2024-01-02")
    _write_auction_cache(
        db,
        "AAPL",
        [{"time": raw_aapl["time"].iloc[1], "open_auction": 20.0, "close_auction": 21.0, "open_auction_volume": 100.0, "close_auction_volume": 101.0}],
    )
    _write_auction_cache(
        db,
        "MSFT",
        [{"time": raw_msft["time"].iloc[1], "open_auction": 15.0, "close_auction": 16.0, "open_auction_volume": 90.0, "close_auction_volume": 91.0}],
    )
    out = db.get(
        universe={
            "kind": "ranked",
            "top": 1,
            "by": "nominal",
            "window": 1,
            "method": "mean",
            "source": "alpaca",
            "min_price": 1.0,
        },
        source="alpaca",
        timeframe="1d",
        adjusted=False,
        realtime=False,
        sync=False,
        get_true_open_close_auction_prices=True,
        columns=["open_auction"],
        membership="filter",
    )
    assert isinstance(out.index, pd.MultiIndex)
    assert "open_auction" in out.columns
    assert "is_in_universe" in out.columns
    assert out["is_in_universe"].all()


def test_universe_path_propagates_source_opts_strict_mode(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw_aapl, _ = _seed_daily_pair(db, "AAPL", [10.0, 12.0], start="2024-01-02")
    raw_msft, _ = _seed_daily_pair(db, "MSFT", [9.0, 9.5], start="2024-01-02")
    _write_auction_cache(
        db,
        "AAPL",
        [{"time": raw_aapl["time"].iloc[1], "open_auction": 20.0, "open_auction_volume": 100.0}],
    )
    _write_auction_cache(
        db,
        "MSFT",
        [{"time": raw_msft["time"].iloc[1], "open_auction": 15.0, "open_auction_volume": 90.0}],
    )
    with pytest.raises(ValueError, match="close_auction"):
        db.get(
            universe={
                "kind": "ranked",
                "top": 1,
                "by": "nominal",
                "window": 1,
                "method": "mean",
                "source": "alpaca",
                "min_price": 1.0,
            },
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=False,
            get_true_open_close_auction_prices=True,
            columns=["close_auction"],
            membership="filter",
            source_opts={"auction_strict": True},
        )


def test_auction_cache_is_invisible_to_symbols_and_info(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 11.0])
    _write_auction_cache(
        db,
        "AAPL",
        [{"time": raw["time"].iloc[0], "open_auction": 77.0, "close_auction": 88.0}],
    )
    assert db.symbols(source="alpaca") == ["AAPL"]
    summary = db.info(source="alpaca")
    assert set(summary["timeframe"]) == {"1d"}
    symbol_summary = db.info("AAPL", source="alpaca")
    assert set(symbol_summary["timeframe"]) == {"1d"}


def test_auction_join_does_not_reintroduce_rows_filtered_by_entity_reuse(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw = pd.DataFrame(
        {
            "time": pd.to_datetime(["2006-08-03", "2008-03-19", "2008-03-20"]),
            "symbol": ["V", "V", "V"],
            "open": [10.0, 20.0, 21.0],
            "high": [11.0, 21.0, 22.0],
            "low": [9.0, 19.0, 20.0],
            "close": [10.5, 20.5, 21.5],
            "volume": [100.0, 200.0, 210.0],
        }
    )
    adjusted = raw.copy()
    for column in ("open", "high", "low", "close"):
        adjusted[column] = adjusted[column] * 2.0
    db._store.write_symbol("alpaca", "V", raw, "1d", False)
    db._store.write_symbol("alpaca", "V", adjusted, "1d", True)
    db._store.write_reuse_map(
        "alpaca",
        {
            "V": {
                "current": {"name": "VISA INC", "figi": "BBG000PSKYX7", "start": "2008-03-19"},
                "prior": [{"name": "VIVENDI ADS", "figi": None, "start": None, "end": "2006-08-03"}],
            }
        },
    )
    _write_auction_cache(
        db,
        "V",
        [
            {"time": "2006-08-03", "open_auction": 99.0, "close_auction": 98.0},
            {"time": "2008-03-19", "open_auction": 30.0, "close_auction": 31.0},
            {"time": "2008-03-20", "open_auction": 32.0, "close_auction": 33.0},
        ],
    )
    with patch.object(db, "_get_connector", return_value=_SimpleAlpacaConnector()):
        out = db.get(
            "V",
            source="alpaca",
            timeframe="1d",
            adjusted=False,
            realtime=False,
            sync=False,
            get_true_open_close_auction_prices=True,
        )
    assert out.index.min() >= pd.Timestamp("2008-03-19")
    assert pd.Timestamp("2006-08-03") not in out.index


def test_default_download_does_not_import_auction_module(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    sys.modules.pop("photondata.connectors.alpaca_auctions", None)
    connector = _SimpleAlpacaConnector()
    with patch("photondata.core.get_connector", return_value=connector):
        result = db.download("AAPL", source="alpaca", timeframe="1d")
    assert result["success"] == 1
    assert "photondata.connectors.alpaca_auctions" not in sys.modules


def test_default_update_does_not_import_auction_module(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    raw, _ = _seed_daily_pair(db, "AAPL", [10.0, 11.0], start="2024-01-02")
    _seed_update_state(db, "AAPL", start="2024-01-02", end=str(raw["time"].iloc[-1].date()))
    connector = _SimpleAlpacaConnector(
        pd.DataFrame(
            {
                "time": pd.to_datetime(["2024-01-04"]),
                "symbol": ["AAPL"],
                "open": [12.0],
                "high": [13.0],
                "low": [11.0],
                "close": [12.5],
                "volume": [1_300.0],
            }
        )
    )
    sys.modules.pop("photondata.connectors.alpaca_auctions", None)
    with patch("photondata.core.get_connector", return_value=connector), patch("photondata.core.pd.Timestamp.now", return_value=pd.Timestamp("2024-01-04 10:00:00", tz="US/Eastern")):
        result = db.update("AAPL", source="alpaca", use_grouped=False)
    assert result["success"] == 1
    assert "photondata.connectors.alpaca_auctions" not in sys.modules