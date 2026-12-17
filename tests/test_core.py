"""Tests for FlexData core — get, download, update, info, clear (mocked connector)."""
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from photondata.core import (
    FlexData,
    _best_state_entry,
    _intraday_freshness_cutoff_local,
    _intraday_same_day_freshness_active,
    _latest_completed_bar_start_local,
    _normalize_asset_type_filter,
    _tz_naive_date,
)
from photondata.connectors.base import BaseConnector


def _make_bars(symbol="AAPL", n=100, start="2020-01-01", freq="B"):
    dates = pd.bdate_range(start, periods=n, freq=freq)
    rng = np.random.default_rng(42)
    close = 100 + rng.standard_normal(n).cumsum()
    return pd.DataFrame({
        "time": dates, "symbol": symbol,
        "open": close + rng.uniform(-1, 1, n),
        "high": close + abs(rng.standard_normal(n)),
        "low": close - abs(rng.standard_normal(n)),
        "close": close,
        "volume": rng.integers(1_000, 100_000, n).astype(float),
    })


class FakeConnector(BaseConnector):
    """Returns canned data for testing."""
    def __init__(self, data=None):
        self._data = data or {}
    def download_bars(self, symbol, timeframe, start, end, adjusted):
        key = (symbol, timeframe, adjusted)
        if key in self._data:
            return self._data[key].copy()
        return _make_bars(symbol, 50, start).copy()
    def list_symbols(self, market="stocks", type="CS"):
        return [{"ticker": "AAPL"}, {"ticker": "MSFT"}, {"ticker": "GOOG"}]


@pytest.fixture
def db(tmp_path):
    return FlexData(str(tmp_path))


@pytest.fixture
def fake_connector():
    return FakeConnector()


class TestGet:
    def test_get_single(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        df = db.get("AAPL", source="polygon", sync=False)
        assert isinstance(df.index, pd.DatetimeIndex)
        assert "symbol" not in df.columns
        assert len(df) > 0

    def test_get_multi_stacked(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "MSFT"], source="polygon")
        df = db.get(["AAPL", "MSFT"], source="polygon", sync=False)
        assert isinstance(df.index, pd.MultiIndex)
        assert df.index.names == ["time", "symbol"]

    def test_get_multi_wide(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "MSFT"], source="polygon")
        df = db.get(["AAPL", "MSFT"], stack=False, source="polygon", sync=False)
        assert not isinstance(df.index, pd.MultiIndex)
        # Should have multi-level columns
        assert isinstance(df.columns, pd.MultiIndex)
        assert set(df.columns.get_level_values(0)) >= {"open", "high", "low", "close", "volume"}
        assert set(df.columns.get_level_values(1)) == {"AAPL", "MSFT"}

    def test_get_single_column_wide(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "MSFT"], source="polygon")
        df = db.get(["AAPL", "MSFT"], columns=["close"], stack=False, source="polygon", sync=False)
        assert list(df.columns) == ["AAPL", "MSFT"]

    def test_get_with_dates(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", start="2020-01-01", end="2020-06-01", source="polygon")
        df = db.get("AAPL", start="2020-02-01", end="2020-03-01", source="polygon", sync=False)
        assert df.index.min() >= pd.Timestamp("2020-02-01")
        assert df.index.max() <= pd.Timestamp("2020-03-01")

    def test_intraday_date_end_is_inclusive_but_timestamp_end_is_exclusive(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        frame = pd.DataFrame({
            "time": pd.to_datetime([
                "2020-01-02 14:30:00",  # 09:30 ET
                "2020-01-02 15:00:00",  # 10:00 ET
            ]),
            "open": [1.0, 2.0], "high": [1.0, 2.0],
            "low": [1.0, 2.0], "close": [1.0, 2.0],
            "volume": [10.0, 20.0],
        })
        db._store.write_symbol("alpaca", "SPY", frame, "1m", False)
        db._store.set_intraday_time_basis_utc("alpaca")

        date_bounded = db.get(
            "SPY", source="alpaca", timeframe="1m", adjusted=False,
            start="2020-01-02", end="2020-01-02", session="full",
            sync=False, realtime=False,
        )
        timestamp_bounded = db.get(
            "SPY", source="alpaca", timeframe="1m", adjusted=False,
            start=pd.Timestamp("2020-01-02 09:30:00"),
            end=pd.Timestamp("2020-01-02 10:00:00"), session="full",
            sync=False, realtime=False,
        )

        assert list(date_bounded.index) == [
            pd.Timestamp("2020-01-02 09:30:00"),
            pd.Timestamp("2020-01-02 10:00:00"),
        ]
        assert list(timestamp_bounded.index) == [pd.Timestamp("2020-01-02 09:30:00")]

    def test_midnight_timestamp_is_not_reclassified_as_date_only(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        daily = pd.DataFrame({
            "time": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "open": [1.0, 2.0], "high": [1.0, 2.0],
            "low": [1.0, 2.0], "close": [1.0, 2.0],
            "volume": [10.0, 20.0],
        })
        db._store.write_symbol("alpaca", "SPY", daily, "1d", False)

        out = db.get(
            "SPY", source="alpaca", timeframe="1d", adjusted=False,
            start="2020-01-01", end=pd.Timestamp("2020-01-02 00:00:00"),
            sync=False, realtime=False,
        )

        assert list(out.index) == [pd.Timestamp("2020-01-01")]

    def test_get_equities_intraday_session_filters_and_outputs_et(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        times_utc = pd.to_datetime([
            "2020-01-02 13:00:00",  # 08:00 ET (premarket)
            "2020-01-02 14:30:00",  # 09:30 ET (RTH open)
            "2020-01-02 20:00:00",  # 15:00 ET (RTH)
            "2020-01-02 21:00:00",  # 16:00 ET (RTH close boundary; excluded)
            "2020-01-02 22:00:00",  # 17:00 ET (after hours)
        ])
        df = pd.DataFrame({
            "time": times_utc,
            "open": [1, 2, 3, 4, 5],
            "high": [1, 2, 3, 4, 5],
            "low": [1, 2, 3, 4, 5],
            "close": [1, 2, 3, 4, 5],
            "volume": [10, 20, 30, 40, 50],
        })
        db._store.write_symbol("polygon", "AAPL", df, "5m", False)
        db._store.set_intraday_time_basis_utc("polygon")
        rth = db.get("AAPL", source="polygon", timeframe="5m", adjusted=False, session="rth", sync=False, realtime=False)
        assert list(rth.index) == [pd.Timestamp("2020-01-02 09:30:00"), pd.Timestamp("2020-01-02 15:00:00")]
        eth = db.get("AAPL", source="polygon", timeframe="5m", adjusted=False, session="eth", sync=False, realtime=False)
        assert list(eth.index) == [pd.Timestamp("2020-01-02 08:00:00"), pd.Timestamp("2020-01-02 16:00:00"), pd.Timestamp("2020-01-02 17:00:00")]
        full = db.get("AAPL", source="polygon", timeframe="5m", adjusted=False, session="full", sync=False, realtime=False)
        assert len(full) == 5

    def test_equities_intraday_adjust_uses_et_session_date_not_utc_date(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        daily_dates = [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
        raw_daily = pd.DataFrame({
            "time": daily_dates,
            "open": [100.0, 100.0], "high": [100.0, 100.0], "low": [100.0, 100.0],
            "close": [100.0, 100.0], "volume": [1000.0, 1000.0],
        })
        adj_daily = raw_daily.copy()
        adj_daily["close"] = [200.0, 300.0]  # ratios 2x for Jan2, 3x for Jan3
        intraday_utc = pd.DataFrame({
            "time": pd.to_datetime([
                "2020-01-02 15:00:00",  # 10:00 ET (Jan2)
                "2020-01-03 00:55:00",  # 19:55 ET (Jan2, but UTC date Jan3; the store keeps 04:00-20:00 ET)
            ]),
            "open": [10.0, 10.0], "high": [10.0, 10.0], "low": [10.0, 10.0],
            "close": [10.0, 10.0], "volume": [1.0, 1.0],
        })
        db._store.write_symbol("polygon", "AAPL", raw_daily, "1d", False)
        db._store.write_symbol("polygon", "AAPL", adj_daily, "1d", True)
        db._store.write_symbol("polygon", "AAPL", intraday_utc, "5m", False)
        db._store.set_intraday_time_basis_utc("polygon")
        out = db.get("AAPL", source="polygon", timeframe="5m", adjusted=True, session="full", sync=False, realtime=False)
        assert out.loc[pd.Timestamp("2020-01-02 10:00:00"), "close"] == 20.0
        assert out.loc[pd.Timestamp("2020-01-02 19:55:00"), "close"] == 20.0

    def test_equities_intraday_adjust_fetches_missing_live_session_ratio(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        prior_raw = pd.DataFrame({"time": [pd.Timestamp("2026-08-07")], "close": [100.0]})
        prior_adj = pd.DataFrame({"time": [pd.Timestamp("2026-08-07")], "close": [100.0]})
        db._store.write_symbol("alpaca", "SPY", prior_raw, "1d", False)
        db._store.write_symbol("alpaca", "SPY", prior_adj, "1d", True)
        intraday = pd.DataFrame({
            "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0],
        }, index=pd.DatetimeIndex(["2026-08-10 14:30:00"]))  # 10:30 ET

        connector = MagicMock()
        connector.download_bars.side_effect = lambda _symbol, _tf, _start, _end, adjusted: pd.DataFrame({
            "time": [pd.Timestamp("2026-08-10")],
            "close": [200.0 if adjusted else 100.0],
        })
        with patch.object(db, "_get_connector", return_value=connector):
            out = db._adjust_intraday(
                "alpaca", "SPY", intraday, "2026-08-07", "2026-08-10",
                refresh_missing=True,
            )

        assert out.iloc[0]["close"] == 200.0
        assert connector.download_bars.call_count == 2

    def test_equities_intraday_adjust_uses_identity_for_current_session(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        prior = pd.Timestamp.now("America/New_York").normalize().tz_localize(None) - pd.Timedelta(days=1)
        current = pd.Timestamp.now("America/New_York").normalize().tz_localize(None)
        db._store.write_symbol(
            "alpaca", "SPY", pd.DataFrame({"time": [prior], "close": [100.0]}), "1d", False,
        )
        db._store.write_symbol(
            "alpaca", "SPY", pd.DataFrame({"time": [prior], "close": [100.0]}), "1d", True,
        )
        et_bar = current + pd.Timedelta(hours=10, minutes=30)
        utc_bar = et_bar.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        intraday = pd.DataFrame(
            {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]},
            index=pd.DatetimeIndex([utc_bar]),
        )

        out = db._adjust_intraday(
            "alpaca", "SPY", intraday, prior, current, refresh_missing=False,
        )

        assert out.iloc[0]["open"] == 100.0
        assert out.iloc[0]["close"] == 100.5

    def test_equities_intraday_adjust_gives_weekend_and_holiday_prints_the_last_session_ratio(self, tmp_path):
        # Regression case: Alpaca stored SPY prints at 00:04-00:58 ET on Saturday 2026-10-31; with no daily bar
        # for that date they lost their adjusted prices every night (15 rows of SPY, 44 of QQQ).
        db = FlexData(str(tmp_path), show_progress=False)
        days = [pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-02"), pd.Timestamp("2026-11-25"),
                pd.Timestamp("2026-11-27")]
        db._store.write_symbol("alpaca", "SPY", pd.DataFrame({"time": days, "close": [100.0] * 4}), "1d", False)
        db._store.write_symbol("alpaca", "SPY", pd.DataFrame({"time": days, "close": [50.0, 25.0, 20.0, 10.0]}),
                               "1d", True)
        et = pd.DatetimeIndex(["2026-10-31 00:04", "2026-11-02 10:00", "2026-11-26 18:00", "2026-11-24 10:00"])
        utc = et.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        intraday = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}, index=utc)

        out = db._adjust_intraday("alpaca", "SPY", intraday, days[0], days[-1], refresh_missing=False)

        # Saturday takes Friday's ratio, Thanksgiving takes Wednesday's; a trading day with no daily bar
        # (2026-11-24 here) stays missing rather than borrowing a neighbour's ratio.
        assert out["close"].tolist()[:3] == [50.0, 25.0, 20.0]
        assert pd.isna(out["close"].iloc[3])

    def test_equities_intraday_adjust_rejects_nonpositive_historical_ratio(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        day = pd.Timestamp("2020-01-02")
        db._store.write_symbol(
            "alpaca", "SPY", pd.DataFrame({"time": [day], "close": [100.0]}), "1d", False,
        )
        db._store.write_symbol(
            "alpaca", "SPY", pd.DataFrame({"time": [day], "close": [-100.0]}), "1d", True,
        )
        et_bar = day + pd.Timedelta(hours=10)
        utc_bar = et_bar.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        intraday = pd.DataFrame(
            {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5], "volume": [7.0]},
            index=pd.DatetimeIndex([utc_bar]),
        )

        out = db._adjust_intraday(
            "alpaca", "SPY", intraday, day, day, refresh_missing=False,
        )

        assert out[["open", "high", "low", "close"]].isna().all().all()
        assert out.iloc[0]["volume"] == 7.0

    def test_get_missing_raises(self, db):
        with pytest.raises(FileNotFoundError, match="not found"):
            db.get("NOPE", source="polygon", sync=False)


class TestDownload:
    def test_download_daily_stores_both(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            result = db.download("AAPL", timeframe="1d", source="polygon")
        assert result["success"] == 1
        assert result["failed"] == 0
        # Both adjusted and raw should exist
        df_adj = db.get("AAPL", adjusted=True, source="polygon", sync=False)
        df_raw = db.get("AAPL", adjusted=False, source="polygon", sync=False)
        assert len(df_adj) > 0
        assert len(df_raw) > 0

    def test_download_multiple(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            result = db.download(["AAPL", "MSFT"], source="polygon")
        assert result["success"] == 2

    def test_download_all_daily_requires_both_adjusted_and_raw_in_state(self, db, fake_connector):
        # AAPL has only adjusted state (incomplete), MSFT has both (complete)
        db._store.write_state("polygon", {
            "AAPL": {"1d": {"adjusted": {"last_updated": "2026-01-01", "start": "2020-01-01", "end": "2026-01-01"}}},
            "MSFT": {"1d": {
                "adjusted": {"last_updated": "2026-01-01", "start": "2020-01-01", "end": "2026-01-01"},
                "raw": {"last_updated": "2026-01-01", "start": "2020-01-01", "end": "2026-01-01"},
            }},
        })
        with patch("photondata.core.get_connector", return_value=fake_connector):
            result = db.download_all(source="polygon", timeframe="1d")
        # should attempt AAPL + GOOG (MSFT skipped as complete)
        assert result["success"] == 2

    def test_download_failure_logged(self, db):
        bad_conn = FakeConnector()
        bad_conn.download_bars = MagicMock(return_value=pd.DataFrame())
        with patch("photondata.core.get_connector", return_value=bad_conn):
            result = db.download("FAIL", source="polygon")
        assert result["failed"] == 1

    def test_download_empty_symbols_raises(self, db):
        with pytest.raises(ValueError, match="at least one symbol"):
            db.download([], source="polygon")

    def test_download_uses_instance_connector_options(self, tmp_path):
        db = FlexData(str(tmp_path), connector_options={"polygon": {"api_key": "k1"}}, show_progress=False)
        fake = FakeConnector()
        with patch("photondata.core.get_connector", return_value=fake) as mocked:
            db.download("AAPL", source="polygon")
        kwargs = mocked.call_args.kwargs
        assert kwargs["api_key"] == "k1"
        assert "cache" in kwargs

    def test_download_state_uses_actual_data_bounds_not_requested_end(self, db, fake_connector):
        req_end = "2030-12-31"
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", timeframe="1d", start="2020-01-01", end=req_end, source="polygon")
        state = db._store.read_state("polygon")
        actual_end_adj = pd.Timestamp(state["AAPL"]["1d"]["adjusted"]["end"])
        actual_end_raw = pd.Timestamp(state["AAPL"]["1d"]["raw"]["end"])
        assert actual_end_adj < pd.Timestamp(req_end)
        assert actual_end_raw < pd.Timestamp(req_end)


class TestUpdate:
    def test_update_existing(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
            result = db.update(source="polygon")
        assert result["success"] == 1

    def test_update_missing_symbol_returns_failed(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            result = db.update("NOPE", source="polygon")
        assert result["failed"] == 1
        assert result["failed_symbols"] == ["NOPE"]

    def test_update_invalid_mode_raises(self, db):
        with pytest.raises(ValueError, match="adjusted_mode must be"):
            db.update(adjusted_mode="bad")


class TestInfoAndClear:
    def test_info(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        df = db.info(source="polygon")
        assert len(df) > 0

    def test_symbols(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "MSFT"], source="polygon")
        syms = db.symbols(source="polygon")
        assert set(syms) == {"AAPL", "MSFT"}

    def test_symbols_asset_type_filter(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "SPY"], source="polygon")
        db._store.write_tickers("polygon", pd.DataFrame([
            {"ticker": "AAPL", "type": "CS"},
            {"ticker": "SPY", "type": "ETF"},
        ]), merge=False)
        assert db.symbols(source="polygon", asset_type="CS") == ["AAPL"]
        assert db.symbols(source="polygon", asset_type="ETF") == ["SPY"]

    def test_asset_type_aliases_canonicalize_common_stock_and_etf(self):
        assert _normalize_asset_type_filter(["CS", "Common Stock", "stocks"]) == {"CS"}
        assert _normalize_asset_type_filter(["ETF", "etfs"]) == {"ETF"}

    def test_allowed_symbols_metadata_filters_active_tradable_exchange_currency(self, db):
        db._store.write_tickers("polygon", pd.DataFrame([
            {"ticker": "A", "type": "CS", "active": True, "tradable": True, "primary_exchange": "XNYS", "currency_name": "USD"},
            {"ticker": "B", "type": "CS", "active": False, "tradable": True, "primary_exchange": "XNAS", "currency_name": "USD"},
            {"ticker": "C", "type": "ETF", "active": True, "tradable": True, "primary_exchange": "ARCX", "currency_name": "USD"},
            {"ticker": "D", "type": "CS", "active": True, "tradable": False, "primary_exchange": "OTC", "currency_name": "CAD"},
        ]), merge=False)
        allowed = db._allowed_symbols_from_ticker_metadata(
            source="polygon",
            asset_types=["CS"],
            exclude_asset_types=None,
            active_only=True,
            tradable_only=True,
            primary_exchanges=["xnys", "xnas"],
            currency=["usd"],
        )
        assert allowed == {"A"}

    def test_allowed_symbols_metadata_filters_omitted_returns_none_without_metadata(self, db):
        assert db._allowed_symbols_from_ticker_metadata(
            source="polygon",
            asset_types=None,
            exclude_asset_types=None,
            active_only=False,
            tradable_only=False,
            primary_exchanges=None,
            currency=None,
        ) is None

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({"active_only": True}, "active status"),
            ({"tradable_only": True}, "tradable status"),
            ({"primary_exchanges": ["XNYS"]}, "primary exchange"),
            ({"currency": ["USD"]}, "currency"),
        ],
    )
    def test_allowed_symbols_metadata_filters_raise_when_requested_column_missing(self, db, kwargs, expected):
        db._store.write_tickers("polygon", pd.DataFrame([
            {"ticker": "A", "type": "CS"},
        ]), merge=False)
        with pytest.raises(ValueError, match=expected):
            db._allowed_symbols_from_ticker_metadata(
                source="polygon",
                asset_types=None,
                exclude_asset_types=None,
                **kwargs,
            )

    def test_symbols_asset_types_normalize_provider_type_names(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "SPY"], source="eodhd")
        db._store.write_tickers("eodhd", pd.DataFrame([
            {"ticker": "AAPL", "type": "Common Stock"},
            {"ticker": "SPY", "type": "ETF"},
        ]), merge=False)
        assert db.symbols(source="eodhd", asset_types=["stocks"]) == ["AAPL"]
        assert db.symbols(source="eodhd", asset_types=["etf"]) == ["SPY"]

    def test_symbols_asset_types_default_alpaca_to_polygon_metadata(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "SPY"], source="alpaca")
        db._store.write_tickers("polygon", pd.DataFrame([
            {"ticker": "AAPL", "type": "CS"},
            {"ticker": "SPY", "type": "ETF"},
        ]), merge=False)
        assert db.symbols(source="alpaca", asset_types=["CS"]) == ["AAPL"]

    def test_resolve_asset_metadata_source_uses_case_insensitive_ticker_type_columns(self, db):
        db._store.write_tickers("polygon", pd.DataFrame({
            "Ticker": ["AAPL"],
            "Type": ["CS"],
        }))

        assert db._resolve_asset_metadata_source(None, data_source="alpaca") == "polygon"

    def test_symbols_asset_types_warns_and_returns_empty_when_metadata_absent(self, db, fake_connector, caplog):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL"], source="polygon")

        with caplog.at_level("WARNING"):
            assert db.symbols(source="polygon", asset_types=["CS"]) == []

        assert "Ticker metadata is required for requested metadata filters" in caplog.text

    def test_clear_symbol(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "MSFT"], source="polygon")
        db.clear("AAPL", source="polygon")
        assert "AAPL" not in db.symbols(source="polygon")
        assert "MSFT" in db.symbols(source="polygon")

    def test_clear_symbol_adjusted_only_keeps_raw_state(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        db.clear("AAPL", adjusted=True, source="polygon")
        state = db._store.read_state("polygon")
        assert "AAPL" in state
        assert "1d" in state["AAPL"]
        assert "adjusted" not in state["AAPL"]["1d"]
        assert "raw" in state["AAPL"]["1d"]

    def test_clear_timeframe_prunes_state(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download(["AAPL", "MSFT"], timeframe="1d", source="polygon")
            db.download(["AAPL", "MSFT"], timeframe="5m", source="polygon")
        db.clear(timeframe="1d", source="polygon")
        state = db._store.read_state("polygon")
        for sym, sym_state in state.items():
            assert "1d" not in sym_state
            assert "5m" in sym_state

    def test_clear_all_requires_confirm(self, db):
        with pytest.raises(ValueError, match="confirm"):
            db.clear()

    def test_clear_all(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        db.clear(confirm=True)
        assert db.symbols(source="polygon") == []

    def test_clear_source_requires_confirm(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        with pytest.raises(ValueError, match="requires confirm=True"):
            db.clear(source="polygon")

    def test_clear_source(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        db.clear(source="polygon", confirm=True)
        assert db.symbols(source="polygon") == []

    def test_size(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        df = db.size(source="polygon")
        assert len(df) > 0

    def test_rebuild_state_method(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        db._store._state_path("polygon").unlink(missing_ok=True)
        rebuilt = db.rebuild_state(source="polygon", write=True)
        assert "AAPL" in rebuilt
        assert "AAPL" in db._store.read_state("polygon")


class TestMigrationIntradayUTC:
    def test_migrate_intraday_equities_to_utc_converts_and_sets_meta(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        times_et = pd.date_range("2020-01-02 09:30", periods=3, freq="5min")
        df = pd.DataFrame({
            "time": times_et,
            "open": [1.0, 2.0, 3.0],
            "high": [1.1, 2.1, 3.1],
            "low": [0.9, 1.9, 2.9],
            "close": [1.05, 2.05, 3.05],
            "volume": [10.0, 20.0, 30.0],
        })
        db._store.write_symbol("polygon", "AAPL", df, "5m", False)
        out_dry = db.migrate_intraday_equities_to_utc(sources=["polygon"], dry_run=True)
        assert not out_dry.empty
        out = db.migrate_intraday_equities_to_utc(sources=["polygon"], dry_run=False, confirm=True)
        assert (out["action"] == "convert_et_to_utc").any()
        meta = db._store.read_meta("polygon")
        assert meta.get("intraday_time_basis") == "UTC"
        assert not meta.get("migration_in_progress", False)
        df2 = db._store.read_symbol("polygon", "AAPL", "5m", False)
        assert df2.index[0] == pd.Timestamp("2020-01-02 14:30")

    def test_migrate_intraday_equities_to_utc_does_not_abort_on_ambiguous(self, tmp_path):
        """Sparse/partial-session intraday should default to ET assumption (legacy) instead of aborting."""
        db = FlexData(str(tmp_path), show_progress=False)
        # Times that could plausibly be ET or UTC (no strong heuristic signal)
        times = pd.date_range("2026-02-27 12:50", periods=5, freq="5min")
        df = pd.DataFrame({
            "time": times,
            "open": [1.0] * 5, "high": [1.0] * 5, "low": [1.0] * 5, "close": [1.0] * 5,
            "volume": [1.0] * 5,
        })
        db._store.write_symbol("polygon", "GENB", df, "5m", False)
        out_dry = db.migrate_intraday_equities_to_utc(sources=["polygon"], dry_run=True)
        assert not out_dry.empty

    def test_migrate_intraday_equities_to_utc_normalizes_tzaware_utc(self, tmp_path):
        """If intraday parquet stores tz-aware UTC datetimes, migration should drop tz to canonical tz-naive UTC."""
        db = FlexData(str(tmp_path), show_progress=False)
        times_utc = pd.date_range("2024-01-02 14:30", periods=3, freq="5min", tz="UTC")
        df = pd.DataFrame({
            "time": times_utc,
            "open": [1.0, 2.0, 3.0],
            "high": [1.1, 2.1, 3.1],
            "low": [0.9, 1.9, 2.9],
            "close": [1.05, 2.05, 3.05],
            "volume": [10.0, 20.0, 30.0],
        })
        # Bypass store.write_symbol (it normalizes to our canonical format) to simulate an
        # existing tz-aware parquet written by older tooling.
        p = db._store._symbol_path("polygon", "5m", False, "GLD")
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False, compression="zstd")
        out = db.migrate_intraday_equities_to_utc(sources=["polygon"], dry_run=False, confirm=True)
        assert (out["action"] == "normalize_utc_tzaware_to_naive").any() or (out["action"] == "skip_already_utc").any()
        df2 = db._store.read_symbol("polygon", "GLD", "5m", False)
        assert df2.index.tz is None
        assert df2.index[0] == pd.Timestamp("2024-01-02 14:30:00")


class TestUniverseValidation:
    def test_universe_validates_window(self, db):
        with pytest.raises(ValueError, match="window must be"):
            db.universe(top=1, window=0, source="polygon")

    def test_universe_validates_method(self, db):
        with pytest.raises(ValueError, match="method must be"):
            db.universe(top=1, method="bad", source="polygon")

    def test_universe_validates_top(self, db):
        with pytest.raises(ValueError, match="top must be"):
            db.universe(top=0, source="polygon")

    def test_universe_validates_rank_tuple(self, db):
        with pytest.raises(ValueError, match="rank must be"):
            db.universe(rank=(2,), source="polygon")
        with pytest.raises(ValueError, match="rank must satisfy"):
            db.universe(rank=(0, 1), source="polygon")

    def test_universe_validates_quantile_tuple(self, db):
        with pytest.raises(ValueError, match="quantile must be"):
            db.universe(quantile=(0.1,), source="polygon")
        with pytest.raises(ValueError, match="quantile must satisfy"):
            db.universe(quantile=(0.9, 0.1), source="polygon")


class TestRealtime:
    """Tests for realtime parameter in get()."""

    def test_should_fetch_realtime_end_none_weekday(self, monkeypatch):
        weekday = pd.Timestamp("2026-03-02 12:00", tz="US/Eastern")  # Monday
        monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: weekday))
        assert FlexData._should_fetch_realtime(None) is True

    def test_should_fetch_realtime_end_past(self, monkeypatch):
        weekday = pd.Timestamp("2026-03-02 12:00", tz="US/Eastern")
        monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: weekday))
        assert FlexData._should_fetch_realtime(pd.Timestamp("2020-01-01")) is False

    def test_should_fetch_realtime_end_today(self, monkeypatch):
        weekday = pd.Timestamp("2026-03-02 12:00", tz="US/Eastern")
        monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: weekday))
        today = weekday.normalize().tz_localize(None)
        assert FlexData._should_fetch_realtime(today) is True

    def test_should_fetch_realtime_skips_weekend(self, monkeypatch):
        saturday = pd.Timestamp("2026-02-28 12:00", tz="US/Eastern")
        monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: saturday))
        assert FlexData._should_fetch_realtime(None) is False

    def test_should_fetch_realtime_skips_good_friday(self, monkeypatch):
        good_friday = pd.Timestamp("2024-03-29 12:00", tz="US/Eastern")
        monkeypatch.setattr(
            pd.Timestamp, "now", staticmethod(lambda tz=None: good_friday)
        )
        assert FlexData._should_fetch_realtime(None) is False

    def test_should_fetch_realtime_preserves_valid_completed_session(self, monkeypatch):
        valid_session = pd.Timestamp("2024-04-01 17:00", tz="US/Eastern")
        monkeypatch.setattr(
            pd.Timestamp, "now", staticmethod(lambda tz=None: valid_session)
        )
        assert FlexData._should_fetch_realtime(None) is True

    def test_realtime_false_skips_snapshot(self, tmp_path):
        bars = _make_bars("AAPL", 10)
        conn = FakeConnector({("AAPL", "1d", True): bars, ("AAPL", "1d", False): bars})
        conn.snapshot = MagicMock(side_effect=AssertionError("should not be called"))
        db = FlexData(str(tmp_path), show_progress=False)
        with patch("photondata.core.get_connector", return_value=conn):
            db.download("AAPL", source="polygon")
        with patch.object(db, "_get_connector", return_value=conn):
            df = db.get("AAPL", realtime=False, source="polygon", sync=False)
        assert not df.empty

    def test_merge_realtime_single_symbol(self, tmp_path):
        today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        hist = pd.DataFrame({
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [103.0], "volume": [1000.0],
        }, index=pd.DatetimeIndex([today - pd.Timedelta("1D")], name="time"))
        rt = pd.DataFrame({
            "time": [today], "symbol": ["AAPL"],
            "open": [104.0], "high": [107.0], "low": [103.5],
            "close": [106.0], "volume": [500.0],
        })
        db = FlexData(str(tmp_path), show_progress=False)
        merged = db._merge_realtime(hist, rt, single=True, syms=["AAPL"])
        assert len(merged) == 2
        assert merged.index[-1] == today
        assert merged.loc[today, "close"] == 106.0

    def test_merge_realtime_multi_symbol(self, tmp_path):
        today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        yesterday = today - pd.Timedelta("1D")
        hist = pd.DataFrame({
            "open": [100.0, 200.0], "high": [105.0, 210.0],
            "low": [99.0, 195.0], "close": [103.0, 205.0], "volume": [1000.0, 2000.0],
        }, index=pd.MultiIndex.from_tuples(
            [(yesterday, "AAPL"), (yesterday, "MSFT")], names=["time", "symbol"]
        ))
        rt = pd.DataFrame({
            "time": [today, today], "symbol": ["AAPL", "MSFT"],
            "open": [104.0, 206.0], "high": [107.0, 212.0],
            "low": [103.5, 204.0], "close": [106.0, 210.0], "volume": [500.0, 1500.0],
        })
        db = FlexData(str(tmp_path), show_progress=False)
        merged = db._merge_realtime(hist, rt, single=False, syms=["AAPL", "MSFT"])
        assert len(merged) == 4
        assert merged.loc[(today, "AAPL"), "close"] == 106.0
        assert merged.loc[(today, "MSFT"), "close"] == 210.0

    def test_realtime_replaces_stale_today(self, tmp_path):
        """If historical already has a row for today, realtime replaces it."""
        today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        hist = pd.DataFrame({
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [103.0], "volume": [1000.0],
        }, index=pd.DatetimeIndex([today], name="time"))
        rt = pd.DataFrame({
            "time": [today], "symbol": ["AAPL"],
            "open": [104.0], "high": [107.0], "low": [103.5],
            "close": [106.0], "volume": [500.0],
        })
        db = FlexData(str(tmp_path), show_progress=False)
        merged = db._merge_realtime(hist, rt, single=True, syms=["AAPL"])
        assert len(merged) == 1
        assert merged.loc[today, "close"] == 106.0

    def test_merge_preserves_extra_historical_columns(self, tmp_path):
        """Snapshot row gets NaN for columns it doesn't have (e.g. otc)."""
        today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        yesterday = today - pd.Timedelta("1D")
        hist = pd.DataFrame({
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [103.0], "volume": [1000.0], "otc": [False],
        }, index=pd.DatetimeIndex([yesterday], name="time"))
        rt = pd.DataFrame({
            "time": [today], "symbol": ["AAPL"],
            "open": [104.0], "high": [107.0], "low": [103.5],
            "close": [106.0], "volume": [500.0],
        })
        db = FlexData(str(tmp_path), show_progress=False)
        merged = db._merge_realtime(hist, rt, single=True, syms=["AAPL"])
        assert "otc" in merged.columns
        assert merged.loc[yesterday, "otc"] == False
        assert pd.isna(merged.loc[today, "otc"])

    def test_merge_realtime_dedup_multi_race_condition(self, tmp_path):
        """Sync may write today's completed bar to disk, then realtime appends another.
        _merge_realtime must deduplicate, preferring realtime (last) values."""
        today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        yesterday = today - pd.Timedelta("1D")
        # Historical already has today's bar (sync downloaded it at market close)
        hist = pd.DataFrame({
            "open": [100.0, 200.0, 104.0, 206.0],
            "high": [105.0, 210.0, 107.0, 212.0],
            "low": [99.0, 195.0, 103.5, 204.0],
            "close": [103.0, 205.0, 105.0, 209.0],
            "volume": [1000.0, 2000.0, 800.0, 1200.0],
        }, index=pd.MultiIndex.from_tuples([
            (yesterday, "AAPL"), (yesterday, "MSFT"),
            (today, "AAPL"), (today, "MSFT"),
        ], names=["time", "symbol"]))
        # Realtime snapshot (fresher values for today)
        rt = pd.DataFrame({
            "time": [today, today], "symbol": ["AAPL", "MSFT"],
            "open": [104.0, 206.0], "high": [108.0, 213.0],
            "low": [103.0, 203.0], "close": [107.0, 211.0], "volume": [900.0, 1600.0],
        })
        db = FlexData(str(tmp_path), show_progress=False)
        merged = db._merge_realtime(hist, rt, single=False, syms=["AAPL", "MSFT"])
        assert not merged.index.duplicated().any(), "No duplicates after merge"
        # 2 yesterday + 2 today = 4 rows
        assert len(merged) == 4
        # Realtime values win (last in concat order)
        assert merged.loc[(today, "AAPL"), "close"] == 107.0
        assert merged.loc[(today, "MSFT"), "close"] == 211.0

    def test_merge_realtime_dedup_single_race_condition(self, tmp_path):
        """Single-symbol: sync wrote today's bar, realtime adds another."""
        today = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        yesterday = today - pd.Timedelta("1D")
        hist = pd.DataFrame({
            "open": [100.0, 104.0], "high": [105.0, 107.0],
            "low": [99.0, 103.5], "close": [103.0, 105.0], "volume": [1000.0, 800.0],
        }, index=pd.DatetimeIndex([yesterday, today], name="time"))
        rt = pd.DataFrame({
            "time": [today], "symbol": ["AAPL"],
            "open": [104.0], "high": [108.0], "low": [103.0],
            "close": [107.0], "volume": [900.0],
        })
        db = FlexData(str(tmp_path), show_progress=False)
        merged = db._merge_realtime(hist, rt, single=True, syms=["AAPL"])
        assert not merged.index.duplicated().any(), "No duplicates after merge"
        assert len(merged) == 2
        assert merged.loc[today, "close"] == 107.0


class TestDownloadStart:
    """Tests for download_start tracking and preservation."""

    def test_download_stores_download_start(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", start="2003-01-01", source="polygon")
        state = db._store.read_state("polygon")
        adj = state["AAPL"]["1d"]["adjusted"]
        assert "download_start" in adj
        assert adj["download_start"] == "2003-01-01"

    def test_download_start_preserved_after_update(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", start="2003-01-01", source="polygon")
            state_before = db._store.read_state("polygon")
            dl_start_before = state_before["AAPL"]["1d"]["adjusted"]["download_start"]
            db.update("AAPL", source="polygon")
        state_after = db._store.read_state("polygon")
        adj = state_after["AAPL"]["1d"]["adjusted"]
        assert adj["download_start"] == dl_start_before

    def test_download_start_absent_stays_absent_after_update(self, db, fake_connector):
        """Old state without download_start shouldn't gain one from update()."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.download("AAPL", source="polygon")
        # Manually remove download_start to simulate old state format
        state = db._store.read_state("polygon")
        for adj_key in ("adjusted", "raw"):
            entry = state["AAPL"]["1d"].get(adj_key, {})
            entry.pop("download_start", None)
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            db.update("AAPL", source="polygon")
        state_after = db._store.read_state("polygon")
        assert "download_start" not in state_after["AAPL"]["1d"]["adjusted"]

    def test_storage_apply_state_updates_preserves_download_start(self, db):
        """Direct storage-level preservation test."""
        store = db._store
        store.apply_state_updates("polygon", [
            ("SYM", "1d", True, "2020-01-01", "2026-01-01"),
        ], download_start="2015-01-01")
        state = store.read_state("polygon")
        assert state["SYM"]["1d"]["adjusted"]["download_start"] == "2015-01-01"
        # Update without download_start — should preserve
        store.apply_state_updates("polygon", [
            ("SYM", "1d", True, "2020-01-01", "2026-03-01"),
        ])
        state = store.read_state("polygon")
        assert state["SYM"]["1d"]["adjusted"]["download_start"] == "2015-01-01"
        assert state["SYM"]["1d"]["adjusted"]["end"] == "2026-03-01"

    def test_storage_apply_state_updates_overwrites_download_start(self, db):
        """Explicit new download_start replaces old one."""
        store = db._store
        store.apply_state_updates("polygon", [
            ("SYM", "1d", True, "2020-01-01", "2026-01-01"),
        ], download_start="2015-01-01")
        store.apply_state_updates("polygon", [
            ("SYM", "1d", True, "2020-01-01", "2026-03-01"),
        ], download_start="2010-01-01")
        state = store.read_state("polygon")
        assert state["SYM"]["1d"]["adjusted"]["download_start"] == "2010-01-01"


class TestHelpers:
    """Tests for _best_state_entry and _tz_naive_date."""

    def test_best_state_entry_daily_prefers_adjusted(self):
        state = {"AAPL": {"1d": {
            "adjusted": {"start": "2020-01-01", "end": "2026-03-07"},
            "raw": {"start": "2020-01-01", "end": "2026-03-06"},
        }}}
        entry = _best_state_entry(state, "AAPL", "1d")
        assert entry["end"] == "2026-03-07"

    def test_best_state_entry_intraday_prefers_raw(self):
        state = {"AAPL": {"5m": {
            "raw": {"start": "2020-01-01", "end": "2026-03-07"},
        }}}
        entry = _best_state_entry(state, "AAPL", "5m")
        assert entry is not None

    def test_best_state_entry_missing_symbol(self):
        assert _best_state_entry({}, "AAPL", "1d") is None

    def test_best_state_entry_missing_timeframe(self):
        state = {"AAPL": {"1d": {"adjusted": {"start": "2020", "end": "2026"}}}}
        assert _best_state_entry(state, "AAPL", "5m") is None

    def test_best_state_entry_futures_uses_1m(self):
        state = {"ES": {"1m": {
            "raw": {"start": "2020-01-01", "end": "2026-03-07"},
        }}}
        # Requested timeframe is 1d, but futures state is under 1m
        entry = _best_state_entry(state, "ES", "1d", is_futures=True)
        assert entry is not None
        assert entry["end"] == "2026-03-07"

    def test_best_state_entry_futures_1d_not_found_without_flag(self):
        state = {"ES": {"1m": {
            "raw": {"start": "2020-01-01", "end": "2026-03-07"},
        }}}
        assert _best_state_entry(state, "ES", "1d", is_futures=False) is None

    def test_best_state_entry_no_end(self):
        state = {"AAPL": {"1d": {"adjusted": {"start": "2020-01-01"}}}}
        assert _best_state_entry(state, "AAPL", "1d") is None

    def test_tz_naive_date_none(self):
        assert _tz_naive_date(None) is None

    def test_tz_naive_date_naive_ts(self):
        ts = pd.Timestamp("2026-03-07 16:00:00")
        result = _tz_naive_date(ts)
        assert result == pd.Timestamp("2026-03-07")
        assert result.tzinfo is None

    def test_tz_naive_date_aware_ts(self):
        ts = pd.Timestamp("2026-03-07 16:00:00", tz="US/Eastern")
        result = _tz_naive_date(ts)
        assert result == pd.Timestamp("2026-03-07")
        assert result.tzinfo is None

    def test_tz_naive_date_utc_ts(self):
        ts = pd.Timestamp("2026-03-08 02:00:00", tz="UTC")
        result = _tz_naive_date(ts)
        # Wall-clock date in UTC is March 8
        assert result == pd.Timestamp("2026-03-08")

    def test_tz_naive_date_nat(self):
        assert _tz_naive_date(pd.NaT) is None

    def test_tz_naive_date_invalid(self):
        assert _tz_naive_date("not_a_date") is None


class TestEnsureData:
    """Tests for _has_api_credentials and _ensure_data."""

    def test_has_credentials_crypto_always_true(self, db):
        assert db._has_api_credentials("polygon", "crypto") is True
        assert db._has_api_credentials("polygon", "crypto-spot") is True

    def test_has_credentials_no_key(self, db):
        fake = MagicMock()
        fake.api_key = None
        with patch("photondata.core.get_connector", return_value=fake):
            assert db._has_api_credentials("polygon", None) is False

    def test_has_credentials_with_key(self, db):
        fake = MagicMock()
        fake.api_key = "my-key"
        with patch("photondata.core.get_connector", return_value=fake):
            assert db._has_api_credentials("polygon", None) is True

    def test_has_credentials_import_error(self, db):
        with patch("photondata.core.get_connector", side_effect=ImportError):
            assert db._has_api_credentials("databento", "futures") is False

    def test_ensure_data_downloads_missing(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db._ensure_data(
                ["AAPL"], start="2020-01-01", end=None,
                timeframe="1d", source="polygon", market=None, force=False,
            )
        state = db._store.read_state("polygon")
        assert "AAPL" in state

    def test_ensure_data_skips_up_to_date(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", source="polygon")
            # Manually set state.end to today so it's fresh
            today = str(pd.Timestamp.now().date())
            state = db._store.read_state("polygon")
            for adj_key in state["AAPL"]["1d"]:
                state["AAPL"]["1d"][adj_key]["end"] = today
            db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl, \
                 patch.object(db, "update") as mock_upd:
                db._ensure_data(
                    ["AAPL"], start="2020-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                mock_dl.assert_not_called()
                mock_upd.assert_not_called()

    def test_ensure_data_force_redownloads(self, db, fake_connector):
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", source="polygon")
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl:
                db._ensure_data(
                    ["AAPL"], start="2020-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=True,
                )
                mock_dl.assert_called_once()

    def test_ensure_data_no_credentials_warns(self, db):
        with patch.object(db, "_has_api_credentials", return_value=False), \
             patch("photondata.core.log") as mock_log:
            db._ensure_data(
                ["AAPL"], start=None, end=None, timeframe="1d",
                source="polygon", market=None, force=False,
            )
            mock_log.warning.assert_called_once()

    def test_ensure_data_download_start_dedup(self, db, fake_connector):
        """Symbol with download_start covering user's start → no re-download."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("META", start="2006-01-01", source="polygon")
        state = db._store.read_state("polygon")
        # Manually set state to mimic META IPO scenario
        today = str(pd.Timestamp.now().date())
        for adj_key in state["META"]["1d"]:
            state["META"]["1d"][adj_key]["start"] = "2012-05-18"
            state["META"]["1d"][adj_key]["end"] = today
            state["META"]["1d"][adj_key]["download_start"] = "2006-01-01"
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl:
                db._ensure_data(
                    ["META"], start="2008-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                # 2008 >= download_start 2006 → no re-download
                mock_dl.assert_not_called()

    def test_ensure_data_download_start_gap_triggers_redownload(self, db, fake_connector):
        """User requests earlier than download_start → re-download."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("META", start="2010-01-01", source="polygon")
        state = db._store.read_state("polygon")
        today = str(pd.Timestamp.now().date())
        for adj_key in state["META"]["1d"]:
            state["META"]["1d"][adj_key]["end"] = today
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl:
                db._ensure_data(
                    ["META"], start="2005-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                mock_dl.assert_called_once()

    def test_ensure_data_stale_triggers_update(self, db, fake_connector):
        """Symbol with old state.end → routed to update()."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", source="polygon")
        # Make state stale (end = 10 days ago)
        state = db._store.read_state("polygon")
        old_end = str((pd.Timestamp.now() - pd.Timedelta("10D")).date())
        for adj_key in state["AAPL"]["1d"]:
            state["AAPL"]["1d"][adj_key]["end"] = old_end
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "update") as mock_upd:
                db._ensure_data(
                    ["AAPL"], start="2020-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                mock_upd.assert_called_once()

    def test_ensure_data_explicit_past_end_covered(self, db, fake_connector):
        """end='2020-12-31' with state.end=2026 → up-to-date."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", source="polygon")
        state = db._store.read_state("polygon")
        for adj_key in state["AAPL"]["1d"]:
            state["AAPL"]["1d"][adj_key]["end"] = "2026-03-07"
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl, \
                 patch.object(db, "update") as mock_upd:
                db._ensure_data(
                    ["AAPL"], start="2020-01-01", end="2020-12-31",
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                mock_dl.assert_not_called()
                mock_upd.assert_not_called()

    def test_ensure_data_entity_symbols(self, db, fake_connector):
        """Entity syntax stripped before sync."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db._ensure_data(
                ["V@VIVENDI"], start="2020-01-01", end=None,
                timeframe="1d", source="polygon", market=None, force=False,
            )
        state = db._store.read_state("polygon")
        assert "V" in state

    def test_ensure_data_corrupted_nat_end_triggers_download(self, db, fake_connector):
        """Symbol with NaT end in state → treated as missing → to_download."""
        state = {"AAPL": {"1d": {"adjusted": {
            "start": "2020-01-01", "end": "NaT",
            "last_updated": "2026-03-07",
        }}}}
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl:
                mock_dl.return_value = {"success": 1, "failed": 0, "failed_symbols": []}
                db._ensure_data(
                    ["AAPL"], start="2020-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                mock_dl.assert_called_once()

    def test_ensure_data_crypto_routes_update(self, db, fake_connector):
        """Crypto update routes to update_crypto() with correct market_type."""
        state = {"BTCUSDT": {"1d": {"raw": {
            "start": "2020-01-01", "end": "2025-01-01",
            "last_updated": "2025-01-01",
        }}}}
        db._store.write_state("binance/crypto", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "update_crypto") as mock_upd:
                db._ensure_data(
                    ["BTCUSDT"], start=None, end=None, timeframe="1d",
                    source="polygon", market="crypto", force=False,
                )
                mock_upd.assert_called_once_with(
                    ["BTCUSDT"], timeframe="1d", market_type="um")

    def test_ensure_data_crypto_spot_routes_update(self, db, fake_connector):
        """Crypto-spot uses market_type='spot'."""
        state = {"BTCUSDT": {"1d": {"raw": {
            "start": "2020-01-01", "end": "2025-01-01",
            "last_updated": "2025-01-01",
        }}}}
        db._store.write_state("binance-spot/crypto", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "update_crypto") as mock_upd:
                db._ensure_data(
                    ["BTCUSDT"], start=None, end=None, timeframe="1d",
                    source="polygon", market="crypto-spot", force=False,
                )
                mock_upd.assert_called_once_with(
                    ["BTCUSDT"], timeframe="1d", market_type="spot")

    def test_ensure_data_mixed_download_and_update(self, db, fake_connector):
        """Some symbols missing, some stale → download + update."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", source="polygon")
        # Make AAPL stale
        state = db._store.read_state("polygon")
        old_end = str((pd.Timestamp.now() - pd.Timedelta("10D")).date())
        for adj_key in state["AAPL"]["1d"]:
            state["AAPL"]["1d"][adj_key]["end"] = old_end
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl, \
                 patch.object(db, "update") as mock_upd:
                mock_dl.return_value = {"success": 1, "failed": 0, "failed_symbols": []}
                mock_upd.return_value = {"success": 1, "failed": 0, "failed_symbols": []}
                db._ensure_data(
                    ["AAPL", "MSFT"], start="2020-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                mock_dl.assert_called_once()  # MSFT missing
                mock_upd.assert_called_once()  # AAPL stale
                assert "MSFT" in mock_dl.call_args[0][0]
                assert "AAPL" in mock_upd.call_args[0][0]

    def test_ensure_data_start_none_skips_download_start_check(self, db, fake_connector):
        """start=None skips download_start comparison, only checks staleness."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", start="2020-01-01", source="polygon")
        # Make state fresh (end=today) but download_start much later than default
        today = str(pd.Timestamp.now().date())
        state = db._store.read_state("polygon")
        for adj_key in state["AAPL"]["1d"]:
            state["AAPL"]["1d"][adj_key]["end"] = today
            state["AAPL"]["1d"][adj_key]["download_start"] = "2020-01-01"
        db._store.write_state("polygon", state)
        # start=None: default start is 2003 which is < download_start 2020,
        # but since start=None the check is skipped entirely
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl, \
                 patch.object(db, "update") as mock_upd:
                db._ensure_data(
                    ["AAPL"], start=None, end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                mock_dl.assert_not_called()
                mock_upd.assert_not_called()

    def test_ensure_data_empty_symbols(self, db, fake_connector):
        """Empty symbol list returns immediately."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl:
                db._ensure_data(
                    [], start=None, end=None, timeframe="1d",
                    source="polygon", market=None, force=False,
                )
                mock_dl.assert_not_called()

    def test_ensure_data_duplicate_symbols_deduplicated(self, db, fake_connector):
        """Duplicate symbols are deduplicated before processing."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl:
                mock_dl.return_value = {"success": 1, "failed": 0, "failed_symbols": []}
                db._ensure_data(
                    ["AAPL", "aapl", "AAPL"], start="2020-01-01", end=None,
                    timeframe="1d", source="polygon", market=None, force=False,
                )
                if mock_dl.called:
                    syms = mock_dl.call_args[0][0]
                    assert syms == ["AAPL"]  # deduplicated

    def test_ensure_data_futures_routes_update(self, db, fake_connector):
        """Futures update routes to update_futures()."""
        # Set up stale futures state under 1m/raw
        state = {"ES": {"1m": {"raw": {
            "start": "2020-01-01", "end": "2025-01-01",
            "last_updated": "2025-01-01",
        }}}}
        db._store.write_state("databento/futures", state)
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "update_futures") as mock_upd:
                db._ensure_data(
                    ["ES"], start=None, end=None, timeframe="1d",
                    source="polygon", market="futures", force=False,
                )
                mock_upd.assert_called_once_with(["ES"])

    def test_ensure_data_intraday_staleness_uses_et_session_date(self, tmp_path, fake_connector):
        """Regression: intraday end stored in UTC must be compared by ET session date (ETH can cross UTC midnight)."""
        db = FlexData(str(tmp_path), show_progress=False)
        state = {"AAPL": {"1h": {"raw": {
            "start": "2024-01-01 14:30:00",
            # 2006-08-03 20:00 ET-style after-hours example: 01:00 UTC next day
            "end": "2024-01-03 01:00:00",
            "last_updated": "2024-01-03",
        }}}}
        db._store.write_state("polygon", state)
        with patch.object(db, "_has_api_credentials", return_value=True), \
             patch("photondata.core.pd.Timestamp.now") as mock_now:
            mock_now.return_value = pd.Timestamp("2024-01-04 12:00:00", tz="US/Eastern")
            with patch.object(db, "update") as mock_upd, patch.object(db, "download") as mock_dl:
                db._ensure_data(["AAPL"], start=None, end=None, timeframe="1h", source="polygon", market=None, force=False)
                mock_dl.assert_not_called()
                mock_upd.assert_called_once_with(["AAPL"], timeframe="1h", source="polygon")

    def test_ensure_data_intraday_same_day_stale_triggers_update(self, tmp_path, fake_connector):
        db = FlexData(str(tmp_path), show_progress=False)
        state = {"AAPL": {"1m": {"raw": {
            "start": "2024-01-04 14:30:00",
            "end": "2024-01-04 17:46:00",
            "last_updated": "2024-01-04",
        }}}}
        db._store.write_state("polygon", state)
        with patch.object(db, "_has_api_credentials", return_value=True), \
             patch("photondata.core.pd.Timestamp.now") as mock_now:
            mock_now.return_value = pd.Timestamp("2024-01-04 13:44:00", tz="US/Eastern")
            with patch.object(db, "update") as mock_upd, patch.object(db, "download") as mock_dl:
                db._ensure_data(["AAPL"], start=None, end=None, timeframe="1m", source="polygon", market=None, force=False)
                mock_dl.assert_not_called()
                mock_upd.assert_called_once_with(["AAPL"], timeframe="1m", source="polygon")

    def test_ensure_data_intraday_same_day_recent_bar_skips_update(self, tmp_path, fake_connector):
        db = FlexData(str(tmp_path), show_progress=False)
        state = {"AAPL": {"1m": {"raw": {
            "start": "2024-01-04 14:30:00",
            "end": "2024-01-04 18:43:00",
            "last_updated": "2024-01-04",
        }}}}
        db._store.write_state("polygon", state)
        with patch.object(db, "_has_api_credentials", return_value=True), \
             patch("photondata.core.pd.Timestamp.now") as mock_now:
            mock_now.return_value = pd.Timestamp("2024-01-04 13:44:00", tz="US/Eastern")
            with patch.object(db, "update") as mock_upd, patch.object(db, "download") as mock_dl:
                db._ensure_data(["AAPL"], start=None, end=None, timeframe="1m", source="polygon", market=None, force=False)
                mock_dl.assert_not_called()
                mock_upd.assert_not_called()

    def test_ensure_data_daily_same_day_state_remains_fresh(self, tmp_path, fake_connector):
        db = FlexData(str(tmp_path), show_progress=False)
        state = {"AAPL": {"1d": {"raw": {
            "start": "2024-01-01",
            "end": "2024-01-04",
            "last_updated": "2024-01-04",
        }}}}
        db._store.write_state("polygon", state)
        with patch.object(db, "_has_api_credentials", return_value=True), \
             patch("photondata.core.pd.Timestamp.now") as mock_now:
            mock_now.return_value = pd.Timestamp("2024-01-04 13:44:00", tz="US/Eastern")
            with patch.object(db, "update") as mock_upd, patch.object(db, "download") as mock_dl:
                db._ensure_data(["AAPL"], start=None, end=None, timeframe="1d", source="polygon", market=None, force=False)
                mock_dl.assert_not_called()
                mock_upd.assert_not_called()


class TestIntradayFreshnessHelpers:
    def test_latest_completed_bar_start_local(self):
        now_local = pd.Timestamp("2024-01-04 13:44:15")
        assert _latest_completed_bar_start_local(now_local, "1m") == pd.Timestamp("2024-01-04 13:43:00")
        assert _latest_completed_bar_start_local(now_local, "5m") == pd.Timestamp("2024-01-04 13:35:00")

    def test_intraday_freshness_cutoff_local_allows_one_bar_lag(self):
        now_local = pd.Timestamp("2024-01-04 13:44:15")
        assert _intraday_freshness_cutoff_local(now_local, "1m") == pd.Timestamp("2024-01-04 13:42:00")
        assert _intraday_freshness_cutoff_local(now_local, "5m") == pd.Timestamp("2024-01-04 13:30:00")

    def test_intraday_same_day_freshness_active_equities_window(self):
        assert _intraday_same_day_freshness_active(pd.Timestamp("2024-01-04 13:44:00"), None) is True
        assert _intraday_same_day_freshness_active(pd.Timestamp("2024-01-04 22:00:00"), None) is False


class TestGetSync:
    """Integration tests: sync parameter on get()."""

    def test_sync_true_downloads_and_returns(self, db, fake_connector):
        """sync=True auto-downloads missing data, then returns it."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            df = db.get("AAPL", source="polygon", sync=True)
        assert len(df) > 0
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_sync_false_no_download(self, db):
        """sync=False skips auto-sync, raises on missing data."""
        with pytest.raises(FileNotFoundError):
            db.get("AAPL", source="polygon", sync=False)

    def test_sync_force_redownloads(self, db, fake_connector):
        """sync='force' triggers full re-download."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", source="polygon")
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "download") as mock_dl:
                mock_dl.return_value = {"success": 1, "failed": 0, "failed_symbols": []}
                db.get("AAPL", source="polygon", sync="force")
                mock_dl.assert_called_once()

    def test_sync_failure_falls_back_to_local(self, db, fake_connector):
        """Network error during sync doesn't crash get() if local data exists."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            db.download("AAPL", source="polygon")
        with patch.object(db, "_ensure_data", side_effect=ConnectionError("offline")):
            df = db.get("AAPL", source="polygon", sync=True)
        assert len(df) > 0

    def test_sync_failure_no_local_data(self, db):
        """Network error + no local data → FileNotFoundError."""
        with patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "_ensure_data", side_effect=ConnectionError("offline")):
            with pytest.raises(FileNotFoundError):
                db.get("NOPE", source="polygon", sync=True)

    def test_sync_default_is_true(self, db, fake_connector):
        """Default sync=True triggers _ensure_data."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "_ensure_data") as mock_ensure:
                try:
                    db.get("AAPL", source="polygon")
                except FileNotFoundError:
                    pass  # No local data, that's fine
                mock_ensure.assert_called_once()

    def test_adjusted_intraday_sync_refreshes_daily_adjustment_dependency(self, db):
        """Adjusted intraday reads refresh both bars and their daily ratio input."""
        with patch.object(db, "_ensure_data") as mock_ensure:
            with pytest.raises(FileNotFoundError):
                db.get(
                    "SPY",
                    source="alpaca",
                    timeframe="30m",
                    adjusted=True,
                    sync=True,
                    realtime=False,
                )

        assert [call.kwargs["timeframe"] for call in mock_ensure.call_args_list] == ["30m", "1d"]

    def test_sync_false_skips_ensure_data(self, db):
        """sync=False never calls _ensure_data."""
        with patch.object(db, "_ensure_data") as mock_ensure:
            try:
                db.get("AAPL", source="polygon", sync=False)
            except FileNotFoundError:
                pass
            mock_ensure.assert_not_called()

    def test_sync_passes_original_source_market(self, db, fake_connector):
        """_ensure_data receives original source/market, not resolved."""
        with patch("photondata.core.get_connector", return_value=fake_connector):
            fake_connector.api_key = "test"
            with patch.object(db, "_ensure_data") as mock_ensure:
                try:
                    db.get("BTCUSDT", source="polygon", market="crypto")
                except Exception:
                    pass
                args = mock_ensure.call_args
                assert args.kwargs["source"] == "polygon"
                assert args.kwargs["market"] == "crypto"

    def test_module_shortcut_passes_sync(self, tmp_path, fake_connector):
        """fd.get() passes sync kwarg through via **kw."""
        import photondata
        db = FlexData(str(tmp_path))
        with patch("photondata._db", return_value=db):
            with patch.object(db, "_ensure_data") as mock_ensure:
                try:
                    photondata.get("AAPL", sync=False)
                except FileNotFoundError:
                    pass
                mock_ensure.assert_not_called()
