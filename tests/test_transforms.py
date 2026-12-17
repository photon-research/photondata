"""Tests for enhanced daily candles transform — both modes, NaN tolerance, parallel."""
import numpy as np
import pandas as pd
import pytest
from datetime import time, timedelta
from unittest.mock import patch
from photondata.core import FlexData
from photondata.connectors.base import BaseConnector
from photondata.transforms import (
    TIMEPOINTS, _infer_bar_duration, _extract_candle, _extract_asof,
    _enhanced_daily_one,
)


# ── helpers ──────────────────────────────────────────────────────────

def _make_5m_bars(symbol="AAPL", dates=None, include_extended=True):
    """Build synthetic 5-minute bars for given dates (US/Eastern, tz-naive)."""
    if dates is None:
        dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    rows = []
    rng = np.random.default_rng(hash(symbol) % 2**31)
    for d in dates:
        if include_extended:
            hours = pd.date_range(d + pd.Timedelta("4:00:00"), d + pd.Timedelta("19:55:00"), freq="5min")
        else:
            hours = pd.date_range(d + pd.Timedelta("9:30:00"), d + pd.Timedelta("15:55:00"), freq="5min")
        price = 100.0 + rng.standard_normal(len(hours)).cumsum() * 0.1
        for i, ts in enumerate(hours):
            rows.append({
                "time": ts, "symbol": symbol,
                "open": price[i], "high": price[i] + 0.1,
                "low": price[i] - 0.1, "close": price[i],
                "volume": float(rng.integers(100, 1000)),
            })
    return pd.DataFrame(rows)


def _make_daily_bars(symbol="AAPL", dates=None):
    if dates is None:
        dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    rng = np.random.default_rng(hash(symbol) % 2**31 + 1)
    close = 100.0 + rng.standard_normal(len(dates)).cumsum()
    return pd.DataFrame({
        "time": dates, "symbol": symbol,
        "open": close + 0.5, "high": close + 1, "low": close - 1,
        "close": close, "volume": rng.integers(10000, 100000, len(dates)).astype(float),
    })


class FakeConnector(BaseConnector):
    def __init__(self):
        self._data = {}
    def download_bars(self, symbol, timeframe, start, end, adjusted):
        key = (symbol, timeframe, adjusted)
        if key in self._data:
            return self._data[key].copy()
        return pd.DataFrame()
    def list_symbols(self, market="stocks", type="CS"):
        return []


def _setup_db(tmp_path, symbols=None, dates=None, include_extended=True):
    """Create a FlexData instance with synthetic daily + 5m data written directly."""
    db = FlexData(str(tmp_path), show_progress=False)
    if symbols is None:
        symbols = ["AAPL"]
    for sym in symbols:
        daily = _make_daily_bars(sym, dates)
        intra = _make_5m_bars(sym, dates, include_extended)
        intra = intra.copy()
        intra["time"] = (pd.to_datetime(intra["time"])
                         .dt.tz_localize("US/Eastern")
                         .dt.tz_convert("UTC")
                         .dt.tz_localize(None))
        db._store.write_symbol("polygon", sym, daily, "1d", True)
        db._store.write_symbol("polygon", sym, daily, "1d", False)
        db._store.write_symbol("polygon", sym, intra, "5m", False)
    db._store.set_intraday_time_basis_utc("polygon")
    return db


# ── _infer_bar_duration ─────────────────────────────────────────────

class TestInferBarDuration:
    def test_5m_bars(self):
        df = _make_5m_bars()
        df = df.set_index("time").sort_index()
        dur = _infer_bar_duration(df)
        assert dur == timedelta(minutes=5)

    def test_1m_bars(self):
        dates = [pd.Timestamp("2024-01-02")]
        rows = []
        for ts in pd.date_range("2024-01-02 09:30", "2024-01-02 15:59", freq="1min"):
            rows.append({"time": ts, "close": 100.0})
        df = pd.DataFrame(rows).set_index("time")
        assert _infer_bar_duration(df) == timedelta(minutes=1)

    def test_empty_fallback(self):
        df = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex(["2024-01-02 09:30"]))
        df.index.name = "time"
        assert _infer_bar_duration(df) == timedelta(minutes=5)


# ── _extract_candle ─────────────────────────────────────────────────

class TestExtractCandle:
    def test_exact_match(self):
        """With 5m bars, target 10:00 should look up bar at 09:55."""
        df = _make_5m_bars(dates=[pd.Timestamp("2024-01-02")]).set_index("time").sort_index()
        intra_close = df["close"][~df.index.duplicated(keep="last")]
        dates = [pd.Timestamp("2024-01-02").date()]
        result = _extract_candle(intra_close, dates, time(10, 0), timedelta(minutes=5))
        # Bar at 09:55 should exist — value must not be NaN
        assert not np.isnan(result[0])
        # And it should equal the close at 09:55
        expected = intra_close.loc[pd.Timestamp("2024-01-02 09:55:00")]
        assert result[0] == pytest.approx(expected)

    def test_missing_bar_returns_nan(self):
        """If the exact bar is missing, candle mode returns NaN."""
        df = _make_5m_bars(dates=[pd.Timestamp("2024-01-02")], include_extended=False)
        df = df.set_index("time").sort_index()
        intra_close = df["close"][~df.index.duplicated(keep="last")]
        dates = [pd.Timestamp("2024-01-02").date()]
        # pm10 = 09:20 → bar at 09:15 — not in regular-hours-only data
        result = _extract_candle(intra_close, dates, time(9, 20), timedelta(minutes=5))
        assert np.isnan(result[0])


# ── _extract_asof ───────────────────────────────────────────────────

class TestExtractAsof:
    def test_exact_match_same_as_candle(self):
        """When exact bar exists, asof returns the same value."""
        df = _make_5m_bars(dates=[pd.Timestamp("2024-01-02")]).set_index("time").sort_index()
        intra_close = df["close"][~df.index.duplicated(keep="last")]
        dates = [pd.Timestamp("2024-01-02").date()]
        bar_dur = timedelta(minutes=5)
        candle_val = _extract_candle(intra_close, dates, time(10, 0), bar_dur)
        asof_val = _extract_asof(intra_close, dates, time(10, 0), bar_dur)
        assert candle_val[0] == pytest.approx(asof_val[0])

    def test_falls_back_to_earlier_bar(self):
        """When exact bar is missing, asof falls back to a prior bar on the same day."""
        ts = pd.DatetimeIndex([
            "2024-01-02 09:30", "2024-01-02 09:35",
            # gap: 09:40 and 09:45 missing
            "2024-01-02 09:50", "2024-01-02 09:55",
        ])
        close = pd.Series([100.0, 101.0, 103.0, 104.0], index=ts, name="close")
        dates = [pd.Timestamp("2024-01-02").date()]
        # Target 09:50, bar_dur=5m → effective target = 09:45
        # Bar at 09:45 missing → asof falls back to 09:35 (close=101.0)
        result = _extract_asof(close, dates, time(9, 50), timedelta(minutes=5))
        assert result[0] == pytest.approx(101.0)

    def test_no_cross_day_leakage(self):
        """Asof should not pick up bars from the previous day."""
        ts = pd.DatetimeIndex(["2024-01-02 15:55"])
        close = pd.Series([200.0], index=ts, name="close")
        dates = [pd.Timestamp("2024-01-03").date()]
        result = _extract_asof(close, dates, time(10, 0), timedelta(minutes=5))
        assert np.isnan(result[0])

    def test_no_lookahead(self):
        """Verify the returned price cannot be from a bar ending after target time."""
        ts = pd.DatetimeIndex([
            "2024-01-02 09:50", "2024-01-02 09:55", "2024-01-02 10:00",
        ])
        close = pd.Series([100.0, 200.0, 300.0], index=ts, name="close")
        dates = [pd.Timestamp("2024-01-02").date()]
        # Target 10:00, bar_dur=5m → effective = 09:55
        # merge_asof backward from 09:55 → should pick bar at 09:55 (close=200), not 10:00
        result = _extract_asof(close, dates, time(10, 0), timedelta(minutes=5))
        assert result[0] == pytest.approx(200.0)


# ── _enhanced_daily_one ─────────────────────────────────────────────

class TestEnhancedDailyOne:
    def _setup(self):
        dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
        daily = _make_daily_bars(dates=dates).set_index("time").sort_index()
        daily = daily.drop(columns=["symbol"])
        intra = _make_5m_bars(dates=dates, include_extended=True).set_index("time").sort_index()
        return intra, daily

    def test_candle_mode_adds_columns(self):
        intra, daily = self._setup()
        result = _enhanced_daily_one(intra, daily, TIMEPOINTS, "candle", timedelta(minutes=5))
        for name in TIMEPOINTS:
            assert name in result.columns

    def test_asof_mode_adds_columns(self):
        intra, daily = self._setup()
        result = _enhanced_daily_one(intra, daily, TIMEPOINTS, "asof", timedelta(minutes=5))
        for name in TIMEPOINTS:
            assert name in result.columns

    def test_regular_hours_timepoints_not_nan(self):
        """Time points within regular hours should have values (not NaN) with extended data."""
        intra, daily = self._setup()
        result = _enhanced_daily_one(intra, daily, TIMEPOINTS, "candle", timedelta(minutes=5))
        # o30 = 10:00 should have data for both days
        assert result["o30"].notna().all()

    def test_custom_timepoints(self):
        intra, daily = self._setup()
        custom = {"mid": time(12, 30)}
        result = _enhanced_daily_one(intra, daily, custom, "candle", timedelta(minutes=5))
        assert "mid" in result.columns
        assert len(result.columns) == len(daily.columns) + 1


# ── enhanced_daily orchestrator ─────────────────────────────────────

class TestEnhancedDaily:
    def test_single_symbol(self, tmp_path):
        db = _setup_db(tmp_path)
        result = db.enhanced_daily("AAPL", source="polygon")
        assert isinstance(result.index, pd.MultiIndex)
        assert result.index.names == ["time", "symbol"]
        for name in TIMEPOINTS:
            assert name in result.columns

    def test_multi_symbol(self, tmp_path):
        db = _setup_db(tmp_path, symbols=["AAPL", "MSFT"])
        result = db.enhanced_daily(["AAPL", "MSFT"], source="polygon")
        assert set(result.index.get_level_values("symbol").unique()) == {"AAPL", "MSFT"}

    def test_auto_discover_symbols(self, tmp_path):
        db = _setup_db(tmp_path, symbols=["AAPL", "GOOG"])
        result = db.enhanced_daily(source="polygon")
        assert len(result.index.get_level_values("symbol").unique()) == 2

    def test_no_symbols_returns_empty(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        result = db.enhanced_daily(source="polygon")
        assert result.empty

    def test_invalid_mode_raises(self, tmp_path):
        db = _setup_db(tmp_path)
        with pytest.raises(ValueError, match="mode must be"):
            db.enhanced_daily("AAPL", mode="bad", source="polygon")

    def test_invalid_timepoints_raises(self, tmp_path):
        db = _setup_db(tmp_path)
        with pytest.raises(ValueError, match="timepoints must be"):
            db.enhanced_daily("AAPL", timepoints={}, source="polygon")
        with pytest.raises(ValueError, match="must be datetime.time"):
            db.enhanced_daily("AAPL", timepoints={"bad": "10:00"}, source="polygon")

    def test_error_tolerance(self, tmp_path):
        """One symbol with corrupt data should not break others."""
        db = _setup_db(tmp_path, symbols=["AAPL", "MSFT"])
        msft_path = db._store._symbol_path("polygon", "5m", False, "MSFT")
        msft_path.unlink()
        result = db.enhanced_daily(["AAPL", "MSFT"], source="polygon")
        # AAPL should still be present
        assert "AAPL" in result.index.get_level_values("symbol")

    def test_date_filtering(self, tmp_path):
        """Start/end should constrain which daily bars appear in output."""
        dates = [pd.Timestamp(f"2024-01-0{i}") for i in range(2, 6)]
        db = _setup_db(tmp_path, dates=dates)
        result = db.enhanced_daily("AAPL", start="2024-01-03", end="2024-01-04", source="polygon")
        out_dates = result.index.get_level_values("time")
        assert out_dates.min() >= pd.Timestamp("2024-01-03")
        assert out_dates.max() <= pd.Timestamp("2024-01-04")

    def test_multi_symbol_no_cross_contamination(self, tmp_path):
        """Each symbol's time-point values should come from its own intraday data."""
        db = _setup_db(tmp_path, symbols=["AAPL", "MSFT"])
        tp = {"o30": time(10, 0)}
        result = db.enhanced_daily(["AAPL", "MSFT"], timepoints=tp, source="polygon")
        aapl_val = result.loc[(slice(None), "AAPL"), "o30"].iloc[0]
        msft_val = result.loc[(slice(None), "MSFT"), "o30"].iloc[0]
        # Different RNG seeds per symbol → values must differ
        assert aapl_val != msft_val

    def test_candle_vs_asof_no_lookahead(self, tmp_path):
        """Both modes should extract the same values when all bars are present."""
        db = _setup_db(tmp_path)
        tp = {"o30": time(10, 0)}
        candle_df = db.enhanced_daily("AAPL", mode="candle", timepoints=tp, source="polygon")
        asof_df = db.enhanced_daily("AAPL", mode="asof", timepoints=tp, source="polygon")
        pd.testing.assert_series_equal(
            candle_df["o30"].reset_index(drop=True),
            asof_df["o30"].reset_index(drop=True),
        )

    def test_adjusted_snapshots_scaled_by_daily_ratio(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
        raw_daily = pd.DataFrame({
            "time": dates, "symbol": "AAPL",
            "open": [100.0, 200.0], "high": [101.0, 201.0], "low": [99.0, 199.0],
            "close": [100.0, 200.0], "volume": [1000.0, 1000.0],
        })
        adj_daily = pd.DataFrame({
            "time": dates, "symbol": "AAPL",
            "open": [200.0, 100.0], "high": [202.0, 101.0], "low": [198.0, 99.0],
            "close": [200.0, 100.0], "volume": [1000.0, 1000.0],
        })
        intra = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02 09:55"), pd.Timestamp("2024-01-03 09:55")],
            "symbol": ["AAPL", "AAPL"],
            "open": [10.0, 20.0], "high": [10.0, 20.0], "low": [10.0, 20.0],
            "close": [10.0, 20.0], "volume": [100.0, 100.0],
        })
        intra = intra.copy()
        intra["time"] = (pd.to_datetime(intra["time"])
                         .dt.tz_localize("US/Eastern")
                         .dt.tz_convert("UTC")
                         .dt.tz_localize(None))
        db._store.write_symbol("polygon", "AAPL", raw_daily, "1d", False)
        db._store.write_symbol("polygon", "AAPL", adj_daily, "1d", True)
        db._store.write_symbol("polygon", "AAPL", intra, "5m", False)
        db._store.set_intraday_time_basis_utc("polygon")
        tp = {"o30": time(10, 0)}
        raw_out = db.enhanced_daily("AAPL", timepoints=tp, adjusted=False, source="polygon")
        adj_out = db.enhanced_daily("AAPL", timepoints=tp, adjusted=True, source="polygon")
        assert raw_out["close"].tolist() == [100.0, 200.0]
        assert adj_out["close"].tolist() == [200.0, 100.0]
        assert raw_out["o30"].tolist() == [10.0, 20.0]
        assert adj_out["o30"].tolist() == [20.0, 10.0]

    def test_adjusted_mode_skips_symbol_if_raw_daily_missing(self, tmp_path):
        db = _setup_db(tmp_path, symbols=["AAPL", "MSFT"])
        msft_raw_daily = db._store._symbol_path("polygon", "1d", False, "MSFT")
        msft_raw_daily.unlink()
        out = db.enhanced_daily(["AAPL", "MSFT"], adjusted=True, source="polygon")
        assert set(out.index.get_level_values("symbol").unique()) == {"AAPL"}

    def test_adjusted_ratio_handles_zero_raw_close(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        date_one = pd.Timestamp("2024-01-02")
        raw_daily = pd.DataFrame({
            "time": [date_one], "symbol": ["AAPL"],
            "open": [0.0], "high": [0.0], "low": [0.0], "close": [0.0], "volume": [1000.0],
        })
        adj_daily = pd.DataFrame({
            "time": [date_one], "symbol": ["AAPL"],
            "open": [100.0], "high": [100.0], "low": [100.0], "close": [100.0], "volume": [1000.0],
        })
        intra = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02 09:55")], "symbol": ["AAPL"],
            "open": [11.0], "high": [11.0], "low": [11.0], "close": [11.0], "volume": [50.0],
        })
        intra = intra.copy()
        intra["time"] = (pd.to_datetime(intra["time"])
                         .dt.tz_localize("US/Eastern")
                         .dt.tz_convert("UTC")
                         .dt.tz_localize(None))
        db._store.write_symbol("polygon", "AAPL", raw_daily, "1d", False)
        db._store.write_symbol("polygon", "AAPL", adj_daily, "1d", True)
        db._store.write_symbol("polygon", "AAPL", intra, "5m", False)
        db._store.set_intraday_time_basis_utc("polygon")
        out = db.enhanced_daily("AAPL", adjusted=True, timepoints={"o30": time(10, 0)}, source="polygon")
        assert pd.isna(out["o30"].iloc[0])


# ── download extended_hours ─────────────────────────────────────────

class TestDownloadExtendedHours:
    def test_extended_hours_passes_filter_false(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = FakeConnector()
        with patch("photondata.core.get_connector") as mock_gc:
            mock_gc.return_value = fake
            db.download("AAPL", timeframe="5m", extended_hours=True, source="polygon")
            kwargs = mock_gc.call_args.kwargs
            assert kwargs.get("filter_us_regular_hours") is False

    def test_extended_hours_ignored_for_daily(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = FakeConnector()
        fake.download_bars = lambda sym, tf, s, e, adj: _make_daily_bars(sym)
        with patch("photondata.core.get_connector", return_value=fake):
            db.download("AAPL", timeframe="1d", extended_hours=True, source="polygon")


# ─────────────────────────────────────────────────────────────────────────────
# Additional coverage: _validate_timepoints, _is_date_only_bound, enhanced_daily edge cases
# ─────────────────────────────────────────────────────────────────────────────

from photondata.transforms import _validate_timepoints, _infer_bar_duration
from datetime import date as _date, datetime as _datetime


class TestValidateTimepoints:
    def test_valid_dict_passes(self):
        result = _validate_timepoints({"o30": time(10, 0)})
        assert result == {"o30": time(10, 0)}

    def test_empty_dict_raises(self):
        with pytest.raises(ValueError, match="non-empty dict"):
            _validate_timepoints({})

    def test_non_dict_raises(self):
        with pytest.raises(ValueError, match="non-empty dict"):
            _validate_timepoints(None)

    def test_empty_string_key_raises(self):
        with pytest.raises(ValueError, match="non-empty strings"):
            _validate_timepoints({"": time(10, 0)})

    def test_whitespace_key_raises(self):
        with pytest.raises(ValueError, match="non-empty strings"):
            _validate_timepoints({"  ": time(10, 0)})

    def test_key_stripped(self):
        result = _validate_timepoints({" o30 ": time(10, 0)})
        assert "o30" in result

    def test_non_time_value_raises(self):
        with pytest.raises(ValueError, match="datetime.time"):
            _validate_timepoints({"o30": "10:00"})


class TestEnhancedDailyEdgeCases:
    """Coverage for missing-data early-return branches and empty-symbols result."""

    def _setup_db(self, tmp_path):
        """Minimal DB with daily + 5m data for AAPL."""
        db = FlexData(str(tmp_path), show_progress=False)
        dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
        daily = pd.DataFrame({
            "time": dates, "symbol": "AAPL",
            "open": [100.0, 101.0], "high": [102.0, 103.0],
            "low": [99.0, 100.0], "close": [101.0, 102.0], "volume": [1e6, 1e6],
        })
        db._store.write_symbol("polygon", "AAPL", daily, "1d", False)
        db._store.write_symbol("polygon", "AAPL", daily, "1d", True)
        # 5m bars in UTC (ET 9:30–11:25 → UTC 14:30–16:25 for 2024-01-02)
        idx5 = pd.date_range("2024-01-02 14:30:00", periods=24, freq="5min")
        intra = pd.DataFrame({
            "time": idx5, "symbol": "AAPL",
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 500.0,
        })
        db._store.write_symbol("polygon", "AAPL", intra, "5m", False)
        db._store.set_intraday_time_basis_utc("polygon")
        return db

    def test_empty_symbols_intersection_returns_empty_df(self, tmp_path):
        """When no overlap between daily+intraday symbols → empty DataFrame returned."""
        db = FlexData(str(tmp_path), show_progress=False)
        result = db.enhanced_daily(source="polygon")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_missing_intraday_for_symbol_returns_none_and_excluded(self, tmp_path):
        """Symbol with daily data but no intraday → skipped (enhanced_daily returns without it)."""
        db = self._setup_db(tmp_path)
        # Remove AAPL's 5m file to trigger the missing-data branch
        p = db._store._symbol_path("polygon", "5m", False, "AAPL")
        p.unlink()
        result = db.enhanced_daily(["AAPL"], source="polygon")
        assert result.empty  # AAPL skipped → no results → empty DataFrame

    def test_missing_daily_for_symbol_returns_none_and_excluded(self, tmp_path):
        """Symbol with intraday data but no daily → skipped."""
        db = self._setup_db(tmp_path)
        p = db._store._symbol_path("polygon", "1d", False, "AAPL")
        p.unlink()
        result = db.enhanced_daily(["AAPL"], source="polygon")
        assert result.empty
