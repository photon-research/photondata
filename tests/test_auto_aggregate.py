"""Tests for auto-aggregate intraday timeframes.

Covers:
- utils helpers: _tf_to_minutes, _tf_to_pd_freq, find_best_source_tf, validate_bars
- ParquetStore.list_timeframes
- _aggregate_intraday_df: OHLCV rules, vwap, bar_offset, DST, gaps, edge cases
- _resolve_agg_tf: trigger logic for equities, futures, crypto, daily
- get() integration: equities single + multi, session filter, adjusted, columns,
  bar_offset, schema guard, date range, crypto, to_wide, exception-in-worker
- _get_futures() integration: 1m→Nm aggregation, session filter, auto_aggregate=False raises,
  to_wide, exception-in-worker
"""
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

from photondata.utils import _tf_to_minutes, _tf_to_pd_freq, find_best_source_tf, validate_bars
from photondata.storage import ParquetStore
from photondata.core import _aggregate_intraday_df, _expand_agg_columns, FlexData


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures / helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_1m_utc(start_utc: str, n: int, *, freq: str = "1min") -> pd.DatetimeIndex:
    """Return n UTC tz-naive 1-minute timestamps starting at start_utc."""
    return pd.date_range(start_utc, periods=n, freq=freq, tz=None)


def make_ohlcv(index: pd.DatetimeIndex, *, seed: int = 0) -> pd.DataFrame:
    """Synthetic OHLCV bars with deterministic values."""
    rng = np.random.default_rng(seed)
    n = len(index)
    close = 100.0 + np.arange(n, dtype=float)
    return pd.DataFrame({
        "open":   close + rng.uniform(-0.5, 0.5, n),
        "high":   close + rng.uniform(0, 1, n),
        "low":    close - rng.uniform(0, 1, n),
        "close":  close,
        "volume": rng.integers(1000, 9000, n).astype(float),
    }, index=index)


def make_ohlcv_with_vwap(index: pd.DatetimeIndex, *, seed: int = 1) -> pd.DataFrame:
    df = make_ohlcv(index, seed=seed)
    rng = np.random.default_rng(seed + 100)
    df["vwap"] = df["close"] + rng.uniform(-0.2, 0.2, len(df))
    return df


def seed_store(store: ParquetStore, source: str, symbol: str, tf: str,
               df: pd.DataFrame, *, mark_utc: bool = True):
    """Write df (with DatetimeIndex) to store and mark UTC schema."""
    store.write_symbol(source, symbol, df, tf, False)
    if mark_utc:
        store.set_intraday_time_basis_utc(source)


def make_flexdata(tmp_path: Path, *, mark_utc: bool = True) -> FlexData:
    db = FlexData(str(tmp_path))
    return db


# ─────────────────────────────────────────────────────────────────────────────
# 1. utils helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestTfToMinutes:
    def test_basic(self):
        assert _tf_to_minutes("1m") == 1
        assert _tf_to_minutes("5m") == 5
        assert _tf_to_minutes("15m") == 15
        assert _tf_to_minutes("30m") == 30
        assert _tf_to_minutes("1h") == 60
        assert _tf_to_minutes("2h") == 120
        assert _tf_to_minutes("4h") == 240

    def test_daily_returns_none(self):
        assert _tf_to_minutes("1d") is None
        assert _tf_to_minutes("1w") is None
        assert _tf_to_minutes("1mo") is None

    def test_case_insensitive(self):
        assert _tf_to_minutes("15M") == 15
        assert _tf_to_minutes("1H") == 60

    def test_invalid_returns_none(self):
        assert _tf_to_minutes("") is None
        assert _tf_to_minutes("abc") is None
        assert _tf_to_minutes("m") is None


class TestTfToPdFreq:
    def test_basic(self):
        assert _tf_to_pd_freq("15m") == "15min"
        assert _tf_to_pd_freq("1m") == "1min"
        assert _tf_to_pd_freq("1h") == "1h"
        assert _tf_to_pd_freq("4h") == "4h"

    def test_daily_raises(self):
        with pytest.raises(ValueError):
            _tf_to_pd_freq("1d")

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            _tf_to_pd_freq("abc")


class TestFindBestSourceTf:
    def test_picks_coarsest(self):
        assert find_best_source_tf("15m", ["1m", "5m"]) == "5m"

    def test_uses_1m_only(self):
        assert find_best_source_tf("15m", ["1m"]) == "1m"

    def test_non_divisible_returns_none(self):
        assert find_best_source_tf("3m", ["5m"]) is None
        assert find_best_source_tf("7m", ["5m"]) is None

    def test_empty_returns_none(self):
        assert find_best_source_tf("15m", []) is None

    def test_same_tf_excluded(self):
        # requested_tf itself is not a proper divisor
        assert find_best_source_tf("15m", ["15m"]) is None

    def test_non_standard_interval(self):
        # 7m: only 1 divides 7
        assert find_best_source_tf("7m", ["1m", "5m"]) == "1m"

    def test_daily_requested_returns_none(self):
        assert find_best_source_tf("1d", ["1m"]) is None

    def test_1h_from_multiple(self):
        assert find_best_source_tf("1h", ["1m", "5m", "15m"]) == "15m"


# ─────────────────────────────────────────────────────────────────────────────
# 2. ParquetStore.list_timeframes
# ─────────────────────────────────────────────────────────────────────────────

class TestListTimeframes:
    def test_empty_when_no_bars_dir(self, tmp_path):
        store = ParquetStore(tmp_path)
        assert store.list_timeframes("polygon") == []

    def test_returns_sorted_dir_names(self, tmp_path):
        store = ParquetStore(tmp_path)
        for tf in ["5m", "1d", "1m"]:
            (tmp_path / "polygon" / "bars" / tf).mkdir(parents=True, exist_ok=True)
        result = store.list_timeframes("polygon")
        assert result == ["1d", "1m", "5m"]

    def test_ignores_files(self, tmp_path):
        store = ParquetStore(tmp_path)
        (tmp_path / "polygon" / "bars" / "1m").mkdir(parents=True, exist_ok=True)
        # stray file in bars/
        (tmp_path / "polygon" / "bars" / "stray.txt").touch()
        result = store.list_timeframes("polygon")
        assert result == ["1m"]

    def test_different_source(self, tmp_path):
        store = ParquetStore(tmp_path)
        (tmp_path / "eodhd" / "bars" / "5m").mkdir(parents=True, exist_ok=True)
        assert store.list_timeframes("polygon") == []
        assert store.list_timeframes("eodhd") == ["5m"]


# ─────────────────────────────────────────────────────────────────────────────
# 3. _expand_agg_columns
# ─────────────────────────────────────────────────────────────────────────────

class TestExpandAggColumns:
    def test_none_returns_none(self):
        assert _expand_agg_columns(None) is None

    def test_adds_close(self):
        result = _expand_agg_columns(["open"])
        assert "close" in result

    def test_vwap_adds_volume(self):
        result = _expand_agg_columns(["vwap"])
        assert "volume" in result
        assert "close" in result

    def test_no_duplicates(self):
        result = _expand_agg_columns(["close", "volume"])
        assert sorted(result) == sorted(set(result))

    def test_close_only(self):
        result = _expand_agg_columns(["close"])
        assert result == ["close"]


# ─────────────────────────────────────────────────────────────────────────────
# 4. _aggregate_intraday_df: unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestAggregateIntradayDf:
    """All inputs are UTC tz-naive DataFrames (as stored in parquet)."""

    def _rth_1m(self, days: int = 1, start_date: str = "2024-01-08") -> pd.DatetimeIndex:
        """1-minute bars covering RTH (9:30–15:59 ET = 14:30–20:59 UTC) for `days` days."""
        idx = []
        for d in range(days):
            date = pd.Timestamp(start_date) + pd.Timedelta(days=d)
            # 9:30–15:59 ET = 14:30–20:59 UTC (standard time; Jan so ET = UTC-5)
            start_utc = date + pd.Timedelta(hours=14, minutes=30)
            idx.extend(pd.date_range(start_utc, periods=390, freq="1min"))
        return pd.DatetimeIndex(idx)

    def test_empty_returns_empty(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df.index = pd.DatetimeIndex([])
        result = _aggregate_intraday_df(df, "15m")
        assert result.empty

    def test_ohlcv_rules(self):
        """open=first, high=max, low=min, close=last, volume=sum"""
        idx = pd.date_range("2024-01-08 14:30:00", periods=5, freq="1min")
        df = pd.DataFrame({
            "open":   [10.0, 11.0, 12.0, 13.0, 14.0],
            "high":   [10.5, 11.5, 12.5, 13.5, 14.5],
            "low":    [9.5,  10.5, 11.5, 12.5, 13.5],
            "close":  [10.0, 11.0, 12.0, 13.0, 14.0],
            "volume": [100.0, 200.0, 300.0, 400.0, 500.0],
        }, index=idx)
        result = _aggregate_intraday_df(df, "5m")
        assert len(result) == 1
        assert result["open"].iloc[0] == 10.0       # first
        assert result["high"].iloc[0] == 14.5       # max
        assert result["low"].iloc[0] == 9.5         # min
        assert result["close"].iloc[0] == 14.0      # last
        assert result["volume"].iloc[0] == 1500.0   # sum

    def test_bar_count_rth_15m(self):
        """3 RTH days × 390 1m bars → 3 × 26 = 78 bars at 15m."""
        idx = self._rth_1m(days=3)
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "15m")
        assert len(result) == 78

    def test_bar_label_is_first_source_bar(self):
        """Bar label = actual first source bar timestamp (bar-start semantics)."""
        idx = self._rth_1m(days=1)
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "15m")
        # First bar must start at 14:30 UTC (= 9:30 ET)
        assert result.index[0] == pd.Timestamp("2024-01-08 14:30:00")
        # Second bar at 14:45 UTC
        assert result.index[1] == pd.Timestamp("2024-01-08 14:45:00")

    def test_no_cross_day_bars(self):
        """Bars must not straddle midnight ET; each day starts fresh."""
        idx = self._rth_1m(days=3)
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "15m")
        # Convert result index to ET to check day boundaries
        et_idx = result.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
        dates = et_idx.normalize().unique()
        assert len(dates) == 3

    def test_vwap_weighted(self):
        """vwap = sum(vwap_i × vol_i) / sum(vol_i)."""
        idx = pd.date_range("2024-01-08 14:30:00", periods=2, freq="1min")
        df = pd.DataFrame({
            "open":   [10.0, 20.0],
            "high":   [10.0, 20.0],
            "low":    [10.0, 20.0],
            "close":  [10.0, 20.0],
            "volume": [100.0, 200.0],
            "vwap":   [10.0, 20.0],
        }, index=idx)
        result = _aggregate_intraday_df(df, "5m")
        expected_vwap = (10 * 100 + 20 * 200) / 300
        assert abs(result["vwap"].iloc[0] - expected_vwap) < 1e-9

    def test_vwap_zero_volume_gives_nan(self):
        idx = pd.date_range("2024-01-08 14:30:00", periods=2, freq="1min")
        df = pd.DataFrame({
            "open": [10.0, 10.0], "high": [10.0, 10.0], "low": [10.0, 10.0],
            "close": [10.0, 10.0], "volume": [0.0, 0.0], "vwap": [10.0, 10.0],
        }, index=idx)
        result = _aggregate_intraday_df(df, "5m")
        assert pd.isna(result["vwap"].iloc[0])

    def test_vwap_nan_excluded_from_denominator(self):
        """NaN-vwap bars must be excluded from BOTH numerator AND denominator.
        bar1: vwap=10, vol=100  → contributes to weighted avg
        bar2: vwap=NaN, vol=200 → must NOT dilute the weighted avg
        Correct: vwap = (10*100) / 100 = 10.0 (not (10*100)/(100+200)=3.33)
        """
        idx = pd.date_range("2024-01-08 14:30:00", periods=2, freq="1min")
        df = pd.DataFrame({
            "open": [10.0, 10.0], "high": [10.0, 10.0], "low": [10.0, 10.0],
            "close": [10.0, 10.0], "volume": [100.0, 200.0],
            "vwap": [10.0, np.nan],
        }, index=idx)
        result = _aggregate_intraday_df(df, "5m")
        assert abs(result["vwap"].iloc[0] - 10.0) < 1e-9

    def test_vwap_missing_volume_col_dropped(self):
        """If vwap present but volume absent, has_vwap=False → vwap is excluded.
        Cannot compute a meaningful weighted average without volume; dropping is safer
        than returning a misleading 'last' vwap value."""
        idx = pd.date_range("2024-01-08 14:30:00", periods=3, freq="1min")
        df = pd.DataFrame({
            "open": [1.0, 2.0, 3.0], "high": [1.0, 2.0, 3.0],
            "low": [1.0, 2.0, 3.0], "close": [1.0, 2.0, 3.0],
            "vwap": [10.0, 20.0, 30.0],
        }, index=idx)
        result = _aggregate_intraday_df(df, "5m")
        # vwap without volume → dropped from result (no meaningful aggregation possible)
        assert "vwap" not in result.columns

    def test_partial_last_bar_included(self):
        """17 source bars into 15m → one complete 15m bar + one partial 2-bar."""
        idx = pd.date_range("2024-01-08 14:30:00", periods=17, freq="1min")
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "15m")
        assert len(result) == 2
        # First bar: 15 bars aggregated
        assert result["volume"].iloc[0] == df["volume"].iloc[:15].sum()

    def test_maintenance_gap_no_spanning_bar(self):
        """A gap > req_mins between sessions → no bar spans the gap.

        Session 1: 14:30–14:59 UTC (30 bars → bucket 0: 14:30, bucket 1: 14:45)
        Session 2: 17:30–17:59 UTC (30 bars → bucket 12: 17:30, bucket 13: 17:45)
        The 150-min gap between sessions must produce no bar straddling it.
        """
        idx1 = pd.date_range("2024-01-08 14:30:00", periods=30, freq="1min")
        idx2 = pd.date_range("2024-01-08 17:30:00", periods=30, freq="1min")
        idx = idx1.append(idx2)
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "15m")
        # 4 buckets expected: 14:30, 14:45, 17:30, 17:45
        assert len(result) == 4
        gaps = [(result.index[i + 1] - result.index[i]).total_seconds() / 60
                for i in range(len(result) - 1)]
        # Intra-session gaps: exactly 15 min
        assert gaps[0] == pytest.approx(15.0)
        assert gaps[2] == pytest.approx(15.0)
        # Inter-session gap: 17:30 - 14:45 = 165 min >> 15 min
        assert gaps[1] > 100

    def test_single_bar_input(self):
        idx = pd.DatetimeIndex([pd.Timestamp("2024-01-08 14:30:00")])
        df = pd.DataFrame({"open": [10.0], "high": [11.0], "low": [9.0],
                           "close": [10.5], "volume": [500.0]}, index=idx)
        result = _aggregate_intraday_df(df, "15m")
        assert len(result) == 1
        assert result["open"].iloc[0] == 10.0
        assert result["close"].iloc[0] == 10.5

    def test_unknown_numeric_column_uses_last(self):
        idx = pd.date_range("2024-01-08 14:30:00", periods=3, freq="1min")
        df = make_ohlcv(idx)
        df["custom_col"] = [1.0, 2.0, 3.0]
        result = _aggregate_intraday_df(df, "5m")
        assert result["custom_col"].iloc[0] == 3.0   # last

    def test_dst_spring_forward(self):
        """March spring-forward (2024-03-10): clock jumps at 2am ET → shorter day.
        UTC bars are unambiguous; ET groupby should produce correct date buckets."""
        # 2024-03-10: clocks spring forward. RTH is still 9:30–15:59 ET.
        # 9:30 ET = 14:30 UTC (standard) but on spring-forward day, 9:30 ET = 13:30 UTC
        idx = pd.date_range("2024-03-10 13:30:00", periods=390, freq="1min")
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "15m")
        assert len(result) == 26
        # First bar should be at 13:30 UTC
        assert result.index[0] == pd.Timestamp("2024-03-10 13:30:00")

    def test_bar_offset_negative(self):
        """bar_offset=-2 with 1h target: second bucket starts at session_start+58."""
        idx = self._rth_1m(days=1)
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "1h", bar_offset=-2)
        # First bar label = first actual source bar (9:30 ET = 14:30 UTC)
        assert result.index[0] == pd.Timestamp("2024-01-08 14:30:00")
        # Second bucket starts 58 min after first bar (origin was -2 from session start)
        second = result.index[1]
        first = result.index[0]
        assert (second - first).total_seconds() / 60 == 58

    def test_bar_offset_zero_unchanged(self):
        """bar_offset=0 gives same result as no offset (default)."""
        idx = self._rth_1m(days=1)
        df = make_ohlcv(idx)
        r1 = _aggregate_intraday_df(df, "15m")
        r2 = _aggregate_intraday_df(df, "15m", bar_offset=0)
        pd.testing.assert_frame_equal(r1, r2)

    def test_bar_offset_positive_partial_first_bucket(self):
        """bar_offset=+2: bars at session_start and session_start+1 form a partial first bucket."""
        idx = self._rth_1m(days=1)
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "1h", bar_offset=2)
        # First bucket contains only 2 bars (offset=+2 → session_start falls in bucket -1)
        assert result["volume"].iloc[0] == df["volume"].iloc[:2].sum()

    def test_bar_offset_too_large_raises(self):
        with pytest.raises(ValueError, match="bar_offset"):
            idx = pd.date_range("2024-01-08 14:30:00", periods=10, freq="1min")
            _aggregate_intraday_df(make_ohlcv(idx), "1h", bar_offset=60)

    def test_daily_tf_raises(self):
        idx = pd.date_range("2024-01-08 14:30:00", periods=5, freq="1min")
        with pytest.raises(ValueError):
            _aggregate_intraday_df(make_ohlcv(idx), "1d")

    def test_non_datetime_index_raises(self):
        """RangeIndex or other non-DatetimeIndex must raise TypeError immediately."""
        df = pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0],
                           "close": [1.0], "volume": [100.0]})
        with pytest.raises(TypeError, match="DatetimeIndex"):
            _aggregate_intraday_df(df, "15m")

    def test_tz_aware_index_raises(self):
        """tz-aware index (even if UTC) must raise ValueError — must strip tz first."""
        idx = pd.date_range("2024-01-08 14:30:00", periods=5, freq="1min", tz="UTC")
        df = make_ohlcv(idx.tz_localize(None))   # make tz-naive OHLCV first
        df.index = idx                            # then set tz-aware index
        with pytest.raises(ValueError, match="tz-naive"):
            _aggregate_intraday_df(df, "15m")

    def test_unnamed_index_handled(self):
        """Unnamed DatetimeIndex (e.g. from synthetic test data) must not crash."""
        idx = pd.date_range("2024-01-08 14:30:00", periods=15, freq="1min")
        idx.name = None
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "15m")
        assert len(result) == 1
        assert result.index.name == "time"

    def test_does_not_mutate_input(self):
        idx = pd.date_range("2024-01-08 14:30:00", periods=15, freq="1min")
        df = make_ohlcv(idx)
        df_orig = df.copy()
        _aggregate_intraday_df(df, "15m")
        pd.testing.assert_frame_equal(df, df_orig)


# ─────────────────────────────────────────────────────────────────────────────
# 5. _resolve_agg_tf unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestResolveAggTf:
    """Uses a real FlexData instance with a temp store (no actual downloads)."""

    @pytest.fixture
    def db(self, tmp_path):
        return FlexData(str(tmp_path))

    def test_daily_tf_no_agg(self, db):
        assert db._resolve_agg_tf("1d", "polygon", None, True) == ("1d", False)

    def test_auto_aggregate_false_no_agg(self, db):
        assert db._resolve_agg_tf("15m", "polygon", None, False) == ("15m", False)

    def test_futures_native_1m(self, db):
        assert db._resolve_agg_tf("1m", "databento/futures", "futures", True) == ("1m", False)

    def test_futures_native_1d(self, db):
        assert db._resolve_agg_tf("1d", "databento/futures", "futures", True) == ("1d", False)

    def test_futures_non_standard_agg(self, db):
        source_tf, needs = db._resolve_agg_tf("15m", "databento/futures", "futures", True)
        assert source_tf == "1m"
        assert needs is True

    def test_equities_stored_tf_direct_read(self, db, tmp_path):
        # Seed a 5m directory
        (tmp_path / "polygon" / "bars" / "5m").mkdir(parents=True, exist_ok=True)
        source_tf, needs = db._resolve_agg_tf("5m", "polygon", None, True)
        assert source_tf == "5m"
        assert needs is False

    def test_equities_needs_agg(self, db, tmp_path):
        (tmp_path / "polygon" / "bars" / "5m").mkdir(parents=True, exist_ok=True)
        source_tf, needs = db._resolve_agg_tf("15m", "polygon", None, True)
        assert source_tf == "5m"
        assert needs is True

    def test_equities_fallthrough_non_divisible(self, db, tmp_path):
        # Only 5m stored; user requests 3m (not divisible by 5m)
        (tmp_path / "polygon" / "bars" / "5m").mkdir(parents=True, exist_ok=True)
        source_tf, needs = db._resolve_agg_tf("3m", "polygon", None, True)
        assert source_tf == "3m"
        assert needs is False

    def test_equities_empty_store_fallthrough(self, db):
        source_tf, needs = db._resolve_agg_tf("15m", "polygon", None, True)
        assert source_tf == "15m"
        assert needs is False

    def test_crypto_needs_agg(self, db, tmp_path):
        """crypto with '1m' stored → aggregate to non-native TF."""
        (tmp_path / "binance" / "crypto" / "bars" / "1m").mkdir(
            parents=True, exist_ok=True)
        source_tf, needs = db._resolve_agg_tf(
            "5m", "binance/crypto", "crypto", True)
        assert source_tf == "1m"
        assert needs is True

    def test_crypto_direct_when_tf_stored(self, db, tmp_path):
        """crypto with '5m' stored and user requests '5m' → direct read."""
        (tmp_path / "binance" / "crypto" / "bars" / "5m").mkdir(
            parents=True, exist_ok=True)
        source_tf, needs = db._resolve_agg_tf(
            "5m", "binance/crypto", "crypto", True)
        assert source_tf == "5m"
        assert needs is False

    def test_crypto_non_divisible_fallthrough(self, db, tmp_path):
        """crypto: 7m not divisible by 5m → fallthrough to native download."""
        (tmp_path / "binance" / "crypto" / "bars" / "5m").mkdir(
            parents=True, exist_ok=True)
        source_tf, needs = db._resolve_agg_tf(
            "7m", "binance/crypto", "crypto", True)
        assert source_tf == "7m"
        assert needs is False


# ─────────────────────────────────────────────────────────────────────────────
# 6. get() integration tests — equities auto-aggregate
# ─────────────────────────────────────────────────────────────────────────────

class TestGetAutoAggregateEquities:
    """Uses real ParquetStore seeded with synthetic 5m UTC tz-naive data."""

    SOURCE = "polygon"

    @pytest.fixture
    def db_5m(self, tmp_path):
        """FlexData with 5m RTH data for AAPL (3 days: 2024-01-08, 09, 10)."""
        db = FlexData(str(tmp_path))
        # Build all 3 days in one DataFrame and write once
        all_idx = []
        for d in range(3):
            date = pd.Timestamp("2024-01-08") + pd.Timedelta(days=d)
            start_utc = date + pd.Timedelta(hours=14, minutes=30)  # 9:30 ET (Jan = UTC-5)
            all_idx.extend(pd.date_range(start_utc, periods=78, freq="5min").tolist())
        idx = pd.DatetimeIndex(all_idx)
        df = make_ohlcv(idx, seed=0)
        db._store.write_symbol(self.SOURCE, "AAPL", df, "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        return db

    def test_bar_count_5m_to_15m(self, db_5m):
        result = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                           sync=False, adjusted=False)
        # 3 days × 26 bars/day = 78
        assert len(result) == 78

    def test_ohlcv_rules(self, db_5m):
        """Verify open=first, high=max, low=min, close=last, volume=sum."""
        result = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                           sync=False, adjusted=False)
        # Compare first 15m bar against first 3 source 5m bars
        raw_5m = db_5m._store.read_symbol(self.SOURCE, "AAPL", "5m", False)
        first3 = raw_5m.iloc[:3]
        first_bar = result.iloc[0]
        assert first_bar["open"] == pytest.approx(first3["open"].iloc[0])
        assert first_bar["high"] == pytest.approx(first3["high"].max())
        assert first_bar["low"] == pytest.approx(first3["low"].min())
        assert first_bar["close"] == pytest.approx(first3["close"].iloc[-1])
        assert first_bar["volume"] == pytest.approx(first3["volume"].sum())

    def test_output_is_et_naive(self, db_5m):
        """Aggregated equities output must be US/Eastern tz-naive (not UTC)."""
        result = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                           sync=False, adjusted=False)
        # 9:30 ET should appear in the index, not 14:30 UTC
        first = result.index[0]
        assert first.hour == 9 and first.minute == 30

    def test_direct_read_when_tf_stored(self, db_5m, tmp_path):
        """If 15m is already stored, direct read without aggregation."""
        # Seed a 15m file directly
        idx = pd.date_range("2024-01-08 14:30:00", periods=26, freq="15min")
        df15 = make_ohlcv(idx, seed=99)
        db_5m._store.write_symbol(self.SOURCE, "AAPL", df15, "15m", False)
        result = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                           sync=False, adjusted=False)
        # Should return the stored 15m data (26 bars for 1 day), not aggregated (78 bars for 3 days)
        assert len(result) == 26

    def test_auto_aggregate_false_with_sync_false_raises(self, db_5m):
        """auto_aggregate=False + no stored 15m + sync=False → FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                      sync=False, adjusted=False, auto_aggregate=False)

    def test_session_rth_no_outside_bars(self, tmp_path):
        """session='rth' must exclude pre-market and after-hours bars."""
        db = FlexData(str(tmp_path))
        # Seed the extended session 5m (04:00–19:55 ET via UTC)
        idx = pd.date_range("2024-01-08 09:00:00", periods=192, freq="5min")  # 04:00–19:55 ET
        df = make_ohlcv(idx)
        db._store.write_symbol(self.SOURCE, "AAPL", df, "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        result = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False, session="rth")
        # Convert to ET for assertion
        et = result.index.tz_localize("US/Eastern")
        from datetime import time as _time
        for t in et:
            assert t.time() >= _time(9, 30)
            assert t.time() < _time(16, 0)

    def test_columns_vwap_only(self, tmp_path):
        """columns=['vwap'] → result has only vwap, volume is read internally then trimmed."""
        db = FlexData(str(tmp_path))
        idx = pd.date_range("2024-01-08 14:30:00", periods=78, freq="5min")
        df = make_ohlcv_with_vwap(idx)
        db._store.write_symbol(self.SOURCE, "AAPL", df, "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        result = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False, columns=["vwap"])
        assert list(result.columns) == ["vwap"]
        assert not result.empty

    def test_columns_vwap_source_without_vwap(self, tmp_path):
        """columns=['vwap'] but source parquet has no vwap → returns empty vwap gracefully.
        _expand_agg_columns adds 'volume' and 'close' as deps; read_symbol must not crash
        when vwap column is absent (uses schema intersection to skip missing columns)."""
        db = FlexData(str(tmp_path))
        idx = pd.date_range("2024-01-08 14:30:00", periods=78, freq="5min")
        # Write OHLCV WITHOUT vwap column
        db._store.write_symbol(self.SOURCE, "AAPL", make_ohlcv(idx), "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        # Should not crash, result has no vwap (source doesn't have it)
        result = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False, columns=["vwap"])
        # No vwap in source → no vwap in result (empty or absent column)
        assert result.empty or "vwap" not in result.columns

    def test_columns_close_only(self, tmp_path):
        db = FlexData(str(tmp_path))
        idx = pd.date_range("2024-01-08 14:30:00", periods=78, freq="5min")
        db._store.write_symbol(self.SOURCE, "AAPL", make_ohlcv(idx), "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        result = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False, columns=["close"])
        assert list(result.columns) == ["close"]

    def test_date_range_filtering(self, db_5m):
        """start= filters correctly when auto-aggregate is active."""
        result_all = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                               sync=False, adjusted=False)
        # Request only from day2 onwards
        result_partial = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                                   start="2024-01-09", sync=False, adjusted=False)
        assert len(result_partial) < len(result_all)
        # All returned bars must be on or after 2024-01-09 ET
        assert result_partial.index[0].date() >= pd.Timestamp("2024-01-09").date()

    def test_multi_symbol_multiindex(self, tmp_path):
        """Multi-symbol auto-aggregate returns correct stacked MultiIndex."""
        db = FlexData(str(tmp_path))
        for sym, seed in [("AAPL", 0), ("MSFT", 1)]:
            idx = pd.date_range("2024-01-08 14:30:00", periods=78, freq="5min")
            db._store.write_symbol(self.SOURCE, sym, make_ohlcv(idx, seed=seed), "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        result = db.get(["AAPL", "MSFT"], timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False)
        assert isinstance(result.index, pd.MultiIndex)
        syms_in_result = result.index.get_level_values("symbol").unique().tolist()
        assert set(syms_in_result) == {"AAPL", "MSFT"}

    def test_multi_symbol_missing_one_silently_skipped(self, tmp_path):
        """Multi-symbol path: if one symbol is missing, warn and skip — do not raise."""
        db = FlexData(str(tmp_path))
        idx = pd.date_range("2024-01-08 14:30:00", periods=78, freq="5min")
        db._store.write_symbol(self.SOURCE, "AAPL", make_ohlcv(idx), "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        # MSFT has no 5m data stored
        result = db.get(["AAPL", "MSFT"], timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False)
        # AAPL bars present, MSFT silently absent
        syms = result.index.get_level_values("symbol").unique().tolist()
        assert "AAPL" in syms
        assert "MSFT" not in syms

    def test_bar_offset_threads_through_to_output(self, db_5m):
        """bar_offset=-5 with 15m shifts bucket boundaries."""
        r0 = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                       sync=False, adjusted=False, bar_offset=0)
        r_off = db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                          sync=False, adjusted=False, bar_offset=-5)
        # With offset, second bar should start 10 min after first (not 15)
        second_no_offset = (r0.index[1] - r0.index[0]).total_seconds() / 60
        second_with_offset = (r_off.index[1] - r_off.index[0]).total_seconds() / 60
        assert second_no_offset == 15.0
        assert second_with_offset == 10.0

    def test_schema_guard_fires_for_intraday_agg(self, tmp_path):
        """Legacy ET-naive schema (no UTC meta) must raise for intraday auto-aggregate."""
        db = FlexData(str(tmp_path))
        idx = pd.date_range("2024-01-08 09:30:00", periods=78, freq="5min")
        df = make_ohlcv(idx)
        # Write WITHOUT marking UTC → legacy schema
        db._store.write_symbol(self.SOURCE, "AAPL", df, "5m", False)
        # Do NOT call set_intraday_time_basis_utc
        with pytest.raises(ValueError, match="Legacy intraday format"):
            db.get("AAPL", timeframe="15m", source=self.SOURCE,
                   sync=False, adjusted=False)

    def test_ensure_data_called_with_source_tf(self, db_5m):
        """_ensure_data must receive source_tf ('5m'), not user-visible timeframe ('15m')."""
        called_with = {}
        original = db_5m._ensure_data

        def capture(*args, **kwargs):
            called_with["timeframe"] = kwargs.get("timeframe")
            # Don't actually sync
        db_5m._ensure_data = capture
        db_5m.get("AAPL", timeframe="15m", source=self.SOURCE,
                  sync=True, adjusted=False)
        db_5m._ensure_data = original
        assert called_with.get("timeframe") == "5m"


# ─────────────────────────────────────────────────────────────────────────────
# 7. _get_futures integration tests
# ─────────────────────────────────────────────────────────────────────────────

def _make_futures_store(tmp_path: Path, sym: str = "ES",
                        days: int = 2) -> FlexData:
    """Seed futures 1m RTH data for `days` days (9:30–15:59 ET = 14:30–20:59 UTC, Jan)."""
    db = FlexData(str(tmp_path))
    source = db._FUTURES_SOURCE
    all_idx = []
    for d in range(days):
        date = pd.Timestamp("2024-01-08") + pd.Timedelta(days=d)
        start_utc = date + pd.Timedelta(hours=14, minutes=30)
        all_idx.extend(pd.date_range(start_utc, periods=390, freq="1min").tolist())
    idx = pd.DatetimeIndex(all_idx)
    df = make_ohlcv(idx, seed=0)
    df["instrument_id"] = 12345
    db._store.write_symbol(source, sym, df, "1m", False)
    db._store.set_intraday_time_basis_utc(source)
    return db


class TestGetFuturesAutoAggregate:
    SYM = "ES"

    @pytest.fixture
    def db_futures(self, tmp_path):
        return _make_futures_store(tmp_path, self.SYM, days=2)

    def test_1m_direct_unchanged(self, db_futures):
        """timeframe='1m' → direct read, no aggregation."""
        result = db_futures.get(self.SYM, market="futures", timeframe="1m",
                                sync=False, adjusted=False)
        assert len(result) == 780   # 2 × 390

    def test_1d_direct_unchanged(self, db_futures, tmp_path):
        """timeframe='1d' → direct daily read (needs daily data seeded)."""
        source = db_futures._FUTURES_SOURCE
        daily_idx = pd.date_range("2024-01-08", periods=2, freq="B")
        df_d = pd.DataFrame({"open": [100.0, 101.0], "high": [102.0, 103.0],
                              "low": [99.0, 100.0], "close": [101.0, 102.0],
                              "volume": [1e6, 1e6]}, index=daily_idx)
        db_futures._store.write_symbol(source, self.SYM, df_d, "1d", True)
        result = db_futures.get(self.SYM, market="futures", timeframe="1d",
                                sync=False)
        assert len(result) == 2

    def test_15m_aggregates_from_1m(self, db_futures):
        """timeframe='15m' with auto_aggregate=True → 390/15=26 bars per RTH day."""
        result = db_futures.get(self.SYM, market="futures", timeframe="15m",
                                sync=False, adjusted=False, session="rth")
        assert len(result) == 52   # 2 days × 26 bars

    def test_instrument_id_dropped(self, db_futures):
        """instrument_id column must not appear in output."""
        result = db_futures.get(self.SYM, market="futures", timeframe="15m",
                                sync=False, adjusted=False)
        assert "instrument_id" not in result.columns

    def test_output_is_et_naive(self, db_futures):
        result = db_futures.get(self.SYM, market="futures", timeframe="15m",
                                sync=False, adjusted=False, session="rth")
        # First bar should be 9:30 ET
        first = result.index[0]
        assert first.hour == 9 and first.minute == 30

    def test_auto_aggregate_false_raises(self, db_futures):
        with pytest.raises(ValueError, match="auto_aggregate=True"):
            db_futures.get(self.SYM, market="futures", timeframe="15m",
                           sync=False, auto_aggregate=False)

    def test_ensure_data_gets_1m_not_15m(self, db_futures):
        """_ensure_data must receive source_tf='1m' when user requests '15m' futures."""
        called_with = {}
        original = db_futures._ensure_data

        def capture(*args, **kwargs):
            called_with["timeframe"] = kwargs.get("timeframe")
        db_futures._ensure_data = capture
        db_futures.get(self.SYM, market="futures", timeframe="15m",
                       sync=True, adjusted=False)
        db_futures._ensure_data = original
        assert called_with.get("timeframe") == "1m"

    def test_multi_symbol_futures_agg(self, tmp_path):
        """Multi-symbol futures auto-aggregate returns correct stacked MultiIndex."""
        db = FlexData(str(tmp_path))
        source = db._FUTURES_SOURCE
        for sym in ["ES", "NQ"]:
            idx = pd.date_range("2024-01-08 14:30:00", periods=390, freq="1min")
            df = make_ohlcv(idx, seed=hash(sym) % 100)
            db._store.write_symbol(source, sym, df, "1m", False)
        db._store.set_intraday_time_basis_utc(source)
        result = db.get(["ES", "NQ"], market="futures", timeframe="15m",
                        sync=False, adjusted=False, session="rth")
        assert isinstance(result.index, pd.MultiIndex)
        assert set(result.index.get_level_values("symbol").unique()) == {"ES", "NQ"}


# ─────────────────────────────────────────────────────────────────────────────
# 8. Crypto auto-aggregate
# ─────────────────────────────────────────────────────────────────────────────

class TestGetAutoAggregateCrypto:
    SOURCE = "binance"     # user-facing source param
    STORE_SOURCE = "binance/crypto"   # resolved by _resolve_source(market="crypto")

    @pytest.fixture
    def db_crypto(self, tmp_path):
        db = FlexData(str(tmp_path))
        # 1m UTC bars for 24h (1440 bars)
        idx = pd.date_range("2024-01-08 00:00:00", periods=1440, freq="1min")
        df = make_ohlcv(idx)
        db._store.write_symbol(self.STORE_SOURCE, "BTCUSDT", df, "1m", False)
        db._store.set_intraday_time_basis_utc(self.STORE_SOURCE)
        return db

    def test_7m_aggregates_from_1m(self, db_crypto):
        """Non-standard 7m for crypto: find_best_source_tf('7m', ['1m']) → '1m'."""
        result = db_crypto.get("BTCUSDT", timeframe="7m", source=self.SOURCE,
                               market="crypto", sync=False, adjusted=False)
        # 1440 / 7 = 205 complete + 1 partial
        assert len(result) == 206

    def test_output_is_utc_naive(self, db_crypto):
        """Crypto output must remain UTC tz-naive (no ET conversion)."""
        result = db_crypto.get("BTCUSDT", timeframe="15m", source=self.SOURCE,
                               market="crypto", sync=False, adjusted=False)
        # First bar at midnight UTC
        assert result.index[0] == pd.Timestamp("2024-01-08 00:00:00")

    def test_no_session_filter_for_crypto(self, db_crypto):
        """Crypto has no session filter; all 24h of bars should be present."""
        result = db_crypto.get("BTCUSDT", timeframe="15m", source=self.SOURCE,
                               market="crypto", sync=False, adjusted=False)
        # 1440 / 15 = 96 bars
        assert len(result) == 96


# ─────────────────────────────────────────────────────────────────────────────
# 9. Adjusted path with auto-aggregate
# ─────────────────────────────────────────────────────────────────────────────

class TestGetAutoAggregateAdjusted:
    """Verifies that intraday adjustment is applied AFTER aggregation."""

    SOURCE = "polygon"

    def _seed_adj(self, db: FlexData, adj_ratio: float = 2.0, days: int = 1):
        """Seed 5m raw + daily adjusted + daily raw for AAPL.

        adj_ratio: daily_adjusted_close / daily_raw_close = constant ratio.
        """
        source = self.SOURCE
        for d in range(days):
            date = pd.Timestamp("2024-01-08") + pd.Timedelta(days=d)
            start_utc = date + pd.Timedelta(hours=14, minutes=30)
            idx_5m = pd.date_range(start_utc, periods=78, freq="5min")
            df_5m = make_ohlcv(idx_5m, seed=d)
            # Keep close prices simple: all exactly 100.0 for easy ratio verification
            df_5m["open"] = df_5m["high"] = df_5m["low"] = df_5m["close"] = 100.0
            db._store.upsert_symbol(source, "AAPL", df_5m, "5m", False)
        db._store.set_intraday_time_basis_utc(source)

        # Daily raw: close = 100.0 on each day
        daily_idx = pd.date_range("2024-01-08", periods=days, freq="B")
        daily_raw = pd.DataFrame({"close": [100.0] * days}, index=daily_idx)
        db._store.write_symbol(source, "AAPL", daily_raw, "1d", False)

        # Daily adjusted: close = 100.0 * adj_ratio
        daily_adj = pd.DataFrame({"close": [100.0 * adj_ratio] * days}, index=daily_idx)
        db._store.write_symbol(source, "AAPL", daily_adj, "1d", True)

    def test_adjusted_scales_close(self, tmp_path):
        """aggregated 15m bar close should equal raw_close × adj_ratio."""
        db = FlexData(str(tmp_path))
        adj_ratio = 2.0
        self._seed_adj(db, adj_ratio=adj_ratio)
        result_adj = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                            sync=False, adjusted=True)
        result_raw_agg = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                                sync=False, adjusted=False)
        np.testing.assert_allclose(
            result_adj["close"].values,
            result_raw_agg["close"].values * adj_ratio,
            rtol=1e-6,
        )

    def test_adjusted_preserves_bar_count(self, tmp_path):
        """Adjustment must not add or drop bars."""
        db = FlexData(str(tmp_path))
        self._seed_adj(db, adj_ratio=1.5)
        result_adj = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                            sync=False, adjusted=True)
        result_raw = db.get("AAPL", timeframe="15m", source=self.SOURCE,
                            sync=False, adjusted=False)
        assert len(result_adj) == len(result_raw)


# ─────────────────────────────────────────────────────────────────────────────
# 10. ETH / full session with auto-aggregate
# ─────────────────────────────────────────────────────────────────────────────

class TestGetAutoAggregateETHSession:
    SOURCE = "polygon"

    @pytest.fixture
    def db_full(self, tmp_path):
        """FlexData with 5m extended-session data: 04:00–19:55 ET (UTC: 09:00–00:55 next day)."""
        db = FlexData(str(tmp_path))
        # Extended session of 5m bars on 2024-01-08 in UTC
        idx = pd.date_range("2024-01-08 09:00:00", periods=192, freq="5min")  # 04:00–19:55 ET
        df = make_ohlcv(idx)
        db._store.write_symbol(self.SOURCE, "AAPL", df, "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        return db

    def test_eth_session_no_rth_bars(self, db_full):
        """session='eth' → all result bars are outside 9:30–16:00 ET."""
        result = db_full.get("AAPL", timeframe="15m", source=self.SOURCE,
                             sync=False, adjusted=False, session="eth")
        assert not result.empty
        from datetime import time as _time
        # Bars are ET-naive; check no RTH bar leaked through
        for t in result.index:
            assert not (_time(9, 30) <= t.time() < _time(16, 0)), f"RTH bar found at {t}"

    def test_full_session_contains_premarket(self, db_full):
        """session='full' → bars before 9:30 ET are present."""
        result = db_full.get("AAPL", timeframe="15m", source=self.SOURCE,
                             sync=False, adjusted=False, session="full")
        from datetime import time as _time
        premarket = [t for t in result.index if t.time() < _time(9, 30)]
        assert len(premarket) > 0, "Expected pre-market bars in 'full' session"


# ─────────────────────────────────────────────────────────────────────────────
# 11. bar_offset border / edge cases
# ─────────────────────────────────────────────────────────────────────────────

class TestBarOffsetEdgeCases:
    def _rth_1m(self, n: int = 390) -> pd.DatetimeIndex:
        return pd.date_range("2024-01-08 14:30:00", periods=n, freq="1min")

    def test_bar_offset_req_mins_minus_1_valid(self):
        """bar_offset = req_mins - 1 is the maximum valid value (not equal to req_mins)."""
        idx = self._rth_1m()
        df = make_ohlcv(idx)
        # bar_offset=59 with 1h — should not raise
        result = _aggregate_intraday_df(df, "1h", bar_offset=59)
        assert not result.empty

    def test_bar_offset_minus_req_mins_plus_1_valid(self):
        """bar_offset = -(req_mins - 1) is the most negative valid value."""
        idx = self._rth_1m()
        df = make_ohlcv(idx)
        result = _aggregate_intraday_df(df, "1h", bar_offset=-59)
        assert not result.empty

    def test_bar_offset_exact_req_mins_raises(self):
        """bar_offset = req_mins exactly → ValueError."""
        idx = self._rth_1m(n=5)
        df = make_ohlcv(idx)
        with pytest.raises(ValueError, match="bar_offset"):
            _aggregate_intraday_df(df, "5m", bar_offset=5)

    def test_bar_offset_consistent_volume_sum(self):
        """bar_offset should not drop source bars; total volume must be preserved."""
        idx = self._rth_1m()
        df = make_ohlcv(idx)
        for offset in [0, -5, 5, -14, 14]:
            result = _aggregate_intraday_df(df, "15m", bar_offset=offset)
            total_vol = result["volume"].sum()
            np.testing.assert_allclose(total_vol, df["volume"].sum(), rtol=1e-9,
                                       err_msg=f"Volume not preserved for bar_offset={offset}")


# ─────────────────────────────────────────────────────────────────────────────
# 12. validate_bars (utils.py coverage)
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateBars:
    def _ohlcv(self, **overrides):
        base = {"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5], "volume": [100.0]}
        base.update(overrides)
        return pd.DataFrame(base)

    def test_clean_data_no_warnings(self):
        assert validate_bars(self._ohlcv()) == []

    def test_empty_returns_empty(self):
        assert validate_bars(pd.DataFrame()) == []

    def test_missing_columns(self):
        warnings = validate_bars(pd.DataFrame({"open": [1.0], "close": [1.0]}))
        assert any("Missing" in w for w in warnings)

    def test_negative_close(self):
        warnings = validate_bars(self._ohlcv(close=[-1.0]))
        assert any("negative close" in w for w in warnings)

    def test_negative_volume(self):
        warnings = validate_bars(self._ohlcv(volume=[-50.0]))
        assert any("negative volume" in w for w in warnings)

    def test_high_lt_low(self):
        warnings = validate_bars(self._ohlcv(high=[0.1], low=[1.0]))
        assert any("high < low" in w for w in warnings)

    def test_future_dates_column(self):
        future = pd.Timestamp.now() + pd.Timedelta("30D")
        df = self._ohlcv()
        df["time"] = [future]
        warnings = validate_bars(df)
        assert any("future" in w for w in warnings)

    def test_future_dates_tz_aware_column(self):
        """tz-aware 'time' column should be converted to UTC before checking."""
        future = (pd.Timestamp.now(tz="US/Eastern") + pd.Timedelta("30D"))
        df = self._ohlcv()
        df["time"] = [future]
        warnings = validate_bars(df)
        assert any("future" in w for w in warnings)

    def test_multiple_warnings_accumulated(self):
        df = self._ohlcv(close=[-1.0], volume=[-50.0])
        warnings = validate_bars(df)
        assert len(warnings) >= 2


# ─────────────────────────────────────────────────────────────────────────────
# 13. Multi-symbol auto-agg: to_wide, exception-in-worker, adjusted in worker
# ─────────────────────────────────────────────────────────────────────────────

class TestGetAutoAggregateMultiSymbolAdvanced:
    SOURCE = "polygon"

    def _seed(self, db: FlexData, sym: str, days: int = 1):
        for d in range(days):
            date = pd.Timestamp("2024-01-08") + pd.Timedelta(days=d)
            start = date + pd.Timedelta(hours=14, minutes=30)
            idx = pd.date_range(start, periods=78, freq="5min")
            df = make_ohlcv(idx, seed=hash(sym + str(d)) % 100)
            db._store.upsert_symbol(self.SOURCE, sym, df, "5m", False)
        db._store.set_intraday_time_basis_utc(self.SOURCE)

    def test_to_wide_multi_symbol(self, tmp_path):
        """stack=False on multi-symbol agg → wide DataFrame with symbol columns."""
        db = FlexData(str(tmp_path))
        for sym in ["AAPL", "MSFT"]:
            self._seed(db, sym)
        result = db.get(["AAPL", "MSFT"], timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False, stack=False)
        assert isinstance(result.columns, pd.MultiIndex)
        assert "AAPL" in result.columns.get_level_values("symbol")
        assert "MSFT" in result.columns.get_level_values("symbol")

    def test_general_exception_in_worker_skips_symbol(self, tmp_path):
        """If read_symbol raises a non-FileNotFoundError, that symbol is skipped gracefully."""
        db = FlexData(str(tmp_path))
        self._seed(db, "AAPL")
        self._seed(db, "MSFT")
        original_read = db._store.read_symbol

        call_count = [0]
        def flaky_read(source, sym, *args, **kwargs):
            call_count[0] += 1
            if sym == "MSFT":
                raise RuntimeError("simulated I/O error")
            return original_read(source, sym, *args, **kwargs)

        db._store.read_symbol = flaky_read
        result = db.get(["AAPL", "MSFT"], timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False)
        # AAPL returned; MSFT silently skipped
        syms_in_result = result.index.get_level_values("symbol").unique().tolist()
        assert "AAPL" in syms_in_result
        assert "MSFT" not in syms_in_result

    def test_worker_empty_df_skipped(self, tmp_path):
        """If a symbol has data but session filter empties it, that symbol is excluded."""
        db = FlexData(str(tmp_path))
        # Seed only pre-market data (no RTH bars)
        idx = pd.date_range("2024-01-08 09:00:00", periods=30, freq="5min")  # 04:00–06:25 ET
        df = make_ohlcv(idx)
        db._store.write_symbol(self.SOURCE, "AAPL", df, "5m", False)
        self._seed(db, "MSFT")
        db._store.set_intraday_time_basis_utc(self.SOURCE)
        result = db.get(["AAPL", "MSFT"], timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False, session="rth")
        syms = result.index.get_level_values("symbol").unique().tolist()
        assert "AAPL" not in syms    # no RTH bars → empty after filter → skipped
        assert "MSFT" in syms

    def test_multi_symbol_columns_filter_in_worker(self, tmp_path):
        """columns=['close'] on multi-symbol agg → only close in result."""
        db = FlexData(str(tmp_path))
        for sym in ["AAPL", "MSFT"]:
            self._seed(db, sym)
        result = db.get(["AAPL", "MSFT"], timeframe="15m", source=self.SOURCE,
                        sync=False, adjusted=False, columns=["close"])
        assert list(result.columns) == ["close"]


# ─────────────────────────────────────────────────────────────────────────────
# 14. Futures multi-symbol agg: to_wide, exception-in-worker, columns filter
# ─────────────────────────────────────────────────────────────────────────────

class TestGetFuturesAutoAggregateMultiSymbolAdvanced:

    def _seed_futures(self, db: FlexData, sym: str, days: int = 1):
        source = db._FUTURES_SOURCE
        all_idx = []
        for d in range(days):
            date = pd.Timestamp("2024-01-08") + pd.Timedelta(days=d)
            start = date + pd.Timedelta(hours=14, minutes=30)
            all_idx.extend(pd.date_range(start, periods=390, freq="1min").tolist())
        idx = pd.DatetimeIndex(all_idx)
        df = make_ohlcv(idx, seed=hash(sym) % 100)
        df["instrument_id"] = 99
        db._store.write_symbol(source, sym, df, "1m", False)
        db._store.set_intraday_time_basis_utc(source)

    def test_futures_multi_to_wide(self, tmp_path):
        """stack=False on multi-symbol futures agg → wide DataFrame."""
        db = FlexData(str(tmp_path))
        for sym in ["ES", "NQ"]:
            self._seed_futures(db, sym)
        result = db.get(["ES", "NQ"], market="futures", timeframe="15m",
                        sync=False, adjusted=False, stack=False)
        assert isinstance(result.columns, pd.MultiIndex)
        assert "ES" in result.columns.get_level_values("symbol")

    def test_futures_multi_exception_in_worker_skips(self, tmp_path):
        """Non-FileNotFoundError in futures worker → symbol skipped gracefully."""
        db = FlexData(str(tmp_path))
        for sym in ["ES", "NQ"]:
            self._seed_futures(db, sym)
        original_read = db._store.read_symbol

        def flaky_read(source, sym, *args, **kwargs):
            if sym == "NQ":
                raise IOError("disk failure simulation")
            return original_read(source, sym, *args, **kwargs)

        db._store.read_symbol = flaky_read
        result = db.get(["ES", "NQ"], market="futures", timeframe="15m",
                        sync=False, adjusted=False)
        syms = result.index.get_level_values("symbol").unique().tolist()
        assert "ES" in syms
        assert "NQ" not in syms

    def test_futures_multi_columns_filter_in_worker(self, tmp_path):
        """columns=['close'] in futures multi agg → only close in result."""
        db = FlexData(str(tmp_path))
        for sym in ["ES", "NQ"]:
            self._seed_futures(db, sym)
        result = db.get(["ES", "NQ"], market="futures", timeframe="15m",
                        sync=False, adjusted=False, columns=["close"])
        assert list(result.columns) == ["close"]

    def test_futures_single_columns_filter(self, tmp_path):
        """columns=['open','close'] in single-symbol futures agg → only those cols."""
        db = FlexData(str(tmp_path))
        self._seed_futures(db, "ES")
        result = db.get("ES", market="futures", timeframe="15m",
                        sync=False, adjusted=False, columns=["open", "close"])
        assert set(result.columns) == {"open", "close"}


# ─────────────────────────────────────────────────────────────────────────────
# 15. utils market-state helpers (us_market_is_open, us_trading_day_today)
# ─────────────────────────────────────────────────────────────────────────────

class TestMarketStateHelpers:
    def test_us_market_is_open_returns_bool(self):
        from photondata.utils import us_market_is_open
        result = us_market_is_open()
        assert isinstance(result, bool)

    def test_us_trading_day_today_returns_bool(self):
        from photondata.utils import us_trading_day_today
        result = us_trading_day_today()
        assert isinstance(result, bool)

    def test_us_market_is_open_false_on_weekend(self):
        from photondata.utils import us_market_is_open
        import unittest.mock as _mock
        # Patch now() to return a Saturday
        sat = pd.Timestamp("2024-01-06 12:00:00", tz="US/Eastern")  # Saturday
        with _mock.patch("photondata.utils.pd.Timestamp") as mock_ts:
            mock_ts.now.return_value = sat
            assert us_market_is_open() is False

    def test_us_trading_day_today_false_on_weekend(self):
        from photondata.utils import us_trading_day_today
        import unittest.mock as _mock
        sat = pd.Timestamp("2024-01-06 12:00:00", tz="US/Eastern")
        with _mock.patch("photondata.utils.pd.Timestamp") as mock_ts:
            mock_ts.now.return_value = sat
            assert us_trading_day_today() is False
