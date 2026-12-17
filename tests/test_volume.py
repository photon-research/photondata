"""Tests for volume estimation module."""
import numpy as np
import pandas as pd
import pytest
from datetime import time as dtime
from photondata.volume import (
    elapsed_fraction, estimate_eod_volume, build_volume_profile,
    estimate_volumes, _estimate_linear,
)


class TestElapsedFraction:
    def test_before_open(self):
        assert elapsed_fraction(pd.Timestamp("2026-02-28 09:00", tz="US/Eastern")) == 0.0

    def test_at_open(self):
        assert elapsed_fraction(pd.Timestamp("2026-02-28 09:30", tz="US/Eastern")) == 0.0

    def test_midday(self):
        frac = elapsed_fraction(pd.Timestamp("2026-02-28 12:45", tz="US/Eastern"))
        assert 0.49 < frac < 0.51  # 3h15m / 6h30m ≈ 0.5

    def test_at_close(self):
        assert elapsed_fraction(pd.Timestamp("2026-02-28 16:00", tz="US/Eastern")) == 1.0

    def test_after_close(self):
        assert elapsed_fraction(pd.Timestamp("2026-02-28 17:30", tz="US/Eastern")) == 1.0


class TestEstimateLinear:
    def test_half_day_doubles_volume(self):
        as_of = pd.Timestamp("2026-02-28 12:45", tz="US/Eastern")
        frac = elapsed_fraction(as_of)
        est = _estimate_linear(1_000_000, as_of)
        assert abs(est - 1_000_000 / frac) < 1.0

    def test_before_open_returns_nan(self):
        as_of = pd.Timestamp("2026-02-28 08:00", tz="US/Eastern")
        assert np.isnan(_estimate_linear(1_000_000, as_of))


class TestEstimateEodVolume:
    def test_linear_fallback_when_no_profile(self):
        as_of = pd.Timestamp("2026-02-28 13:00", tz="US/Eastern")
        est = estimate_eod_volume(5_000_000, as_of, profile=None)
        assert est > 5_000_000

    def test_zero_volume_returns_nan(self):
        as_of = pd.Timestamp("2026-02-28 13:00", tz="US/Eastern")
        assert np.isnan(estimate_eod_volume(0, as_of))

    def test_nan_volume_returns_nan(self):
        as_of = pd.Timestamp("2026-02-28 13:00", tz="US/Eastern")
        assert np.isnan(estimate_eod_volume(np.nan, as_of))

    def test_with_profile(self):
        profile = pd.Series(
            [0.1, 0.3, 0.6, 1.0],
            index=[dtime(10, 0), dtime(11, 0), dtime(13, 0), dtime(16, 0)],
        )
        as_of = pd.Timestamp("2026-02-28 13:00", tz="US/Eastern")
        est = estimate_eod_volume(600_000, as_of, profile=profile)
        assert abs(est - 1_000_000) < 1.0  # 600k / 0.6

    def test_profile_falls_back_to_linear_before_first_entry(self):
        profile = pd.Series(
            [0.5, 1.0],
            index=[dtime(12, 0), dtime(16, 0)],
        )
        as_of = pd.Timestamp("2026-02-28 10:00", tz="US/Eastern")
        est = estimate_eod_volume(100_000, as_of, profile=profile)
        # Should use linear since no profile entry at 10:00
        assert est > 100_000


class TestBuildVolumeProfile:
    def _make_intraday(self, n_days=5):
        """Create synthetic 5m bars for 2 days of trading."""
        days = pd.bdate_range("2026-01-05", periods=n_days)
        rng = np.random.default_rng(42)
        frames = []
        for day in days:
            times = pd.date_range(f"{day.date()} 09:30", f"{day.date()} 15:55", freq="5min")
            vol = rng.integers(1000, 10000, len(times)).astype(float)
            # Volume tends to be higher at open/close (U-shape)
            u_shape = np.linspace(2, 1, len(times) // 2).tolist() + np.linspace(1, 2, len(times) - len(times) // 2).tolist()
            vol = vol * u_shape
            frames.append(pd.DataFrame({"volume": vol}, index=times))
        return pd.concat(frames)

    def test_profile_shape(self):
        df = self._make_intraday()
        profile = build_volume_profile(df, lookback_days=5)
        assert not profile.empty
        assert profile.iloc[0] > 0
        assert abs(profile.iloc[-1] - 1.0) < 0.01  # last entry ~1.0

    def test_profile_monotonic(self):
        df = self._make_intraday()
        profile = build_volume_profile(df, lookback_days=5)
        assert profile.is_monotonic_increasing

    def test_lookback_limits_days(self):
        df = self._make_intraday(n_days=10)
        profile_5 = build_volume_profile(df, lookback_days=5)
        profile_10 = build_volume_profile(df, lookback_days=10)
        # Both should be valid but may differ slightly
        assert not profile_5.empty
        assert not profile_10.empty

    def test_empty_input(self):
        df = pd.DataFrame({"volume": []}, index=pd.DatetimeIndex([]))
        profile = build_volume_profile(df)
        assert profile.empty

    def test_mean_method(self):
        df = self._make_intraday()
        profile = build_volume_profile(df, method="mean")
        assert abs(profile.iloc[-1] - 1.0) < 0.01

    def test_zero_volume_day_ignored(self):
        """A day with all-zero volume shouldn't corrupt the profile."""
        df = self._make_intraday(n_days=5)
        # Add a day with zero volume
        zero_day = pd.Timestamp("2026-01-12")
        times = pd.date_range(f"{zero_day.date()} 09:30", f"{zero_day.date()} 15:55", freq="5min")
        zero_df = pd.DataFrame({"volume": 0.0}, index=times)
        df = pd.concat([df, zero_df])
        profile = build_volume_profile(df, lookback_days=10)
        assert not profile.empty
        assert np.isfinite(profile).all()
        assert abs(profile.iloc[-1] - 1.0) < 0.01


class TestEstimateVolumes:
    def test_modifies_volume_column(self):
        rt = pd.DataFrame({
            "time": [pd.Timestamp("2026-02-28")],
            "symbol": ["AAPL"],
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [103.0], "volume": [5_000_000.0],
        })
        as_of = pd.Timestamp("2026-02-28 13:00", tz="US/Eastern")
        result = estimate_volumes(rt, as_of)
        assert result.iloc[0]["volume"] > 5_000_000  # scaled up

    def test_no_volume_column_noop(self):
        rt = pd.DataFrame({"time": [pd.Timestamp("2026-02-28")], "symbol": ["AAPL"]})
        result = estimate_volumes(rt, pd.Timestamp("2026-02-28 13:00", tz="US/Eastern"))
        assert "volume" not in result.columns

    def test_does_not_mutate_input(self):
        rt = pd.DataFrame({"volume": [1_000_000.0]})
        as_of = pd.Timestamp("2026-02-28 13:00", tz="US/Eastern")
        _ = estimate_volumes(rt, as_of)
        assert rt.iloc[0]["volume"] == 1_000_000.0
