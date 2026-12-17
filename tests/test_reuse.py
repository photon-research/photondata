"""Tests for ticker reuse handling: map I/O, entity-aware get(), detect_reuse()."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
import pytest
from photondata.storage import ParquetStore, _validate_reuse_map
from photondata.core import FlexData, _ts_max, _ts_min


@pytest.fixture
def store(tmp_path):
    return ParquetStore(tmp_path)


def _daily_bars(symbol, start, n, base_price=100.0, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n, freq="B")
    close = base_price + rng.standard_normal(n).cumsum()
    return pd.DataFrame({
        "time": dates, "symbol": symbol,
        "open": close + rng.uniform(-0.5, 0.5, n),
        "high": close + abs(rng.standard_normal(n)),
        "low": close - abs(rng.standard_normal(n)),
        "close": close,
        "volume": rng.integers(1_000, 100_000, n).astype(float),
        "vwap": close + rng.uniform(-0.2, 0.2, n),
        "cnt": rng.integers(100, 5000, n).astype(float),
    })


SAMPLE_REUSE_MAP = {
    "V": {
        "current": {"name": "VISA INC", "figi": "BBG000PSKYX7", "start": "2008-03-19"},
        "prior": [
            {"name": "VIVENDI ADS", "figi": None, "start": None, "end": "2006-08-03"}
        ]
    }
}

def _intraday_2bars_et(symbol: str, day: str) -> pd.DataFrame:
    t0 = pd.Timestamp(f"{day} 10:00:00").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    t1 = pd.Timestamp(f"{day} 11:00:00").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    return pd.DataFrame({
        "time": [t0, t1],
        "symbol": [symbol, symbol],
        "open": [1.0, 2.0],
        "high": [1.0, 2.0],
        "low": [1.0, 2.0],
        "close": [1.0, 2.0],
        "volume": [10.0, 20.0],
    })


@pytest.fixture
def fd_with_reuse(tmp_path):
    """FlexData instance with V (reuse) and AAPL (no reuse) daily data + reuse map."""
    fd = FlexData(str(tmp_path), show_progress=False)
    source = "polygon"
    src_dir = tmp_path / source / "bars" / "1d" / "adjusted"
    src_dir.mkdir(parents=True)
    # V: Vivendi data 2004-2006, gap, Visa data 2008-2010
    df_vivendi = _daily_bars("V", "2004-01-05", 600, base_price=30.0, seed=10)
    df_visa = _daily_bars("V", "2008-03-19", 500, base_price=60.0, seed=20)
    df_v = pd.concat([df_vivendi, df_visa], ignore_index=True)
    df_v.to_parquet(src_dir / "V.parquet", index=False, compression="zstd")
    # AAPL: continuous data 2010-2014
    df_aapl = _daily_bars("AAPL", "2010-01-04", 1000, base_price=200.0, seed=30)
    df_aapl.to_parquet(src_dir / "AAPL.parquet", index=False, compression="zstd")
    # Write reuse map
    fd._store.write_reuse_map(source, SAMPLE_REUSE_MAP)
    return fd


# ── Phase A1: Reuse map I/O + validation ─────────────────────────────

class TestReuseMapIO:
    def test_write_read_roundtrip(self, store):
        store.write_reuse_map("polygon", SAMPLE_REUSE_MAP)
        loaded = store.read_reuse_map("polygon")
        assert loaded == SAMPLE_REUSE_MAP

    def test_empty_map_loads(self, store):
        store.write_reuse_map("polygon", {})
        loaded = store.read_reuse_map("polygon")
        assert loaded == {}

    def test_missing_current_start_raises(self):
        bad = {"X": {"current": {"name": "FOO"}, "prior": []}}
        with pytest.raises(ValueError, match="X.*current.*start"):
            _validate_reuse_map(bad)

    def test_missing_prior_end_raises(self):
        bad = {"X": {"current": {"start": "2020-01-01"}, "prior": [{"name": "OLD"}]}}
        with pytest.raises(ValueError, match="X.*prior.*end"):
            _validate_reuse_map(bad)

    def test_overlap_raises(self):
        bad = {
            "X": {
                "current": {"start": "2005-01-01"},
                "prior": [{"end": "2006-01-01"}]
            }
        }
        with pytest.raises(ValueError, match="X.*prior.*before.*current"):
            _validate_reuse_map(bad)

    def test_null_current_start_raises(self):
        bad = {"X": {"current": {"start": None}, "prior": []}}
        with pytest.raises(ValueError, match="X.*current.start.*None"):
            _validate_reuse_map(bad)

    def test_multiple_priors_valid(self):
        data = {
            "X": {
                "current": {"start": "2020-01-01"},
                "prior": [
                    {"name": "CO_A", "end": "2010-06-01"},
                    {"name": "CO_B", "end": "2015-12-01"},
                ]
            }
        }
        _validate_reuse_map(data)  # should not raise

    def test_multiple_priors_wrong_order_raises(self):
        bad = {
            "X": {
                "current": {"start": "2020-01-01"},
                "prior": [
                    {"name": "CO_B", "end": "2015-12-01"},
                    {"name": "CO_A", "end": "2010-06-01"},
                ]
            }
        }
        with pytest.raises(ValueError, match="X.*prior.*not after"):
            _validate_reuse_map(bad)

    def test_read_caches_and_write_invalidates(self, store):
        store.write_reuse_map("polygon", SAMPLE_REUSE_MAP)
        m1 = store.read_reuse_map("polygon")
        m2 = store.read_reuse_map("polygon")
        assert m1 is m2  # same object from cache
        updated = {**SAMPLE_REUSE_MAP, "X": {"current": {"start": "2020-01-01"}, "prior": []}}
        store.write_reuse_map("polygon", updated)
        m3 = store.read_reuse_map("polygon")
        assert m3 is not m1  # cache invalidated
        assert "X" in m3


# ── Phase A2: Entity-aware get() ─────────────────────────────────────

class TestParseEntitySymbols:
    def test_no_at(self):
        clean, overrides = FlexData._parse_entity_symbols("AAPL")
        assert clean == "AAPL"
        assert overrides == {}

    def test_single_at(self):
        clean, overrides = FlexData._parse_entity_symbols("V@VIVENDI")
        assert clean == "V"
        assert overrides == {"V": "VIVENDI"}

    def test_list_mixed(self):
        clean, overrides = FlexData._parse_entity_symbols(["V@VIVENDI", "AAPL"])
        assert clean == ["V", "AAPL"]
        assert overrides == {"V": "VIVENDI"}

    def test_empty_after_at(self):
        clean, overrides = FlexData._parse_entity_symbols("V@")
        assert clean == "V@"
        assert overrides == {}


class TestTsMaxMin:
    def test_ts_max_none_left(self):
        t = pd.Timestamp("2020-01-01")
        assert _ts_max(None, t) == t

    def test_ts_max_none_right(self):
        t = pd.Timestamp("2020-01-01")
        assert _ts_max(t, None) == t

    def test_ts_max_both(self):
        a, b = pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")
        assert _ts_max(a, b) == b

    def test_ts_min_both(self):
        a, b = pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")
        assert _ts_min(a, b) == a

    def test_ts_min_none(self):
        t = pd.Timestamp("2020-01-01")
        assert _ts_min(None, t) == t

    def test_ts_max_both_none(self):
        assert _ts_max(None, None) is None

    def test_ts_min_both_none(self):
        assert _ts_min(None, None) is None


class TestResolveEntityFilter:
    def test_current_in_map(self):
        es, ee = FlexData._resolve_entity_filter("V", "current", None, None, SAMPLE_REUSE_MAP)
        assert es == pd.Timestamp("2008-03-19")
        assert ee is None

    def test_current_not_in_map(self):
        es, ee = FlexData._resolve_entity_filter("AAPL", "current", None, None, SAMPLE_REUSE_MAP)
        assert es is None
        assert ee is None

    def test_current_user_start_wins(self):
        user_start = pd.Timestamp("2010-01-01")
        es, ee = FlexData._resolve_entity_filter("V", "current", user_start, None, SAMPLE_REUSE_MAP)
        assert es == user_start  # 2010 > 2008, user wins

    def test_all_passthrough(self):
        es, ee = FlexData._resolve_entity_filter("V", "all", None, None, SAMPLE_REUSE_MAP)
        assert es is None
        assert ee is None

    def test_named_entity(self):
        es, ee = FlexData._resolve_entity_filter("V", "VIVENDI", None, None, SAMPLE_REUSE_MAP)
        assert es is None  # prior.start is None
        assert ee == pd.Timestamp("2006-08-03 23:59:59.999999999")

    def test_positional_entity(self):
        es, ee = FlexData._resolve_entity_filter("V", "1", None, None, SAMPLE_REUSE_MAP)
        assert ee == pd.Timestamp("2006-08-03 23:59:59.999999999")

class TestEntityFilterIntraday:
    def test_intraday_prior_entity_includes_end_date(self, tmp_path):
        """Regression: prior entity end YYYY-MM-DD must include whole day for intraday."""
        fd = FlexData(str(tmp_path), show_progress=False)
        fd._store.write_reuse_map("polygon", SAMPLE_REUSE_MAP)
        # Seed intraday bars on the prior end date and the next day.
        df = pd.concat([
            _intraday_2bars_et("V", "2006-08-03"),
            _intraday_2bars_et("V", "2006-08-04"),
        ], ignore_index=True)
        fd._store.write_symbol("polygon", "V", df, "1h", adjusted=False)
        fd._store.set_intraday_time_basis_utc("polygon")
        out = fd.get("V@1", timeframe="1h", adjusted=False, source="polygon", session="rth", sync=False)
        assert not out.empty
        assert out.index.min().date() == pd.Timestamp("2006-08-03").date()
        assert out.index.max().date() == pd.Timestamp("2006-08-03").date()
        assert len(out) == 2

    def test_intraday_multi_symbol_entity_override_filters_in_et(self, tmp_path):
        """Multi-symbol stacked path must apply entity bounds in ET (not UTC)."""
        fd = FlexData(str(tmp_path), show_progress=False)
        fd._store.write_reuse_map("polygon", SAMPLE_REUSE_MAP)
        df_v = pd.concat([
            _intraday_2bars_et("V", "2006-08-03"),
            _intraday_2bars_et("V", "2006-08-04"),
        ], ignore_index=True)
        df_aapl = _intraday_2bars_et("AAPL", "2006-08-04")
        fd._store.write_symbol("polygon", "V", df_v, "1h", adjusted=False)
        fd._store.write_symbol("polygon", "AAPL", df_aapl, "1h", adjusted=False)
        fd._store.set_intraday_time_basis_utc("polygon")
        out = fd.get(["V@1", "AAPL"], timeframe="1h", adjusted=False, source="polygon", session="rth", sync=False)
        assert set(out.index.get_level_values("symbol").unique()) == {"V", "AAPL"}
        v = out.xs("V", level="symbol")
        a = out.xs("AAPL", level="symbol")
        assert len(v) == 2
        assert v.index.min().date() == pd.Timestamp("2006-08-03").date()
        assert v.index.max().date() == pd.Timestamp("2006-08-03").date()
        assert len(a) == 2

    def test_named_not_found_raises(self):
        with pytest.raises(ValueError, match="NONEXISTENT"):
            FlexData._resolve_entity_filter("V", "NONEXISTENT", None, None, SAMPLE_REUSE_MAP)

    def test_no_entry_raises(self):
        with pytest.raises(ValueError, match="AAPL.*no reuse"):
            FlexData._resolve_entity_filter("AAPL", "VIVENDI", None, None, SAMPLE_REUSE_MAP)

    def test_named_entity_with_user_end_intersection(self):
        user_end = pd.Timestamp("2005-06-01")
        es, ee = FlexData._resolve_entity_filter("V", "VIVENDI", None, user_end, SAMPLE_REUSE_MAP)
        assert es is None
        assert ee == user_end  # user_end < prior_end, so user wins

    def test_positional_zero_raises(self):
        with pytest.raises(ValueError, match="out of range"):
            FlexData._resolve_entity_filter("V", "0", None, None, SAMPLE_REUSE_MAP)

    def test_current_entity_start_wins_over_user(self):
        user_start = pd.Timestamp("2005-01-01")
        es, ee = FlexData._resolve_entity_filter("V", "current", user_start, None, SAMPLE_REUSE_MAP)
        assert es == pd.Timestamp("2008-03-19")  # entity start > user start, entity wins


class TestEntityGet:
    """Integration tests using fd_with_reuse fixture."""

    def test_get_default_entity_current(self, fd_with_reuse):
        df = fd_with_reuse.get("V", realtime=False, source="polygon")
        assert df.index.min() >= pd.Timestamp("2008-03-19")
        assert "entity" not in df.columns

    def test_get_entity_all(self, fd_with_reuse):
        df = fd_with_reuse.get("V", entity="all", realtime=False, source="polygon")
        assert df.index.min() < pd.Timestamp("2008-03-19")
        assert "entity" in df.columns
        assert set(df["entity"].dropna().unique()) == {"VIVENDI ADS", "VISA INC"}

    def test_get_at_syntax_prior(self, fd_with_reuse):
        df = fd_with_reuse.get("V@VIVENDI", realtime=False, source="polygon")
        assert df.index.max() <= pd.Timestamp("2006-08-03")

    def test_get_at_positional(self, fd_with_reuse):
        df = fd_with_reuse.get("V@1", realtime=False, source="polygon")
        assert df.index.max() <= pd.Timestamp("2006-08-03")

    def test_get_no_reuse_entry(self, fd_with_reuse):
        df = fd_with_reuse.get("AAPL", realtime=False, source="polygon")
        assert not df.empty
        assert "entity" not in df.columns

    def test_get_user_start_wins(self, fd_with_reuse):
        df = fd_with_reuse.get("V", start="2010-01-01", realtime=False, source="polygon")
        assert df.index.min() >= pd.Timestamp("2010-01-01")

    def test_get_tz_aware_bounds_do_not_crash(self, fd_with_reuse):
        """Regression: tz-aware user bounds must not crash entity filtering comparisons."""
        start = pd.Timestamp("2010-01-01 00:00:00", tz="America/New_York")
        end = pd.Timestamp("2011-01-01 00:00:00", tz="America/New_York")
        df = fd_with_reuse.get("V", start=start, end=end, realtime=False, source="polygon")
        assert df.index.min() >= pd.Timestamp("2010-01-01")

    def test_get_nonexistent_entity_raises(self, fd_with_reuse):
        with pytest.raises(ValueError, match="NONEXISTENT"):
            fd_with_reuse.get("V@NONEXISTENT", realtime=False, source="polygon")

    def test_multi_default_filters_reuse(self, fd_with_reuse):
        df = fd_with_reuse.get(["V", "AAPL"], realtime=False, source="polygon")
        v_data = df.xs("V", level="symbol")
        assert v_data.index.min() >= pd.Timestamp("2008-03-19")
        aapl_data = df.xs("AAPL", level="symbol")
        assert not aapl_data.empty

    def test_multi_entity_all(self, fd_with_reuse):
        df = fd_with_reuse.get(["V", "AAPL"], entity="all", realtime=False, source="polygon")
        v_data = df.xs("V", level="symbol")
        assert v_data.index.min() < pd.Timestamp("2008-03-19")
        assert "entity" in df.columns

    def test_multi_at_override_with_non_reuse(self, fd_with_reuse):
        """V@VIVENDI + AAPL: V gets prior bounds, AAPL untouched, no entity column."""
        df = fd_with_reuse.get(["V@VIVENDI", "AAPL"], realtime=False, source="polygon")
        v_data = df.xs("V", level="symbol")
        assert v_data.index.max() <= pd.Timestamp("2006-08-03")
        aapl_data = df.xs("AAPL", level="symbol")
        assert not aapl_data.empty
        assert "entity" not in df.columns

    def test_multi_wide_no_entity_column(self, fd_with_reuse):
        df = fd_with_reuse.get(["V", "AAPL"], stack=False, realtime=False, source="polygon")
        assert isinstance(df.columns, pd.MultiIndex) or "entity" not in df.columns
        # V should still be filtered
        v_col = df[("close", "V")] if isinstance(df.columns, pd.MultiIndex) else df["V"]
        assert v_col.first_valid_index() >= pd.Timestamp("2008-03-19")


# ── Phase B: detect_reuse() ──────────────────────────────────────────

class TestDetectReuse:
    def _make_fd_with_gap(self, tmp_path, sym="TEST"):
        """Create FlexData with a symbol that has a large gap in daily data."""
        fd = FlexData(str(tmp_path), show_progress=False)
        source = "polygon"
        src_dir = tmp_path / source / "bars" / "1d" / "adjusted"
        src_dir.mkdir(parents=True)
        # Data with gap: 2004-2006 then 2008-2010
        df_old = _daily_bars(sym, "2004-01-05", 500, base_price=30.0, seed=10)
        df_new = _daily_bars(sym, "2008-03-19", 500, base_price=60.0, seed=20)
        df = pd.concat([df_old, df_new], ignore_index=True)
        df.to_parquet(src_dir / f"{sym}.parquet", index=False, compression="zstd")
        return fd

    def test_detect_different_figi(self, tmp_path, monkeypatch):
        fd = self._make_fd_with_gap(tmp_path, "TEST")
        mock_details = MagicMock(side_effect=lambda sym, date=None: {
            "name": "OLD CO" if date and date < "2007" else "NEW CO",
            "composite_figi": "FIGI_OLD" if date and date < "2007" else "FIGI_NEW",
        })
        connector = fd._get_connector("polygon")
        monkeypatch.setattr(connector, "fetch_ticker_details", mock_details)
        result = fd.detect_reuse(["TEST"], merge=False)
        assert "TEST" in result
        assert result["TEST"]["current"]["name"] == "NEW CO"
        assert result["TEST"]["prior"][0]["name"] == "OLD CO"

    def test_detect_same_figi_no_reuse(self, tmp_path, monkeypatch):
        fd = self._make_fd_with_gap(tmp_path, "TEST")
        mock_details = MagicMock(return_value={
            "name": "SAME CO", "composite_figi": "FIGI_SAME"
        })
        connector = fd._get_connector("polygon")
        monkeypatch.setattr(connector, "fetch_ticker_details", mock_details)
        result = fd.detect_reuse(["TEST"], merge=False)
        assert result == {}

    def test_merge_preserves_existing(self, tmp_path, monkeypatch):
        fd = self._make_fd_with_gap(tmp_path, "TEST")
        # Pre-populate reuse map with existing entry
        existing = {"PREV": {"current": {"start": "2020-01-01"}, "prior": []}}
        fd._store.write_reuse_map("polygon", existing)
        mock_details = MagicMock(side_effect=lambda sym, date=None: {
            "name": "OLD" if date and date < "2007" else "NEW",
            "composite_figi": "F1" if date and date < "2007" else "F2",
        })
        connector = fd._get_connector("polygon")
        monkeypatch.setattr(connector, "fetch_ticker_details", mock_details)
        fd.detect_reuse(["TEST"], merge=True)
        loaded = fd._store.read_reuse_map("polygon")
        assert "PREV" in loaded
        assert "TEST" in loaded

    def test_idempotency(self, tmp_path, monkeypatch):
        fd = self._make_fd_with_gap(tmp_path, "TEST")
        mock_details = MagicMock(side_effect=lambda sym, date=None: {
            "name": "OLD" if date and date < "2007" else "NEW",
            "composite_figi": "F1" if date and date < "2007" else "F2",
        })
        connector = fd._get_connector("polygon")
        monkeypatch.setattr(connector, "fetch_ticker_details", mock_details)
        r1 = fd.detect_reuse(["TEST"], merge=True)
        assert "TEST" in r1
        # Second run — TEST is already in reuse map, should be skipped
        mock_details.reset_mock()
        r2 = fd.detect_reuse(["TEST"], merge=True)
        assert r2 == {}
        mock_details.assert_not_called()

    def test_rename_map_symbols_excluded(self, tmp_path, monkeypatch):
        fd = self._make_fd_with_gap(tmp_path, "QQQ")
        # Put QQQ in rename map so it's excluded from reuse detection
        rename_data = {"QQQ": [
            {"ticker": "QQQQ", "start": None, "end": "2011-03-21"},
            {"ticker": "QQQ", "start": "2011-03-22", "end": None},
        ]}
        fd._store.write_rename_map("polygon", rename_data)
        mock_details = MagicMock()
        connector = fd._get_connector("polygon")
        monkeypatch.setattr(connector, "fetch_ticker_details", mock_details)
        result = fd.detect_reuse(["QQQ"], merge=False)
        assert result == {}
        mock_details.assert_not_called()

    def test_detect_unsorted_parquet(self, tmp_path, monkeypatch):
        """Ensure gap detection works even if parquet rows aren't chronological."""
        fd = FlexData(str(tmp_path), show_progress=False)
        src_dir = tmp_path / "polygon" / "bars" / "1d" / "adjusted"
        src_dir.mkdir(parents=True)
        df_old = _daily_bars("X", "2004-01-05", 500, seed=10)
        df_new = _daily_bars("X", "2008-03-19", 500, seed=20)
        # Reverse order so parquet is NOT chronological
        df = pd.concat([df_new, df_old], ignore_index=True)
        df.to_parquet(src_dir / "X.parquet", index=False, compression="zstd")
        mock_details = MagicMock(side_effect=lambda sym, date=None: {
            "name": "OLD" if date and date < "2007" else "NEW",
            "composite_figi": "F1" if date and date < "2007" else "F2",
        })
        connector = fd._get_connector("polygon")
        monkeypatch.setattr(connector, "fetch_ticker_details", mock_details)
        result = fd.detect_reuse(["X"], merge=False)
        assert "X" in result
        assert result["X"]["prior"][0]["name"] == "OLD"
