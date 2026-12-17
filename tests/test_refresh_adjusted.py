"""Tests for adjusted data daily refresh mechanism.

"""
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from photondata.core import FlexData


# ── Helpers ──────────────────────────────────────────────────────────

def _make_bars(symbol="AAPL", n=100, start="2020-01-01", close_base=100.0):
    dates = pd.bdate_range(start, periods=n, freq="B")
    rng = np.random.default_rng(42)
    close = close_base + rng.standard_normal(n).cumsum()
    return pd.DataFrame({
        "time": dates, "symbol": symbol,
        "open": close + rng.uniform(-1, 1, n),
        "high": close + abs(rng.standard_normal(n)),
        "low": close - abs(rng.standard_normal(n)),
        "close": close,
        "volume": rng.integers(1_000, 100_000, n).astype(float),
    })


def _freeze_et(hour, day="2026-04-01", tz="US/Eastern"):
    """Return a callable that replaces pd.Timestamp.now for a fixed ET time."""
    ts = pd.Timestamp(f"{day} {hour:02d}:00:00", tz=tz)
    def _now(*a, **kw):
        return ts
    return _now


# ── Stamp logic tests ───────────────────────────────────────────────

class TestAdjRefreshTarget:
    """Test _adj_refresh_target() timezone and business-day logic."""

    def test_weekday_after_6am(self):
        """Wednesday 10 AM ET → target = Wednesday."""
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            target = FlexData._adj_refresh_target()
        assert target == pd.Timestamp("2026-04-01")

    def test_weekday_before_6am(self):
        """Wednesday 3 AM ET → effective = Tuesday → target = Tuesday."""
        with patch.object(pd.Timestamp, "now", _freeze_et(3, "2026-04-01")):
            target = FlexData._adj_refresh_target()
        assert target == pd.Timestamp("2026-03-31")

    def test_saturday_morning(self):
        """Saturday 10 AM → effective = Saturday → rollback → Friday."""
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-04")):
            target = FlexData._adj_refresh_target()
        assert target == pd.Timestamp("2026-04-03")  # Friday

    def test_sunday_before_6am(self):
        """Sunday 4 AM → effective = Saturday → rollback → Friday."""
        with patch.object(pd.Timestamp, "now", _freeze_et(4, "2026-04-05")):
            target = FlexData._adj_refresh_target()
        assert target == pd.Timestamp("2026-04-03")  # Friday

    def test_monday_before_6am(self):
        """Monday 5 AM → effective = Sunday → rollback → Friday."""
        with patch.object(pd.Timestamp, "now", _freeze_et(5, "2026-04-06")):
            target = FlexData._adj_refresh_target()
        assert target == pd.Timestamp("2026-04-03")  # Friday

    def test_monday_after_6am(self):
        """Monday 7 AM ET → target = Monday."""
        with patch.object(pd.Timestamp, "now", _freeze_et(7, "2026-04-06")):
            target = FlexData._adj_refresh_target()
        assert target == pd.Timestamp("2026-04-06")

    def test_exactly_6am(self):
        """Wednesday 6 AM ET → target = Wednesday (6 is inclusive)."""
        with patch.object(pd.Timestamp, "now", _freeze_et(6, "2026-04-01")):
            target = FlexData._adj_refresh_target()
        assert target == pd.Timestamp("2026-04-01")


class TestAdjRefreshNeeded:
    """Test _adj_refresh_needed() against stored stamps."""

    def _make_db(self, tmp_path, stamp=None, source="polygon"):
        db = FlexData(str(tmp_path))
        if stamp is not None:
            meta = db._store.read_meta(source)
            meta["adj_refreshed_date"] = stamp
            db._store.write_meta(source, meta)
            (tmp_path / source).mkdir(parents=True, exist_ok=True)
        return db

    def test_no_stamp_needs_refresh(self, tmp_path):
        db = self._make_db(tmp_path)
        (tmp_path / "polygon").mkdir(parents=True, exist_ok=True)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            assert db._adj_refresh_needed("polygon") is True

    def test_stale_stamp_needs_refresh(self, tmp_path):
        db = self._make_db(tmp_path, stamp="2026-03-31", source="polygon")
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            assert db._adj_refresh_needed("polygon") is True

    def test_current_stamp_skips(self, tmp_path):
        db = self._make_db(tmp_path, stamp="2026-04-01", source="polygon")
        with patch.object(pd.Timestamp, "now", _freeze_et(14, "2026-04-01")):
            assert db._adj_refresh_needed("polygon") is False

    def test_weekend_with_friday_stamp_skips(self, tmp_path):
        db = self._make_db(tmp_path, stamp="2026-04-03", source="polygon")
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-04")):
            assert db._adj_refresh_needed("polygon") is False

    def test_monday_with_friday_stamp_after_6am_needs_refresh(self, tmp_path):
        db = self._make_db(tmp_path, stamp="2026-04-03", source="polygon")
        with patch.object(pd.Timestamp, "now", _freeze_et(7, "2026-04-06")):
            assert db._adj_refresh_needed("polygon") is True

    def test_monday_with_friday_stamp_before_6am_skips(self, tmp_path):
        """Monday 5 AM target=Friday, stamp=Friday → skip."""
        db = self._make_db(tmp_path, stamp="2026-04-03", source="polygon")
        with patch.object(pd.Timestamp, "now", _freeze_et(5, "2026-04-06")):
            assert db._adj_refresh_needed("polygon") is False


# ── Diff-detect tests ────────────────────────────────────────────────

class TestDiffDetect:
    """Test _diff_detect_changed_symbols().
    check_date is prev business day before target. For frozen time of
    2026-04-01 (Wednesday) 10 AM, target=Wed, check_date=Tuesday (2026-03-31).
    Test data starts at 2026-03-25 (5 bdays), so last bar is 2026-03-31.
    """

    def _setup_db(self, tmp_path, symbols, close_map=None):
        """Create a DB with adjusted daily data for given symbols."""
        db = FlexData(str(tmp_path))
        close_map = close_map or {}
        for sym in symbols:
            c = close_map.get(sym, 100.0)
            df = _make_bars(sym, n=5, start="2026-03-25", close_base=c)
            db._store.write_symbol("polygon", sym, df, "1d", True)
        state = db._store.rebuild_state("polygon")
        db._store.write_state("polygon", state)
        return db, state

    @pytest.mark.parametrize("day,hour,compare_day", [
        ("2026-09-08", 10, "2026-09-04"),  # after Labor Day
        ("2026-09-09", 5, "2026-09-04"),   # preserve pre-6am refresh policy
        ("2026-09-09", 10, "2026-09-08"),
        ("2026-04-06", 10, "2026-04-02"),  # after Good Friday
    ])
    def test_comparison_requests_one_session_with_inclusive_end(
        self, tmp_path, day, hour, compare_day,
    ):
        db = FlexData(str(tmp_path))
        for sym in ["AAPL", "MSFT"]:
            bars = _make_bars(sym, n=1, start=compare_day)
            bars["close"] = 100.0
            db._store.write_symbol("alpaca", sym, bars, "1d", True)
        state = db._store.rebuild_state("alpaca")

        def download(symbols, timeframe, *, start, end, adjusted):
            assert start == end == compare_day
            # A real adjustment must still be detected; MSFT is unchanged.
            return pd.DataFrame({"time": [pd.Timestamp(compare_day)] * 2,
                                 "symbol": symbols, "close": [50.0, 100.0]})

        connector = MagicMock()
        connector.download_bars_multi.side_effect = download
        with patch.object(pd.Timestamp, "now", _freeze_et(hour, day)):
            changed = db._diff_detect_changed_symbols(
                "alpaca", connector, ["AAPL", "MSFT"], state)
        assert changed == ["AAPL"]

    def test_no_changes_returns_empty(self, tmp_path):
        """When remote close matches cached, no symbols returned."""
        syms = ["AAPL", "MSFT", "GOOG"]
        db, state = self._setup_db(tmp_path, syms)
        # check_date = prev bday of target(2026-04-01) = 2026-03-31
        cached_closes = {}
        for sym in syms:
            df = db._store.read_symbol("polygon", sym, "1d", True,
                                        "2026-03-31", "2026-03-31", ["close"])
            cached_closes[sym] = float(df["close"].iloc[-1])
        remote = pd.DataFrame([
            {"symbol": sym, "close": cached_closes[sym],
             "time": pd.Timestamp("2026-03-31"),
             "open": 100, "high": 105, "low": 95, "volume": 10000}
            for sym in syms
        ])

        class FakeConnector:
            pass
        connector = FakeConnector()
        connector.download_bars_multi = MagicMock(return_value=remote)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert changed == []

    def test_missing_check_date_is_refreshed_as_unresolved(self, tmp_path):
        """Symbol without cached comparison data is conservatively refreshed."""
        syms = ["AAPL", "OLD"]
        db, state = self._setup_db(tmp_path, ["AAPL"])
        # "OLD" has adjusted data in state but not at check_date
        old_df = _make_bars("OLD", n=5, start="2026-01-01", close_base=50.0)
        db._store.write_symbol("polygon", "OLD", old_df, "1d", True)
        state = db._store.rebuild_state("polygon")
        db._store.write_state("polygon", state)
        cached_aapl = db._store.read_symbol("polygon", "AAPL", "1d", True,
                                              "2026-03-31", "2026-03-31", ["close"])
        aapl_close = float(cached_aapl["close"].iloc[-1])
        remote = pd.DataFrame([
            {"symbol": "AAPL", "close": aapl_close,
             "time": pd.Timestamp("2026-03-31"),
             "open": 100, "high": 105, "low": 95, "volume": 10000},
            {"symbol": "OLD", "close": 25.0,  # exists in remote but not in cache at check_date
             "time": pd.Timestamp("2026-03-31"),
             "open": 24, "high": 26, "low": 23, "volume": 5000},
        ])

        class FakeConnector:
            pass
        connector = FakeConnector()
        connector.download_bars_multi = MagicMock(return_value=remote)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert changed == ["OLD"]

    def test_remote_omission_is_refreshed_as_unresolved(self, tmp_path):
        syms = ["AAPL", "MSFT"]
        db, state = self._setup_db(tmp_path, syms)
        cached = db._store.read_symbol(
            "polygon", "AAPL", "1d", True,
            "2026-03-31", "2026-03-31", ["close"],
        )
        remote = pd.DataFrame([{
            "symbol": "AAPL", "close": float(cached["close"].iloc[-1]),
            "time": pd.Timestamp("2026-03-31"), "open": 100,
            "high": 105, "low": 95, "volume": 10000,
        }])
        connector = MagicMock()
        connector.download_bars_multi.return_value = remote

        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols(
                "polygon", connector, syms, state
            )

        assert changed == ["MSFT"]

    def test_split_detected(self, tmp_path):
        """When remote close differs from cached, symbol is returned."""
        syms = ["AAPL", "MSFT"]
        db, state = self._setup_db(tmp_path, syms)
        cached_aapl = db._store.read_symbol("polygon", "AAPL", "1d", True,
                                              "2026-03-31", "2026-03-31", ["close"])
        aapl_close = float(cached_aapl["close"].iloc[-1])
        msft_cached = db._store.read_symbol("polygon", "MSFT", "1d", True,
                                              "2026-03-31", "2026-03-31", ["close"])
        msft_close = float(msft_cached["close"].iloc[-1])
        remote = pd.DataFrame([
            {"symbol": "AAPL", "close": aapl_close / 2,  # split!
             "time": pd.Timestamp("2026-03-31"),
             "open": 50, "high": 55, "low": 45, "volume": 20000},
            {"symbol": "MSFT", "close": msft_close,  # unchanged
             "time": pd.Timestamp("2026-03-31"),
             "open": 100, "high": 105, "low": 95, "volume": 10000},
        ])

        class FakeConnector:
            pass
        connector = FakeConnector()
        connector.download_bars_multi = MagicMock(return_value=remote)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert changed == ["AAPL"]

    def test_fallback_on_error(self, tmp_path):
        """If remote fetch fails, all symbols returned (safe fallback)."""
        syms = ["AAPL", "MSFT"]
        db, state = self._setup_db(tmp_path, syms)

        class FakeConnector:
            pass
        connector = FakeConnector()
        connector.download_bars_multi = MagicMock(side_effect=Exception("API error"))
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert set(changed) == set(syms)

    def test_small_dividend_detected_via_relative_diff(self, tmp_path):
        """A 0.2% dividend on a $100 stock should be detected (rel_diff > 1e-3)."""
        syms = ["AAPL"]
        db, state = self._setup_db(tmp_path, syms)
        cached = db._store.read_symbol("polygon", "AAPL", "1d", True,
                                        "2026-03-31", "2026-03-31", ["close"])
        orig_close = float(cached["close"].iloc[-1])
        # Dividend adjusts by 0.2% (above 1e-3 non-Polygon threshold)
        remote = pd.DataFrame([
            {"symbol": "AAPL", "close": orig_close * 0.998,
             "time": pd.Timestamp("2026-03-31"),
             "open": 100, "high": 105, "low": 95, "volume": 10000},
        ])

        class FakeConnector:
            pass
        connector = FakeConnector()
        connector.download_bars_multi = MagicMock(return_value=remote)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert changed == ["AAPL"]

    def test_iex_sip_noise_ignored_for_non_polygon(self, tmp_path):
        """IEX/SIP feed drift (~0.05%) should NOT trigger refresh for non-Polygon."""
        syms = ["AAPL"]
        db, state = self._setup_db(tmp_path, syms)
        cached = db._store.read_symbol("polygon", "AAPL", "1d", True,
                                        "2026-03-31", "2026-03-31", ["close"])
        orig_close = float(cached["close"].iloc[-1])
        # 0.05% drift (typical IEX vs SIP) — below 1e-3 threshold
        remote = pd.DataFrame([
            {"symbol": "AAPL", "close": orig_close * 1.0005,
             "time": pd.Timestamp("2026-03-31"),
             "open": 100, "high": 105, "low": 95, "volume": 10000},
        ])

        class FakeConnector:
            pass
        connector = FakeConnector()
        connector.download_bars_multi = MagicMock(return_value=remote)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert changed == []

    def test_iex_sip_noise_detected_for_polygon(self, tmp_path):
        """Same 0.03% drift on PolygonConnector (exact threshold) IS detected."""
        syms = ["AAPL"]
        db, state = self._setup_db(tmp_path, syms)
        cached = db._store.read_symbol("polygon", "AAPL", "1d", True,
                                        "2026-03-31", "2026-03-31", ["close"])
        orig_close = float(cached["close"].iloc[-1])
        remote = pd.DataFrame([
            {"symbol": "AAPL", "close": orig_close * 1.0003,
             "time": pd.Timestamp("2026-03-31"),
             "open": 100, "high": 105, "low": 95, "volume": 10000},
        ])
        from photondata.connectors.polygon import PolygonConnector
        with patch.object(PolygonConnector, "__init__", lambda self: None):
            connector = PolygonConnector()
        connector.grouped_daily = MagicMock(return_value=remote)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert changed == ["AAPL"]

    def test_tiny_dividend_detected_for_alpaca(self, tmp_path):
        """A 0.05% dividend on AlpacaConnector (exact threshold) IS detected."""
        syms = ["AAPL", "MSFT"]
        db, state = self._setup_db(tmp_path, syms)
        closes = {
            sym: float(db._store.read_symbol("polygon", sym, "1d", True,
                                             "2026-03-31", "2026-03-31", ["close"])["close"].iloc[-1])
            for sym in syms
        }
        remote = pd.DataFrame([
            {"symbol": "AAPL", "close": closes["AAPL"] * 0.9995,
             "time": pd.Timestamp("2026-03-31")},
            {"symbol": "MSFT", "close": closes["MSFT"],
             "time": pd.Timestamp("2026-03-31")},
        ])
        from photondata.connectors.alpaca import AlpacaConnector
        with patch.object(AlpacaConnector, "__init__", lambda self: None):
            connector = AlpacaConnector()
        connector.download_bars_multi = MagicMock(return_value=remote)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            changed = db._diff_detect_changed_symbols("polygon", connector, syms, state)
        assert changed == ["AAPL"]


# ── refresh_adjusted integration tests ────────────────────────────────

class TestRefreshAdjusted:
    """Test the full refresh_adjusted() flow."""

    def _setup_db(self, tmp_path, symbols, source="polygon"):
        db = FlexData(str(tmp_path))
        for sym in symbols:
            df_adj = _make_bars(sym, n=5, start="2026-03-25", close_base=100.0)
            df_raw = _make_bars(sym, n=5, start="2026-03-25", close_base=100.0)
            db._store.write_symbol(source, sym, df_adj, "1d", True)
            db._store.write_symbol(source, sym, df_raw, "1d", False)
        state = db._store.rebuild_state(source)
        db._store.write_state(source, state)
        return db

    def test_skips_when_already_refreshed(self, tmp_path):
        db = self._setup_db(tmp_path, ["AAPL"])
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._stamp_adj_refreshed("polygon")
            result = db.refresh_adjusted(sources="polygon")
        assert result["polygon"]["status"] == "skipped"

    def test_force_overrides_stamp(self, tmp_path):
        db = self._setup_db(tmp_path, ["AAPL"])
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._stamp_adj_refreshed("polygon")
        fake_bars = _make_bars("AAPL", n=5, start="2026-03-25")
        with patch("photondata.core.get_connector") as mock_gc, \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            mock_conn = MagicMock()
            mock_conn.download_bars_multi = MagicMock(return_value=pd.DataFrame())
            mock_conn.download_bars = MagicMock(return_value=fake_bars)
            mock_gc.return_value = mock_conn
            result = db.refresh_adjusted(sources="polygon", force=True)
        assert result["polygon"]["status"] == "ok"

    def test_stamps_after_refresh(self, tmp_path):
        db = self._setup_db(tmp_path, ["AAPL"])
        fake_bars = _make_bars("AAPL", n=5, start="2026-03-25")
        with patch("photondata.core.get_connector") as mock_gc, \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            mock_conn = MagicMock()
            mock_conn.download_bars_multi = MagicMock(return_value=pd.DataFrame())
            mock_conn.download_bars = MagicMock(return_value=fake_bars)
            mock_gc.return_value = mock_conn
            db.refresh_adjusted(sources="polygon")
        meta = db._store.read_meta("polygon")
        assert meta["adj_refreshed_date"] == "2026-04-01"

    def test_empty_refresh_degrades_only_symbol_and_stamps_with_its_retry(self, tmp_path):
        db = self._setup_db(tmp_path, ["AAPL", "MSFT"])
        connector = MagicMock()
        connector.download_bars_multi.return_value = pd.DataFrame()
        connector.download_bars.side_effect = lambda symbol, *args: (
            pd.DataFrame() if symbol == "AAPL"
            else _make_bars("MSFT", n=5, start="2026-03-25")
        )

        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            result = db.refresh_adjusted(sources="polygon")

        assert result["polygon"]["status"] == "incomplete"
        assert result["polygon"]["refreshed"] == 1
        assert result["polygon"]["failed_symbols"] == ["AAPL"]
        assert result["polygon"]["failure_reasons"] == {
            "AAPL": "No adjusted data returned for AAPL/1d"
        }
        # The finished pass stamps the day; only the failed symbol stays due for reads that name it.
        meta = db._store.read_meta("polygon")
        assert meta["adj_refreshed_date"] == "2026-04-01"
        assert meta["adj_refresh_failed_symbols"] == ["AAPL"]
        with patch.object(pd.Timestamp, "now", _freeze_et(14, "2026-04-01")):
            assert db._adj_refresh_needed("polygon") is False
            assert db._adj_refresh_needed("polygon", ["MSFT"]) is False
            assert db._adj_refresh_needed("polygon", ["msft", "aapl"]) is True
            again = db.refresh_adjusted(sources="polygon")
        assert again["polygon"]["status"] == "skipped"
        assert again["polygon"]["failed_symbols"] == ["AAPL"]

    def test_a_named_retry_clears_the_failed_symbol(self, tmp_path):
        db = self._setup_db(tmp_path, ["AAPL", "MSFT"])
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._stamp_adj_refreshed("polygon", ["AAPL"])
        connector = MagicMock()
        connector.download_bars_multi.return_value = pd.DataFrame()
        connector.download_bars.return_value = _make_bars("AAPL", n=5, start="2026-03-25")

        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", _freeze_et(14, "2026-04-01")):
            skipped = db.refresh_adjusted(sources="polygon", symbols=["MSFT"])
            result = db.refresh_adjusted(sources="polygon", symbols=["AAPL"])

        assert skipped["polygon"]["status"] == "skipped"
        assert result["polygon"]["status"] == "ok"
        assert [call.args[0] for call in connector.download_bars.call_args_list] == ["AAPL"]
        meta = db._store.read_meta("polygon")
        assert meta["adj_refreshed_date"] == "2026-04-01"
        assert "adj_refresh_failed_symbols" not in meta

    def test_a_clean_pass_clears_yesterdays_failures(self, tmp_path):
        db = self._setup_db(tmp_path, ["AAPL"])
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-03-31")):
            db._stamp_adj_refreshed("polygon", ["AAPL"])
        connector = MagicMock()
        connector.download_bars_multi.return_value = pd.DataFrame()
        connector.download_bars.return_value = _make_bars("AAPL", n=5, start="2026-03-25")

        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            result = db.refresh_adjusted(sources="polygon")

        assert result["polygon"]["status"] == "ok"
        meta = db._store.read_meta("polygon")
        assert meta["adj_refreshed_date"] == "2026-04-01"
        assert "adj_refresh_failed_symbols" not in meta

    def test_raw_data_untouched(self, tmp_path):
        """Verify refresh only re-downloads adjusted, not raw."""
        db = self._setup_db(tmp_path, ["AAPL"])
        raw_before = db._store.read_symbol("polygon", "AAPL", "1d", False,
                                            None, None, None)
        with patch("photondata.core.get_connector") as mock_gc, \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            mock_conn = MagicMock()
            mock_conn.download_bars_multi = MagicMock(return_value=pd.DataFrame())
            mock_conn.download_bars = MagicMock(
                return_value=_make_bars("AAPL", n=5, start="2026-03-25"))
            mock_gc.return_value = mock_conn
            db.refresh_adjusted(sources="polygon")
        raw_after = db._store.read_symbol("polygon", "AAPL", "1d", False,
                                           None, None, None)
        pd.testing.assert_frame_equal(raw_before, raw_after)

    def test_diff_detect_limits_redownloads(self, tmp_path):
        """With diff-detect, only changed symbols trigger download_bars."""
        syms = ["AAPL", "MSFT", "GOOG"]
        db = self._setup_db(tmp_path, syms)
        # check_date = prev bday of target(2026-04-01) = 2026-03-31
        cached_closes = {}
        for sym in syms:
            df = db._store.read_symbol("polygon", sym, "1d", True,
                                        "2026-03-31", "2026-03-31", ["close"])
            cached_closes[sym] = float(df["close"].iloc[-1])
        # AAPL has a "split" — close is halved in remote
        remote = pd.DataFrame([
            {"symbol": "AAPL", "close": cached_closes["AAPL"] / 2,
             "time": pd.Timestamp("2026-03-31"),
             "open": 50, "high": 55, "low": 45, "volume": 20000},
            {"symbol": "MSFT", "close": cached_closes["MSFT"],
             "time": pd.Timestamp("2026-03-31"),
             "open": 300, "high": 305, "low": 295, "volume": 10000},
            {"symbol": "GOOG", "close": cached_closes["GOOG"],
             "time": pd.Timestamp("2026-03-31"),
             "open": 150, "high": 155, "low": 145, "volume": 15000},
        ])
        with patch("photondata.core.get_connector") as mock_gc, \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            mock_conn = MagicMock()
            mock_conn.download_bars_multi = MagicMock(return_value=remote)
            mock_conn.download_bars = MagicMock(
                return_value=_make_bars("AAPL", n=5, start="2026-03-25"))
            mock_gc.return_value = mock_conn
            result = db.refresh_adjusted(sources="polygon")
        # Only AAPL should have been re-downloaded
        assert result["polygon"]["refreshed"] == 1
        calls = mock_conn.download_bars.call_args_list
        downloaded_syms = [c[0][0] for c in calls]
        assert downloaded_syms == ["AAPL"]

    def test_requested_symbol_scope_does_not_touch_or_stamp_the_full_source(self, tmp_path):
        """Automatic one-symbol reads must not turn into source-wide maintenance."""
        db = self._setup_db(tmp_path, ["AAPL", "MSFT"])
        with patch("photondata.core.get_connector") as mock_gc, \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            mock_conn = MagicMock()
            # Empty comparison data exercises the conservative redownload path.
            mock_conn.download_bars_multi = MagicMock(return_value=pd.DataFrame())
            mock_conn.download_bars = MagicMock(
                return_value=_make_bars("AAPL", n=5, start="2026-03-25")
            )
            mock_gc.return_value = mock_conn
            result = db.refresh_adjusted(sources="polygon", symbols=["AAPL"])

        assert result["polygon"]["checked"] == 1
        assert [call.args[0] for call in mock_conn.download_bars.call_args_list] == ["AAPL"]
        assert "adj_refreshed_date" not in db._store.read_meta("polygon")

    def test_auto_discovers_sources(self, tmp_path):
        """When sources=None, discovers all sources with state.json."""
        db = self._setup_db(tmp_path, ["AAPL"], source="polygon")
        db._setup_db_helper = None  # just to have two sources
        # Create a second source
        for sym in ["SPY"]:
            df = _make_bars(sym, n=5, start="2026-03-25")
            db._store.write_symbol("alpaca", sym, df, "1d", True)
        state2 = db._store.rebuild_state("alpaca")
        db._store.write_state("alpaca", state2)
        with patch("photondata.core.get_connector") as mock_gc, \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            mock_conn = MagicMock()
            mock_conn.download_bars_multi = MagicMock(return_value=pd.DataFrame())
            mock_conn.download_bars = MagicMock(
                return_value=_make_bars("AAPL", n=5, start="2026-03-25"))
            mock_gc.return_value = mock_conn
            result = db.refresh_adjusted(sources=None)
        assert "polygon" in result
        assert "alpaca" in result


# ── ensure_data integration ───────────────────────────────────────────

class TestEnsureDataTriggersRefresh:
    """Verify _ensure_data auto-triggers refresh_adjusted for daily equities."""

    def _setup_db(self, tmp_path):
        db = FlexData(str(tmp_path))
        for sym in ["AAPL"]:
            df = _make_bars(sym, n=5, start="2026-03-25")
            db._store.write_symbol("polygon", sym, df, "1d", True)
            db._store.write_symbol("polygon", sym, df, "1d", False)
        state = db._store.rebuild_state("polygon")
        db._store.write_state("polygon", state)
        return db

    def test_triggers_when_stale(self, tmp_path):
        db = self._setup_db(tmp_path)
        with patch.object(db, "refresh_adjusted") as mock_refresh, \
             patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "download", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(db, "update", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._ensure_data(["AAPL"], start=None, end=None,
                           timeframe="1d", source="polygon",
                           market=None, force=False)
            # _resolve_source("polygon", None) -> "polygon"
            mock_refresh.assert_called_once_with(sources="polygon", symbols=["AAPL"])

    def test_required_sync_records_failed_adjusted_refresh(self, tmp_path):
        db = self._setup_db(tmp_path)
        refresh_result = {
            "polygon": {
                "status": "incomplete", "failed": 1,
                "failed_symbols": ["AAPL"],
                "failure_reasons": {"AAPL": "provider timeout"},
            }
        }
        with patch.object(db, "refresh_adjusted", return_value=refresh_result), \
             patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            outcome = db._ensure_data(
                ["AAPL"], start=None, end=None, timeframe="1d",
                source="polygon", market=None, force=False, require=True,
            )

        assert outcome["failed_symbols"] == ["AAPL"]
        assert outcome["failure_reasons"] == {"AAPL": "provider timeout"}

    def test_triggers_with_resolved_source(self, tmp_path):
        """Ensure resolved source (not raw) is passed to refresh_adjusted."""
        db = self._setup_db(tmp_path)
        # Simulate databento equities: source="databento", resolved="databento/equities"
        (tmp_path / "databento" / "equities").mkdir(parents=True, exist_ok=True)
        df = _make_bars("AAPL", n=5, start="2026-03-25")
        db._store.write_symbol("databento/equities", "AAPL", df, "1d", True)
        state = db._store.rebuild_state("databento/equities")
        db._store.write_state("databento/equities", state)
        with patch.object(db, "refresh_adjusted") as mock_refresh, \
             patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "download", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(db, "update", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._ensure_data(["AAPL"], start=None, end=None,
                           timeframe="1d", source="databento",
                           market="equities", force=False)
            mock_refresh.assert_called_once_with(
                sources="databento/equities", symbols=["AAPL"]
            )

    def test_does_not_trigger_when_stamped(self, tmp_path):
        db = self._setup_db(tmp_path)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._stamp_adj_refreshed("polygon")
        with patch.object(db, "refresh_adjusted") as mock_refresh, \
             patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "download", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(db, "update", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(pd.Timestamp, "now", _freeze_et(14, "2026-04-01")):
            db._ensure_data(["AAPL"], start=None, end=None,
                           timeframe="1d", source="polygon",
                           market=None, force=False)
            mock_refresh.assert_not_called()

    def test_triggers_under_a_current_stamp_only_for_a_failed_symbol(self, tmp_path):
        db = self._setup_db(tmp_path)
        with patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._stamp_adj_refreshed("polygon", ["AAPL", "SRNE"])
        with patch.object(db, "refresh_adjusted") as mock_refresh, \
             patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "download", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(db, "update", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(pd.Timestamp, "now", _freeze_et(14, "2026-04-01")):
            db._ensure_data(["AAPL"], start=None, end=None,
                           timeframe="1d", source="polygon",
                           market=None, force=False)
            mock_refresh.assert_called_once_with(sources="polygon", symbols=["AAPL"])

    def test_skips_for_intraday(self, tmp_path):
        """Adj refresh is daily-only; 5m should not trigger it."""
        db = self._setup_db(tmp_path)
        with patch.object(db, "refresh_adjusted") as mock_refresh, \
             patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "download", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(db, "update", return_value={"success": 0, "failed": 0, "failed_symbols": []}), \
             patch.object(pd.Timestamp, "now", _freeze_et(10, "2026-04-01")):
            db._ensure_data(["AAPL"], start=None, end=None,
                           timeframe="5m", source="polygon",
                           market=None, force=False)
            mock_refresh.assert_not_called()

    def test_skips_for_crypto(self, tmp_path):
        """Adj refresh is equities-only; crypto should not trigger it."""
        db = FlexData(str(tmp_path))
        with patch.object(db, "refresh_adjusted") as mock_refresh, \
             patch.object(db, "_has_api_credentials", return_value=False):
            db._ensure_data(["BTCUSDT"], start=None, end=None,
                           timeframe="1d", source="binance",
                           market="crypto", force=False)
            mock_refresh.assert_not_called()

    def test_skips_for_futures(self, tmp_path):
        """Adj refresh is equities-only; futures should not trigger it."""
        db = FlexData(str(tmp_path))
        with patch.object(db, "refresh_adjusted") as mock_refresh, \
             patch.object(db, "_has_api_credentials", return_value=False):
            db._ensure_data(["ES"], start=None, end=None,
                           timeframe="1d", source="databento",
                           market="futures", force=False)
            mock_refresh.assert_not_called()
