"""Tests for Alpaca bulk download fast-path in FlexData.download()."""
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from photondata.core import FlexData, _can_use_alpaca_bulk
from photondata.connectors.base import BaseConnector


def _make_bars(symbol="AAPL", n=50, start="2020-01-01"):
    dates = pd.bdate_range(start, periods=n, freq="B")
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


def _make_stacked_bars(symbols, n=50, start="2020-01-01"):
    return pd.concat([_make_bars(s, n, start) for s in symbols], ignore_index=True)


class _BulkConnector(BaseConnector):
    """Fake connector with download_bars_multi support."""
    def __init__(self, multi_data=None, single_data=None):
        self._multi_data = multi_data or {}
        self._single_data = single_data or {}
    def download_bars(self, symbol, timeframe, start, end, adjusted):
        key = (symbol, timeframe, adjusted)
        if key in self._single_data:
            return self._single_data[key].copy()
        return _make_bars(symbol).copy()
    def download_bars_multi(self, symbols, timeframe, start, end, adjusted, **kw):
        key = (tuple(symbols), adjusted)
        if key in self._multi_data:
            return self._multi_data[key].copy()
        return _make_stacked_bars(symbols)
    def list_symbols(self, market="stocks", type="CS"):
        return []


class _NoBulkConnector(BaseConnector):
    """Connector without download_bars_multi."""
    def download_bars(self, symbol, timeframe, start, end, adjusted):
        return _make_bars(symbol).copy()
    def list_symbols(self, market="stocks", type="CS"):
        return []


# ── _can_use_alpaca_bulk tests ──

class TestCanUseAlpacaBulk:
    def test_true_all_conditions_met(self):
        c = _BulkConnector()
        assert _can_use_alpaca_bulk(c, "alpaca", None, 25) is True
        assert _can_use_alpaca_bulk(c, "alpaca", "equities", 20) is True
        assert _can_use_alpaca_bulk(c, "alpaca", "stocks", 100) is True

    def test_false_wrong_source(self):
        c = _BulkConnector()
        assert _can_use_alpaca_bulk(c, "polygon", None, 25) is False
        assert _can_use_alpaca_bulk(c, "databento", "equities", 25) is False

    def test_false_too_few_symbols(self):
        c = _BulkConnector()
        assert _can_use_alpaca_bulk(c, "alpaca", None, 5) is False
        assert _can_use_alpaca_bulk(c, "alpaca", None, 19) is False

    def test_false_no_method(self):
        c = _NoBulkConnector()
        assert _can_use_alpaca_bulk(c, "alpaca", None, 25) is False

    def test_false_wrong_market(self):
        c = _BulkConnector()
        assert _can_use_alpaca_bulk(c, "alpaca", "crypto", 25) is False
        assert _can_use_alpaca_bulk(c, "alpaca", "futures", 25) is False

    def test_custom_min_symbols(self):
        c = _BulkConnector()
        assert _can_use_alpaca_bulk(c, "alpaca", None, 5, min_symbols=5) is True
        assert _can_use_alpaca_bulk(c, "alpaca", None, 4, min_symbols=5) is False


# ── Integration tests (mocked connector + store) ──

@pytest.fixture
def db(tmp_path):
    return FlexData(str(tmp_path))


class TestDownloadBulkPath:
    def test_download_uses_bulk_when_eligible(self, db):
        syms = [f"SYM{i}" for i in range(25)]
        connector = _BulkConnector()
        with patch("photondata.core.get_connector", return_value=connector):
            result = db.download(syms, source="alpaca", timeframe="1d")
        assert result["success"] == 25
        assert result["failed"] == 0

    def test_download_falls_back_for_missing(self, db):
        """Bulk returns data for 2 of 3 requested symbols (with 20+ total); 3rd falls back."""
        syms = [f"SYM{i}" for i in range(22)]
        bulk_syms = syms[:20]
        adj_data = _make_stacked_bars(bulk_syms)
        raw_data = _make_stacked_bars(bulk_syms)
        connector = _BulkConnector(
            multi_data={
                (tuple(syms), True): adj_data,
                (tuple(syms), False): raw_data,
            },
        )
        with patch("photondata.core.get_connector", return_value=connector):
            result = db.download(syms, source="alpaca", timeframe="1d")
        # 20 from bulk + 2 from per-symbol fallback
        assert result["success"] == 22
        assert result["failed"] == 0

    def test_download_bulk_disabled_via_config(self, db):
        db._connector_options["alpaca"] = {"use_bulk_bars": False}
        syms = [f"SYM{i}" for i in range(25)]
        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(side_effect=AssertionError("should not be called"))
        with patch("photondata.core.get_connector", return_value=connector):
            result = db.download(syms, source="alpaca", timeframe="1d")
        assert result["success"] == 25
        connector.download_bars_multi.assert_not_called()

    def test_download_skips_bulk_for_small_list(self, db):
        syms = ["AAPL", "MSFT"]
        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(side_effect=AssertionError("should not be called"))
        with patch("photondata.core.get_connector", return_value=connector):
            result = db.download(syms, source="alpaca", timeframe="1d")
        assert result["success"] == 2
        connector.download_bars_multi.assert_not_called()

    def test_small_download_requires_adjusted_and_raw_lanes(self, db):
        connector = _BulkConnector()

        def single(symbol, timeframe, start, end, adjusted):
            return _make_bars(symbol, n=1, start="2026-03-31") \
                if adjusted else pd.DataFrame()

        connector.download_bars = MagicMock(side_effect=single)
        with patch("photondata.core.get_connector", return_value=connector):
            result = db.download(
                ["AAPL", "MSFT"], source="alpaca", timeframe="1d",
                start="2026-03-31", end="2026-03-31", detailed=True,
            )

        assert result["success"] == 0
        assert result["failed"] == 2
        assert set(result["failed_symbols"]) == {"AAPL", "MSFT"}
        assert all("raw" in reason for reason in result["failure_reasons"].values())
        for symbol in ("AAPL", "MSFT"):
            assert db._store.read_symbol(
                "alpaca", symbol, "1d", True
            ).index.max() == pd.Timestamp("2026-03-31")

    def test_bulk_download_records_failed_lane_and_preserves_healthy_lanes(self, db):
        syms = [f"SYM{i}" for i in range(20)]
        failed_symbol = syms[-1]
        adjusted = _make_stacked_bars(syms[:-1], n=1, start="2026-03-31")
        adjusted.attrs["_flexdata_failed_symbols"] = {
            failed_symbol: "RuntimeError: adjusted batch failed"
        }
        raw = _make_stacked_bars(syms, n=1, start="2026-03-31")
        connector = _BulkConnector(
            multi_data={
                (tuple(syms), True): adjusted,
                (tuple(syms), False): raw,
            },
        )

        with patch("photondata.core.get_connector", return_value=connector):
            result = db.download(
                syms, source="alpaca", timeframe="1d",
                start="2026-03-31", end="2026-03-31", detailed=True,
            )

        assert result["success"] == 19
        assert result["failed"] == 1
        assert result["failed_symbols"] == [failed_symbol]
        assert result["failure_reasons"] == {
            failed_symbol: "1d/adjusted: RuntimeError: adjusted batch failed"
        }
        assert db._store.read_symbol(
            "alpaca", failed_symbol, "1d", False
        ).index.max() == pd.Timestamp("2026-03-31")
        assert db._store.read_symbol(
            "alpaca", syms[0], "1d", True
        ).index.max() == pd.Timestamp("2026-03-31")

    def test_download_bulk_intraday(self, db):
        syms = [f"SYM{i}" for i in range(25)]
        connector = _BulkConnector()
        with patch("photondata.core.get_connector", return_value=connector):
            result = db.download(syms, source="alpaca", timeframe="5m")
        assert result["success"] == 25
        assert result["failed"] == 0


# ── Update bulk fast-path tests ──

def _seed_state_and_data(db, syms, source="alpaca", tf="1d",
                         end_date="2026-03-27", n_bars=50):
    """Write parquet + state so that update() finds existing data."""
    for sym in syms:
        df = _make_bars(sym, n=n_bars, start="2025-01-02")
        df["time"] = pd.bdate_range("2025-01-02", periods=n_bars, freq="B")
        df["time"] = df["time"].where(df["time"] <= pd.Timestamp(end_date),
                                       pd.Timestamp(end_date))
        db._store.write_symbol(source, sym, df, tf, True)
        db._store.write_symbol(source, sym, df, tf, False)
    state = {}
    for sym in syms:
        state[sym] = {tf: {
            "adjusted": {"start": "2025-01-02", "end": end_date,
                         "last_updated": "2026-03-27"},
            "raw": {"start": "2025-01-02", "end": end_date,
                    "last_updated": "2026-03-27"},
        }}
    db._store.write_state(source, state)
    return state


def _window_bars(symbols, timeframe, start, end, adjusted, **kwargs):
    """Every business day in the requested window (no holidays in late March 2026)."""
    n = len(pd.bdate_range(start, end))
    return _make_stacked_bars(symbols, n=n, start=str(pd.bdate_range(start, end)[0].date()))


_FAKE_NOW = pd.Timestamp("2026-03-31 17:00", tz="US/Eastern")  # after the close
_FAKE_TODAY = "2026-03-31"


def _patch_now():
    """Patch pd.Timestamp.now to return a fixed timestamp."""
    # Build the exchange calendar before monkeypatching pandas' global
    # Timestamp.now, which exchange_calendars also uses during construction.
    from photondata.sessions import _get_xnys_sessions
    _get_xnys_sessions()
    return patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW)


class TestUpdateAlpacaBulk:
    """Tests for _update_daily_via_alpaca_bulk wired into update()."""

    def test_update_uses_alpaca_bulk(self, db):
        """With 25+ symbols, small gap, alpaca source → bulk path used."""
        syms = [f"SYM{i}" for i in range(25)]
        _seed_state_and_data(db, syms, end_date="2026-03-27")
        new_bars = _make_stacked_bars(syms, n=2, start="2026-03-28")
        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(return_value=new_bars)
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            result = db.update(syms, source="alpaca", use_grouped=True)
        assert connector.download_bars_multi.called
        assert len(connector.download_bars_multi.call_args_list) == 2
        for bulk_call in connector.download_bars_multi.call_args_list:
            args, kwargs = bulk_call
            assert args[:2] == (syms, "1d")
            assert kwargs["start"] == "2026-03-28"
            assert kwargs["end"] == _FAKE_TODAY
        assert result["success"] >= 25
        assert result["failed"] == 0

    def test_update_requires_each_adjusted_raw_lane_and_keeps_healthy_lanes(self, db):
        syms = [f"SYM{i}" for i in range(25)]
        failed_symbol = syms[-1]
        _seed_state_and_data(db, syms, end_date="2026-03-27")

        def multi(symbols, timeframe, start, end, adjusted, **kwargs):
            returned = symbols if adjusted else [s for s in symbols if s != failed_symbol]
            return _make_stacked_bars(returned, n=2, start="2026-03-30")

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(side_effect=multi)
        with patch("photondata.core.get_connector", return_value=connector), _patch_now():
            result = db.update(
                syms, source="alpaca", use_grouped=True, detailed=True
            )

        assert result["success"] == 24
        assert result["failed"] == 1
        assert result["failed_symbols"] == [failed_symbol]
        assert "raw" in result["failure_reasons"][failed_symbol]
        adjusted_state = db._store.read_state("alpaca")[failed_symbol]["1d"]
        assert pd.Timestamp(adjusted_state["adjusted"]["end"]) == pd.Timestamp(_FAKE_TODAY)
        assert pd.Timestamp(adjusted_state["raw"]["end"]) == pd.Timestamp("2026-03-27")

    def test_update_groups_symbols_by_start_date_per_adjustment(self, db):
        """A recent laggard gets its own request instead of widening the fresh batch."""
        syms = [f"SYM{i}" for i in range(25)]
        adjusted_laggard = syms[-1]
        raw_laggard = syms[-2]
        state = _seed_state_and_data(db, syms, end_date="2026-03-30")
        state[adjusted_laggard]["1d"]["adjusted"]["end"] = "2026-03-27"
        state[raw_laggard]["1d"]["raw"]["end"] = "2026-03-27"
        db._store.write_state("alpaca", state)

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(
            side_effect=_window_bars
        )
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            result = db.update(syms, source="alpaca", use_grouped=True)

        observed = {
            (kwargs["adjusted"], kwargs["start"]): args[0]
            for args, kwargs in connector.download_bars_multi.call_args_list
        }
        assert len(connector.download_bars_multi.call_args_list) == 4
        assert observed == {
            (True, "2026-03-28"): [adjusted_laggard],
            (True, "2026-03-31"): syms[:-1],
            (False, "2026-03-28"): [raw_laggard],
            (False, "2026-03-31"): [s for s in syms if s != raw_laggard],
        }
        for sym, adjusted in (
            (syms[0], True),
            (syms[0], False),
            (adjusted_laggard, True),
            (raw_laggard, False),
        ):
            stored = db.get(
                sym, source="alpaca", timeframe="1d",
                adjusted=adjusted, sync=False)
            assert pd.Timestamp(_FAKE_TODAY) in stored.index
        state_after = db._store.read_state("alpaca")
        for sym in syms:
            for adj_key in ("adjusted", "raw"):
                assert pd.Timestamp(state_after[sym]["1d"][adj_key]["end"]) == pd.Timestamp(_FAKE_TODAY)
        assert result == {"success": 25, "failed": 0, "failed_symbols": []}

    def test_update_ten_day_laggard_stays_in_alpaca_bulk(self, db):
        """A 10-day laggard uses its own Alpaca multi-symbol range, not per-symbol calls."""
        syms = [f"SYM{i}" for i in range(25)]
        laggard = syms[-1]
        state = _seed_state_and_data(db, syms, end_date="2026-03-30")
        for adj_key in ("adjusted", "raw"):
            state[laggard]["1d"][adj_key]["end"] = "2026-03-21"
        db._store.write_state("alpaca", state)

        connector = _BulkConnector()
        connector.download_bars = MagicMock(
            side_effect=AssertionError("10-day laggard should not use per-symbol download"))
        connector.download_bars_multi = MagicMock(
            side_effect=_window_bars
        )
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            result = db.update(syms, source="alpaca", use_grouped=True)

        assert result == {"success": 25, "failed": 0, "failed_symbols": []}
        assert connector.download_bars.call_count == 0
        bulk_calls = connector.download_bars_multi.call_args_list
        assert any(
            laggard in call.args[0] and call.kwargs["start"] == "2026-03-22"
            for call in bulk_calls
        )

    @pytest.mark.parametrize("laggard_failure", ["empty", "error"])
    def test_failed_laggard_group_retries_without_widening_fresh_group(
            self, db, laggard_failure):
        """Failed laggards remain stale and are retried separately on the next sync."""
        syms = [f"SYM{i}" for i in range(25)]
        laggard = syms[-1]
        state = _seed_state_and_data(db, syms, end_date="2026-03-30")
        for adj_key in ("adjusted", "raw"):
            state[laggard]["1d"][adj_key]["end"] = "2026-03-27"
        db._store.write_state("alpaca", state)

        def _download(symbols, *_args, **_kwargs):
            if symbols == [laggard]:
                if laggard_failure == "error":
                    raise RuntimeError("simulated laggard failure")
                return pd.DataFrame()
            return _make_stacked_bars(symbols, n=1, start="2026-03-31")

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(side_effect=_download)
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            first = db.update(syms, source="alpaca", use_grouped=True)

        state_after_first = db._store.read_state("alpaca")
        for adj_key in ("adjusted", "raw"):
            assert pd.Timestamp(state_after_first[syms[0]]["1d"][adj_key]["end"]) == pd.Timestamp(_FAKE_TODAY)
            assert pd.Timestamp(state_after_first[laggard]["1d"][adj_key]["end"]) == pd.Timestamp("2026-03-27")
        assert first == {
            "success": 24, "failed": 1, "failed_symbols": [laggard]
        }

        connector.download_bars_multi.reset_mock()
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            second = db.update(syms, source="alpaca", use_grouped=True)

        assert len(connector.download_bars_multi.call_args_list) == 2
        for bulk_call in connector.download_bars_multi.call_args_list:
            args, kwargs = bulk_call
            assert args[0] == [laggard]
            assert kwargs["start"] == "2026-03-28"
        assert second == {
            "success": 24, "failed": 1, "failed_symbols": [laggard]
        }

    def test_update_skips_inactive_alpaca_symbols(self, db, caplog):
        """Symbols whose variants are all over 90 days stale are skipped."""
        bulk_syms = [f"SYM{i}" for i in range(22)]
        stale_syms = ["STALE1", "STALE2"]
        all_syms = bulk_syms + stale_syms
        state = {}
        for sym in bulk_syms:
            df = _make_bars(sym, n=10, start="2025-01-02")
            db._store.write_symbol("alpaca", sym, df, "1d", True)
            db._store.write_symbol("alpaca", sym, df, "1d", False)
            state[sym] = {"1d": {
                "adjusted": {"start": "2025-01-02", "end": "2026-03-27",
                             "last_updated": "2026-03-27"},
                "raw": {"start": "2025-01-02", "end": "2026-03-27",
                        "last_updated": "2026-03-27"},
            }}
        for sym in stale_syms:
            df = _make_bars(sym, n=10, start="2025-01-02")
            db._store.write_symbol("alpaca", sym, df, "1d", True)
            db._store.write_symbol("alpaca", sym, df, "1d", False)
            state[sym] = {"1d": {
                "adjusted": {"start": "2025-01-02", "end": "2025-12-01",
                             "last_updated": "2025-12-01"},
                "raw": {"start": "2025-01-02", "end": "2025-12-01",
                        "last_updated": "2025-12-01"},
            }}
        db._store.write_state("alpaca", state)
        new_bars = _make_stacked_bars(bulk_syms, n=2, start="2026-03-28")
        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(return_value=new_bars)
        connector.download_bars = MagicMock(
            side_effect=AssertionError("inactive symbol should not use per-symbol download")
        )
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now(), caplog.at_level("INFO"):
            result = db.update(
                all_syms, source="alpaca", use_grouped=True, detailed=True)
        assert connector.download_bars_multi.called
        connector.download_bars.assert_not_called()
        assert result == {
            "success": len(bulk_syms),
            "failed": 0,
            "failed_symbols": [],
            "failure_reasons": {},
            "skipped_inactive": stale_syms,
        }
        assert "alpaca update: skipped 2 inactive symbols (stale >90d)" in caplog.messages

    def test_update_with_inactive_symbols_keeps_default_result_shape(self, db):
        """Non-detailed update results do not expose the detailed skip list."""
        bulk_syms = [f"SYM{i}" for i in range(22)]
        inactive_sym = "INACTIVE"
        all_syms = bulk_syms + [inactive_sym]
        state = _seed_state_and_data(db, bulk_syms, end_date="2026-03-27")
        stale_df = _make_bars(inactive_sym, n=10, start="2025-01-02")
        db._store.write_symbol("alpaca", inactive_sym, stale_df, "1d", True)
        db._store.write_symbol("alpaca", inactive_sym, stale_df, "1d", False)
        state[inactive_sym] = {"1d": {
            "adjusted": {"start": "2025-01-02", "end": "2025-12-01",
                         "last_updated": "2025-12-01"},
            "raw": {"start": "2025-01-02", "end": "2025-12-01",
                    "last_updated": "2025-12-01"},
        }}
        db._store.write_state("alpaca", state)

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(
            return_value=_make_stacked_bars(bulk_syms, n=2, start="2026-03-28"))
        connector.download_bars = MagicMock(
            side_effect=AssertionError("inactive symbol should not use per-symbol download"))
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            result = db.update(all_syms, source="alpaca", use_grouped=True)

        connector.download_bars.assert_not_called()
        assert result == {
            "success": len(bulk_syms), "failed": 0, "failed_symbols": []}

    def test_update_skips_inactive_when_active_group_is_below_bulk_minimum(self, db):
        """Inactive skipping does not depend on retaining 20 bulk-eligible symbols."""
        active_syms = [f"SYM{i}" for i in range(19)]
        inactive_sym = "INACTIVE"
        all_syms = active_syms + [inactive_sym]
        state = _seed_state_and_data(db, active_syms, end_date="2026-03-27")
        stale_df = _make_bars(inactive_sym, n=10, start="2025-01-02")
        db._store.write_symbol("alpaca", inactive_sym, stale_df, "1d", True)
        db._store.write_symbol("alpaca", inactive_sym, stale_df, "1d", False)
        state[inactive_sym] = {"1d": {
            "adjusted": {"start": "2025-01-02", "end": "2025-12-01",
                         "last_updated": "2025-12-01"},
            "raw": {"start": "2025-01-02", "end": "2025-12-01",
                    "last_updated": "2025-12-01"},
        }}
        db._store.write_state("alpaca", state)

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(
            side_effect=AssertionError("active group below minimum should not use bulk"))
        connector.download_bars = MagicMock(
            side_effect=lambda symbol, *_args, **_kwargs:
                _make_bars(symbol, n=2, start="2026-03-28"))
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            result = db.update(all_syms, source="alpaca", use_grouped=True)

        connector.download_bars_multi.assert_not_called()
        assert {call.args[0] for call in connector.download_bars.call_args_list} == set(active_syms)
        assert result == {
            "success": len(active_syms), "failed": 0, "failed_symbols": []}

    def test_update_alpaca_bulk_filters_old_rows(self, db):
        """Only rows after each symbol's end date should be upserted."""
        syms = [f"SYM{i}" for i in range(25)]
        _seed_state_and_data(db, syms, end_date="2026-03-27")
        # Build stacked DF with 4 old bars (ending 2026-03-27) + 2 new bars
        old_bars = _make_stacked_bars(syms, n=4, start="2026-03-24")  # 3/24-3/27
        new_bars = _make_stacked_bars(syms, n=2, start="2026-03-30")  # 3/30-3/31
        old_and_new = pd.concat([old_bars, new_bars], ignore_index=True)
        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(return_value=old_and_new)
        upsert_calls = []
        orig_upsert = db._store.upsert_symbol
        def _track_upsert(source, sym, df, tf, adj):
            upsert_calls.append((sym, tf, adj, len(df)))
            return orig_upsert(source, sym, df, tf, adj)
        db._store.upsert_symbol = _track_upsert
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            db.update(syms, source="alpaca", use_grouped=True)
        assert upsert_calls, "Expected upsert_symbol to be called"
        for sym, tf, adj, n_rows in upsert_calls:
            assert n_rows == 2, f"{sym}/{tf}/adj={adj} got {n_rows} rows, expected 2"

    def test_update_alpaca_bulk_disabled(self, db):
        """use_grouped=False forces per-symbol path."""
        syms = [f"SYM{i}" for i in range(25)]
        _seed_state_and_data(db, syms, end_date="2026-03-27")
        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(
            side_effect=AssertionError("bulk should not be called"))
        with patch("photondata.core.get_connector", return_value=connector), \
             _patch_now():
            result = db.update(syms, source="alpaca", use_grouped=False)
        connector.download_bars_multi.assert_not_called()
        assert result["success"] == 25


class TestAlpacaBulkPartialAndConcurrentState:
    def _update_with_gap(self, db, end_date, missing_day):
        syms = [f"SYM{i}" for i in range(25)]
        gappy = syms[0]
        _seed_state_and_data(db, syms, end_date=end_date)

        def multi(symbols, timeframe, start, end, adjusted, **kwargs):
            bars = _window_bars(symbols, timeframe, start, end, adjusted)
            return bars[~((bars["symbol"] == gappy) & (bars["time"] == pd.Timestamp(missing_day)))]

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(side_effect=multi)
        with patch("photondata.core.get_connector", return_value=connector), _patch_now():
            result = db.update(syms, source="alpaca", use_grouped=True, detailed=True)
        return syms, result, db._store.read_state("alpaca")

    def test_recent_gap_holds_state_without_reporting_a_failure(self, db, caplog):
        """Fri 3/27 omitted while Mon-Tue come back: no failure, next sync asks again."""
        with caplog.at_level("WARNING", logger="flexdata"):
            syms, result, state = self._update_with_gap(db, "2026-03-26", "2026-03-27")
        assert result["failed"] == 0 and result["failure_reasons"] == {}
        for adj_key in ("adjusted", "raw"):
            assert pd.Timestamp(state[syms[0]]["1d"][adj_key]["end"]) == pd.Timestamp("2026-03-26")
            assert pd.Timestamp(state[syms[1]]["1d"][adj_key]["end"]) == pd.Timestamp(_FAKE_TODAY)
        assert "SYM0/1d/adjusted 2026-03-27" in caplog.text
        stored = db.get(syms[0], source="alpaca", timeframe="1d", adjusted=True, sync=False)
        assert pd.Timestamp(_FAKE_TODAY) in stored.index

    def test_old_gap_is_accepted_and_named_in_a_warning(self, db, caplog):
        """Tue 3/17 is eleven sessions before Tue 3/31: accept it and advance."""
        with caplog.at_level("WARNING", logger="flexdata"):
            syms, result, state = self._update_with_gap(db, "2026-03-16", "2026-03-17")
        assert result["failed"] == 0
        for adj_key in ("adjusted", "raw"):
            assert pd.Timestamp(state[syms[0]]["1d"][adj_key]["end"]) == pd.Timestamp(_FAKE_TODAY)
        assert "gap accepted" in caplog.text and "2026-03-17" in caplog.text

    def test_update_keeps_state_committed_by_a_concurrent_operation(self, db):
        """A probe commits MSFT while this update is fetching: MSFT must survive."""
        syms = [f"SYM{i}" for i in range(25)]
        _seed_state_and_data(db, syms, end_date="2026-03-27")

        def multi(symbols, timeframe, start, end, adjusted, **kwargs):
            db._store.apply_state_updates(
                "alpaca", [("MSFT", "1d", adjusted, "2025-01-02", "2026-03-31")])
            return _make_stacked_bars(symbols, n=2, start="2026-03-30")

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(side_effect=multi)
        with patch("photondata.core.get_connector", return_value=connector), _patch_now():
            result = db.update(syms, source="alpaca", use_grouped=True)

        assert result["failed"] == 0
        state = db._store.read_state("alpaca")
        assert set(state["MSFT"]["1d"]) == {"adjusted", "raw"}
        assert pd.Timestamp(state[syms[0]]["1d"]["adjusted"]["end"]) == pd.Timestamp(_FAKE_TODAY)

    def test_old_gap_does_not_hide_a_recent_one(self, db):
        """3/17 (old, accepted) and 3/30 (recent) both omitted: state stops before 3/30."""
        syms = [f"SYM{i}" for i in range(25)]
        _seed_state_and_data(db, syms, end_date="2026-03-16")
        missing = {pd.Timestamp("2026-03-17"), pd.Timestamp("2026-03-30")}

        def multi(symbols, timeframe, start, end, adjusted, **kwargs):
            bars = _window_bars(symbols, timeframe, start, end, adjusted)
            return bars[~((bars["symbol"] == syms[0]) & bars["time"].isin(missing))]

        connector = _BulkConnector()
        connector.download_bars_multi = MagicMock(side_effect=multi)
        with patch("photondata.core.get_connector", return_value=connector), _patch_now():
            result = db.update(syms, source="alpaca", use_grouped=True, detailed=True)
        assert result["failed"] == 0
        state = db._store.read_state("alpaca")
        for adj_key in ("adjusted", "raw"):
            assert pd.Timestamp(state[syms[0]]["1d"][adj_key]["end"]) == pd.Timestamp("2026-03-27")


class TestPerSymbolDailyGap:
    def _update_one(self, db, end_date, missing_days):
        _seed_state_and_data(db, ["AAPL"], end_date=end_date)
        missing = {pd.Timestamp(day) for day in missing_days}

        def single(symbol, timeframe, start, end, adjusted):
            bars = _window_bars([symbol], timeframe, start, end, adjusted)
            return bars[~bars["time"].isin(missing)].reset_index(drop=True)

        connector = _BulkConnector()
        connector.download_bars = MagicMock(side_effect=single)
        with patch("photondata.core.get_connector", return_value=connector), _patch_now():
            result = db.update(["AAPL"], source="alpaca", adjusted_mode="upsert", detailed=True)
        return result, db._store.read_state("alpaca")["AAPL"]["1d"]

    def test_recent_gap_holds_state_before_it(self, db):
        """State through 3/26, rows through 3/31 without 3/27: the next sync asks again."""
        result, state = self._update_one(db, "2026-03-26", ["2026-03-27"])
        assert result["failed"] == 0
        for adj_key in ("adjusted", "raw"):
            assert pd.Timestamp(state[adj_key]["end"]) == pd.Timestamp("2026-03-26")
        stored = db.get("AAPL", source="alpaca", timeframe="1d", adjusted=False, sync=False)
        assert pd.Timestamp(_FAKE_TODAY) in stored.index

    def test_old_gap_alone_is_accepted(self, db):
        result, state = self._update_one(db, "2026-03-16", ["2026-03-17"])
        assert result["failed"] == 0
        for adj_key in ("adjusted", "raw"):
            assert pd.Timestamp(state[adj_key]["end"]) == pd.Timestamp(_FAKE_TODAY)
