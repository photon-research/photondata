"""Tests for ParquetStore — write/read roundtrip, upsert, state, info."""
import tempfile
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
from photondata.storage import ParquetStore


@pytest.fixture
def store(tmp_path):
    return ParquetStore(tmp_path)


def _make_bars(symbol="AAPL", n=100, start="2020-01-01", freq="B"):
    """Generate synthetic OHLCV bars."""
    dates = pd.bdate_range(start, periods=n, freq=freq)
    rng = np.random.default_rng(42)
    close = 100 + rng.standard_normal(n).cumsum()
    return pd.DataFrame({
        "time": dates,
        "symbol": symbol,
        "open": close + rng.uniform(-1, 1, n),
        "high": close + abs(rng.standard_normal(n)),
        "low": close - abs(rng.standard_normal(n)),
        "close": close,
        "volume": rng.integers(1_000, 100_000, n).astype(float),
        "vwap": close + rng.uniform(-0.5, 0.5, n),
        "cnt": rng.integers(100, 5000, n).astype(float),
    })


class TestWriteRead:
    def test_roundtrip_single(self, store):
        df = _make_bars("AAPL", 50)
        store.write_symbol("polygon", "AAPL", df, "1d", True)
        result = store.read_symbol("polygon", "AAPL", "1d", True)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.index.name == "time"
        assert "symbol" not in result.columns
        assert len(result) == 50
        pd.testing.assert_index_equal(result.index, pd.DatetimeIndex(df["time"], name="time"))

    def test_roundtrip_preserves_values(self, store):
        df = _make_bars("MSFT", 20)
        store.write_symbol("polygon", "MSFT", df, "1d", True)
        result = store.read_symbol("polygon", "MSFT", "1d", True)
        np.testing.assert_allclose(result["close"].values, df["close"].values)
        np.testing.assert_allclose(result["volume"].values, df["volume"].values)

    def test_write_from_indexed_df(self, store):
        """DataFrame with time as index (not column) should also work."""
        df = _make_bars("GOOG", 30).set_index("time")
        store.write_symbol("polygon", "GOOG", df, "1d", False)
        result = store.read_symbol("polygon", "GOOG", "1d", False)
        assert len(result) == 30

    def test_write_from_unnamed_datetime_index(self, store):
        df = _make_bars("IBM", 12).set_index("time")
        df.index.name = None
        store.write_symbol("polygon", "IBM", df, "1d", True)
        result = store.read_symbol("polygon", "IBM", "1d", True)
        assert len(result) == 12

    def test_missing_symbol_raises(self, store):
        with pytest.raises(FileNotFoundError, match="not found in local database"):
            store.read_symbol("polygon", "NOPE", "1d", True)

    def test_empty_df_skipped(self, store):
        store.write_symbol("polygon", "EMPTY", pd.DataFrame(), "1d", True)
        with pytest.raises(FileNotFoundError):
            store.read_symbol("polygon", "EMPTY", "1d", True)


class TestUpsert:
    def test_upsert_append(self, store):
        df1 = _make_bars("AAPL", 50, start="2020-01-01")
        df2 = _make_bars("AAPL", 30, start="2020-04-01")
        store.write_symbol("polygon", "AAPL", df1, "1d", True)
        store.upsert_symbol("polygon", "AAPL", df2, "1d", True)
        result = store.read_symbol("polygon", "AAPL", "1d", True)
        # Should have union of dates, no duplicates
        assert len(result) == len(set(df1["time"]) | set(df2["time"]))

    def test_upsert_overlap_keeps_latest(self, store):
        df1 = _make_bars("AAPL", 10, start="2020-01-01")
        df1["close"] = 100.0
        store.write_symbol("polygon", "AAPL", df1, "1d", True)
        df2 = df1.copy()
        df2["close"] = 200.0
        store.upsert_symbol("polygon", "AAPL", df2, "1d", True)
        result = store.read_symbol("polygon", "AAPL", "1d", True)
        assert len(result) == 10
        assert (result["close"] == 200.0).all()

    def test_upsert_to_nonexistent(self, store):
        df = _make_bars("NEW", 15)
        store.upsert_symbol("polygon", "NEW", df, "1d", True)
        result = store.read_symbol("polygon", "NEW", "1d", True)
        assert len(result) == 15


class TestReadFiltering:
    def test_date_filter(self, store):
        df = _make_bars("SPY", 100, start="2020-01-01")
        store.write_symbol("polygon", "SPY", df, "1d", True)
        result = store.read_symbol("polygon", "SPY", "1d", True,
                                   start=pd.Timestamp("2020-03-01"),
                                   end=pd.Timestamp("2020-04-01"))
        assert result.index.min() >= pd.Timestamp("2020-03-01")
        assert result.index.max() <= pd.Timestamp("2020-04-01")

    def test_column_selection(self, store):
        df = _make_bars("SPY", 20)
        store.write_symbol("polygon", "SPY", df, "1d", True)
        result = store.read_symbol("polygon", "SPY", "1d", True, columns=["close", "volume"])
        assert set(result.columns) == {"close", "volume"}

    def test_read_multiple_symbols(self, store):
        for sym in ["AAPL", "MSFT", "GOOG"]:
            store.write_symbol("polygon", sym, _make_bars(sym, 20), "1d", True)
        result = store.read_symbols("polygon", ["AAPL", "MSFT", "GOOG"], "1d", True)
        assert isinstance(result.index, pd.MultiIndex)
        assert result.index.names == ["time", "symbol"]
        assert set(result.index.get_level_values("symbol").unique()) == {"AAPL", "MSFT", "GOOG"}

    def test_read_symbols_missing_warns(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 10), "1d", True)
        result = store.read_symbols("polygon", ["AAPL", "NOPE"], "1d", True)
        assert set(result.index.get_level_values("symbol").unique()) == {"AAPL"}
        assert result.attrs["_flexdata_failed_symbols"] == {
            "NOPE": "symbol not found locally"
        }

    def test_read_symbols_intersects_requested_columns_per_file_schema(self, store):
        aapl = _make_bars("AAPL", 10)
        msft = _make_bars("MSFT", 10).drop(columns=["volume"])
        store.write_symbol("polygon", "AAPL", aapl, "1d", True)
        store.write_symbol("polygon", "MSFT", msft, "1d", True)

        result = store.read_symbols(
            "polygon", ["AAPL", "MSFT"], "1d", True,
            columns=["close", "volume"],
        )

        assert set(result.index.get_level_values("symbol")) == {"AAPL", "MSFT"}
        assert set(result.columns) == {"close", "volume"}
        assert result.xs("MSFT", level="symbol")["volume"].isna().all()
        assert "_flexdata_failed_symbols" not in result.attrs

    def test_read_symbol_timestamp_start_does_not_use_truthiness(self, store):
        """Regression: start/end checks must be `is not None`, not `if start:`."""
        df = _make_bars("AAPL", 10, start="2020-01-01")
        store.write_symbol("polygon", "AAPL", df, "1d", True)
        out = store.read_symbol("polygon", "AAPL", "1d", True, start=pd.Timestamp("2020-01-06"))
        assert out.index.min() >= pd.Timestamp("2020-01-06")


class TestListAndDelete:
    def test_list_symbols(self, store):
        for sym in ["AAPL", "MSFT", "GOOG"]:
            store.write_symbol("polygon", sym, _make_bars(sym, 10), "1d", True)
        assert store.list_symbols("polygon", "1d", True) == ["AAPL", "GOOG", "MSFT"]

    def test_list_symbols_keeps_underscore(self, store):
        store.write_symbol("polygon", "SYM_01", _make_bars("SYM_01", 10), "1d", True)
        assert "SYM_01" in store.list_symbols("polygon", "1d", True)

    def test_list_sources(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 5), "1d", True)
        assert store.list_sources() == ["polygon"]

    def test_list_sources_finds_nested_source_namespaces(self, store):
        store.write_symbol("eodhd/to", "RY", _make_bars("RY", 5), "1d", True)
        store.write_symbol("eodhd/au", "CBA", _make_bars("CBA", 5), "1d", True)
        store.write_symbol("eodhd", "AAPL", _make_bars("AAPL", 5), "1d", True)

        assert store.list_sources() == ["eodhd", "eodhd/au", "eodhd/to"]

    def test_delete_symbol(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 10), "1d", True)
        store.delete_symbol("polygon", "AAPL", "1d", True)
        assert "AAPL" not in store.list_symbols("polygon", "1d", True)

    def test_delete_timeframe(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 10), "5m", False)
        store.delete_timeframe("polygon", "5m")
        assert store.list_symbols("polygon", "5m", False) == []


class TestSchemaMarkers:
    def test_intraday_schema_guard_raises_when_missing(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 10), "5m", False)
        with pytest.raises(ValueError, match="Legacy intraday format detected"):
            store.assert_intraday_utc_schema("polygon", allow_legacy_intraday=False)

    def test_intraday_schema_guard_allows_when_marker_set(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 10), "5m", False)
        store.set_intraday_time_basis_utc("polygon")
        store.assert_intraday_utc_schema("polygon", allow_legacy_intraday=False)


class TestState:
    def test_state_roundtrip(self, store):
        store.set_symbol_state("polygon", "AAPL", "1d", True, "2020-01-01", "2024-12-31")
        s = store.get_symbol_state("polygon", "AAPL", "1d", True)
        assert s["start"] == "2020-01-01"
        assert s["end"] == "2024-12-31"
        assert "last_updated" in s

    def test_state_missing_returns_none(self, store):
        assert store.get_symbol_state("polygon", "NOPE", "1d", True) is None

    def test_rebuild_state(self, store):
        df = _make_bars("AAPL", 50, start="2020-01-01")
        store.write_symbol("polygon", "AAPL", df, "1d", True)
        state = store.rebuild_state("polygon")
        assert "AAPL" in state
        assert "1d" in state["AAPL"]
        assert "adjusted" in state["AAPL"]["1d"]
        entry = state["AAPL"]["1d"]["adjusted"]
        assert entry["start"] != ""
        assert entry["end"] != ""

    def test_read_corrupted_state_returns_empty(self, store):
        p = store._state_path("polygon")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{not_json")
        assert store.read_state("polygon") == {}


class TestSummary:
    def test_get_summary(self, store):
        for sym in ["AAPL", "MSFT"]:
            store.write_symbol("polygon", sym, _make_bars(sym, 30), "1d", True)
        summary = store.get_summary("polygon", "1d", True)
        assert len(summary) == 1
        assert summary.iloc[0]["symbols"] == 2
        assert summary.iloc[0]["rows"] == 60

    def test_get_symbol_summary(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 20), "1d", True)
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 20), "1d", False)
        s = store.get_symbol_summary("polygon", "AAPL")
        assert len(s) == 2  # adjusted + raw

    def test_disk_usage(self, store):
        store.write_symbol("polygon", "AAPL", _make_bars("AAPL", 100), "1d", True)
        usage = store.get_disk_usage("polygon")
        assert len(usage) == 1
        assert usage.iloc[0]["files"] == 1
        assert usage.iloc[0]["disk_mb"] >= 0  # small test files may round to 0.0


class TestTickers:
    def test_write_tickers_merge_dedupe(self, store):
        d1 = pd.DataFrame([
            {"ticker": "AAPL", "type": "CS"},
            {"ticker": "SPY", "type": "ETF"},
        ])
        d2 = pd.DataFrame([
            {"ticker": "AAPL", "type": "CS", "name": "Apple Inc."},
            {"ticker": "QQQ", "type": "ETF"},
        ])
        store.write_tickers("polygon", d1, merge=True)
        store.write_tickers("polygon", d2, merge=True)
        out = store.read_tickers("polygon")
        assert set(out["ticker"]) == {"AAPL", "SPY", "QQQ"}


def _session_minutes(day="2024-01-16", symbol="AMD", ny_time=False, last="19:59"):
    """One US-equity extended session (04:00-19:59 New York) of 1m bars, stored as UTC tz-naive.
    The price climbs 0.001 a minute, so each bar's price says what time it really is.

    With ny_time=True the bars carry New York wall-clock times instead (the F34 bug).
    """
    ny = pd.date_range(f"{day} 04:00", f"{day} {last}", freq="1min", tz="America/New_York")
    t = ny.tz_localize(None) if ny_time else ny.tz_convert("UTC").tz_localize(None)
    price = 10.0 + 0.001 * np.arange(len(ny))
    return pd.DataFrame({"time": t, "symbol": symbol, "open": price, "high": price + 0.5, "low": price - 0.5,
                         "close": price, "volume": 100.0, "vwap": price, "cnt": 1.0})


def _store_daily_bar(store, source, day, symbol="AMD", close_at="15:59"):
    """The vendor's daily bar for that session: open at the 09:30 bar, close at the close_at bar."""
    price = _session_minutes(day, symbol).set_index(
        pd.date_range(f"{day} 04:00", f"{day} 19:59", freq="1min").strftime("%H:%M"))["close"]
    store.upsert_symbol(source, symbol, pd.DataFrame({
        "time": [pd.Timestamp(day)], "symbol": symbol, "open": price["09:30"], "high": price.max(),
        "low": price.min(), "close": price[close_at], "volume": 1e6}), "1d", False)


class TestUSEquityExtendedSessionGuard:
    """US-equity intraday writes keep 04:00-20:00 New York; bars outside it are dropped with one
    warning (overnight-session bars since 2026-12-07; F34 New York-stamped frames)."""

    def test_utc_session_is_stored(self, store):
        store.write_symbol("polygon", "AMD", _session_minutes(), "1m", False)
        assert len(store.read_symbol("polygon", "AMD", "1m", False)) == 960

    def test_overnight_bars_are_dropped_with_one_warning(self, store, caplog):
        # 2026-12-07 shape: 220 overnight bars 00:00-03:59 plus 330 bars 04:00-09:29 New York.
        ny = pd.date_range("2026-12-07 00:00", "2026-12-07 09:29", freq="1min", tz="America/New_York")
        ny = ny[(ny.hour >= 4) | (ny.minute < 55)][-550:]
        df = pd.DataFrame({"time": ny.tz_convert("UTC").tz_localize(None), "open": 10.0, "high": 10.5,
                           "low": 9.5, "close": 10.0, "volume": 100.0})
        n_out = int((ny.hour < 4).sum())
        with caplog.at_level("WARNING", logger="flexdata"):
            store.write_symbol("alpaca", "QQQ", df, "1m", False)
        stored = store.read_symbol("alpaca", "QQQ", "1m", False)
        assert len(stored) == len(df) - n_out
        warned = [r.getMessage() for r in caplog.records if "outside 04:00-20:00 New York" in r.getMessage()]
        assert len(warned) == 1 and f"dropped {n_out} of {len(df)}" in warned[0] and "alpaca/QQQ" in warned[0]

    def test_new_york_time_bars_keep_only_the_window(self, store):
        store.write_symbol("polygon", "AMD", _session_minutes(ny_time=True), "1m", False)
        t = store.read_symbol("polygon", "AMD", "1m", False).index
        ny = t.tz_localize("UTC").tz_convert("America/New_York")
        assert ((ny.hour >= 4) & (ny.hour < 20)).all() and len(t) == 960 - 5 * 60

    @pytest.mark.parametrize("day", ["2024-01-16", "2024-07-16"])   # winter and summer offsets
    def test_a_new_york_stamped_session_is_refused(self, store, day):
        _store_daily_bar(store, "polygon", day)
        with pytest.raises(ValueError, match="probably in New York time"):
            store.write_symbol("polygon", "AMD", _session_minutes(day, ny_time=True), "1m", False)
        assert not store._symbol_path("polygon", "1m", False, "AMD").exists()

    def test_a_real_24h_day_keeps_its_extended_session(self, store):
        _store_daily_bar(store, "alpaca", "2026-12-08")
        day = _session_minutes("2026-12-08")
        night = pd.date_range("2026-12-07 20:00", "2026-12-08 03:59", freq="1min", tz="America/New_York")
        late = pd.date_range("2026-12-08 20:00", "2026-12-08 23:59", freq="1min", tz="America/New_York")
        extra = pd.DataFrame({"time": night.append(late).tz_convert("UTC").tz_localize(None), "symbol": "AMD",
                              "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0, "volume": 50.0})
        store.write_symbol("alpaca", "AMD", pd.concat([day, extra]), "1m", False)
        assert len(store.read_symbol("alpaca", "AMD", "1m", False)) == 960

    def test_a_half_day_is_kept(self, store):
        # 2026-11-27: the regular session closes 13:00, the extended one 17:00 New York.
        _store_daily_bar(store, "alpaca", "2026-11-27", close_at="12:59")
        store.write_symbol("alpaca", "AMD", _session_minutes("2026-11-27", last="16:59"), "1m", False)
        assert len(store.read_symbol("alpaca", "AMD", "1m", False)) == 13 * 60

    def test_a_frame_that_starts_at_the_open_and_stops_mid_day_is_kept(self, store):
        # Codex 19:23: a 09:30-12:00 fetch must not be judged against the day's close.
        _store_daily_bar(store, "alpaca", "2025-01-14")
        part = _session_minutes("2025-01-14").iloc[330:481]   # 09:30-12:00 New York
        store.write_symbol("alpaca", "SPY", part.assign(symbol="SPY"), "1m", False)
        _store_daily_bar(store, "alpaca", "2025-01-14", symbol="SPY")
        store.upsert_symbol("alpaca", "SPY", part.assign(symbol="SPY"), "1m", False)
        assert len(store.read_symbol("alpaca", "SPY", "1m", False)) == 151

    def test_a_new_york_stamped_day_upserted_onto_clean_history_is_refused(self, store):
        for d in ("2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12", "2024-01-16"):
            _store_daily_bar(store, "polygon", d)
        for d in ("2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"):
            store.upsert_symbol("polygon", "AMD", _session_minutes(d), "1m", False)
        with pytest.raises(ValueError, match="probably in New York time"):
            store.upsert_symbol("polygon", "AMD", _session_minutes("2024-01-16", ny_time=True), "1m", False)
        with pytest.raises(ValueError, match="probably in New York time"):
            store.replace_span("polygon", "AMD", _session_minutes("2024-01-16", ny_time=True), "1m", False)
        assert len(store.read_symbol("polygon", "AMD", "1m", False)) == 4 * 960

    def test_a_frame_with_no_bar_in_the_window_writes_nothing(self, store):
        ny = pd.date_range("2026-12-07 00:00", "2026-12-07 03:59", freq="1min", tz="America/New_York")
        df = pd.DataFrame({"time": ny.tz_convert("UTC").tz_localize(None), "open": 1.0, "high": 1.0,
                           "low": 1.0, "close": 1.0, "volume": 1.0})
        store.write_symbol("eodhd", "AMD", df, "1m", False)
        assert not store._symbol_path("eodhd", "1m", False, "AMD").exists()

    def test_upsert_keeps_clean_history_and_drops_new_overnight_bars(self, store):
        store.write_symbol("polygon", "AMD", _session_minutes("2024-01-16"), "1m", False)
        day = _session_minutes("2024-01-17")
        night = day.iloc[:3].copy()
        night["time"] = pd.to_datetime(["2024-01-18 01:00", "2024-01-18 02:00", "2024-01-17 08:00"])  # 20:00, 21:00, 03:00 NY
        store.upsert_symbol("polygon", "AMD", pd.concat([day, night]), "1m", False)
        assert len(store.read_symbol("polygon", "AMD", "1m", False)) == 2 * 960

    def test_daily_and_non_equity_sources_are_not_checked(self, store):
        df = _session_minutes(ny_time=True)
        store.write_symbol("databento/futures", "ES.n.0", df, "1m", False)
        store.write_symbol("binance/crypto", "BTCUSDT", df, "1m", False)
        store.write_symbol("polygon", "AMD", _make_bars("AMD", 20), "1d", False)
