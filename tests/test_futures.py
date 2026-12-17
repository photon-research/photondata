"""Tests for futures support: sessions, connector, aggregation, rolls, adjustment, API."""
import json
import numpy as np
import pandas as pd
import pytest
from datetime import time, datetime
from unittest.mock import patch, MagicMock
from photondata.core import FlexData
from photondata.sessions import (
    FUTURES_SYMBOL_MAP, FUTURES_SYMBOL_REVERSE, FUTURES_MAIN_SESSION_TIMES,
    resolve_db_symbol, root_from_db_symbol, filter_session,
)
from photondata.futures import (
    aggregate_1m_to_daily, detect_rolls_from_instrument_id,
    detect_rolls_from_gaps, ratio_backadjust, difference_backadjust,
    rebuild_futures, read_rolls, read_futures_meta,
    load_symbology_cache, save_symbology_cache, resolve_and_cache,
)


# ── Test data factories ──────────────────────────────────────────────

def _make_1m_bars(ticker="ES", n_days=10, instrument_id=1000,
                  roll_day=None, roll_instrument_id=1001,
                  start="2024-01-02", session_start=time(9, 30),
                  session_end=time(16, 0), contract=None,
                  roll_contract=None):
    """Generate synthetic 1m bars covering RTH for n_days with optional roll."""
    rng = np.random.default_rng(42)
    all_rows = []
    base_price = 5000.0
    dates = pd.bdate_range(start, periods=n_days)
    for i, day in enumerate(dates):
        et_open = pd.Timestamp(f"{day.date()} {session_start}", tz="America/New_York")
        et_close = pd.Timestamp(f"{day.date()} {session_end}", tz="America/New_York")
        minutes = pd.date_range(et_open, et_close, freq="min")
        n_bars = len(minutes)
        price = base_price + rng.standard_normal(n_bars).cumsum() * 0.5
        iid = instrument_id
        if roll_day is not None and i >= roll_day:
            iid = roll_instrument_id
            if i == roll_day:
                price += 5.0  # simulate roll gap
        utc_times = minutes.tz_convert("UTC").tz_localize(None)
        day_df = pd.DataFrame({
            "time": utc_times,
            "symbol": ticker,
            "open": price + rng.uniform(-0.25, 0.25, n_bars),
            "high": price + abs(rng.standard_normal(n_bars)) * 0.5,
            "low": price - abs(rng.standard_normal(n_bars)) * 0.5,
            "close": price,
            "volume": rng.integers(100, 5000, n_bars).astype(float),
            "instrument_id": iid,
        })
        if contract is not None:
            c = contract
            if roll_day is not None and i >= roll_day and roll_contract is not None:
                c = roll_contract
            day_df["contract"] = c
        all_rows.append(day_df)
        base_price = price[-1]
    return pd.concat(all_rows, ignore_index=True)


def _make_daily_raw(ticker="ES", n=50, start="2024-01-02"):
    """Generate synthetic daily raw bars."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start, periods=n)
    price = 5000 + rng.standard_normal(n).cumsum()
    return pd.DataFrame({
        "date": dates,
        "symbol": ticker,
        "open": price + rng.uniform(-1, 1, n),
        "high": price + abs(rng.standard_normal(n)),
        "low": price - abs(rng.standard_normal(n)),
        "close": price,
        "volume": rng.integers(10000, 500000, n).astype(float),
    })


# ── Sessions tests ───────────────────────────────────────────────────

class TestSessions:
    def test_symbol_map_complete(self):
        assert "ES" in FUTURES_SYMBOL_MAP
        assert "CL" in FUTURES_SYMBOL_MAP
        assert "GC" in FUTURES_SYMBOL_MAP
        assert "6E" in FUTURES_SYMBOL_MAP

    def test_reverse_map(self):
        for root, db_sym in FUTURES_SYMBOL_MAP.items():
            assert FUTURES_SYMBOL_REVERSE[db_sym] == root

    def test_resolve_db_symbol(self):
        assert resolve_db_symbol("ES") == "ES.n.0"
        assert resolve_db_symbol("es") == "ES.n.0"
        assert resolve_db_symbol("UNKNOWN") == "UNKNOWN.n.0"

    def test_root_from_db_symbol(self):
        assert root_from_db_symbol("ES.n.0") == "ES"
        assert root_from_db_symbol("UNKNOWN.n.0") == "UNKNOWN"

    def test_session_times_defined(self):
        for sym in FUTURES_SYMBOL_MAP:
            assert sym in FUTURES_MAIN_SESSION_TIMES, f"Missing session times for {sym}"

    def test_filter_session_rth(self):
        df = _make_1m_bars("ES", n_days=2)
        filtered = filter_session(df.set_index("time"), "ES", "rth")
        et_times = pd.to_datetime(filtered.index).tz_localize("UTC").tz_convert("America/New_York")
        for t in et_times:
            assert t.time() >= time(9, 30) and t.time() < time(16, 0)

    def test_filter_session_full(self):
        df = _make_1m_bars("ES", n_days=2)
        filtered = filter_session(df.set_index("time"), "ES", "full")
        assert len(filtered) == len(df)

    def test_filter_session_eth(self):
        df = _make_1m_bars("ES", n_days=2)
        filtered_rth = filter_session(df.set_index("time"), "ES", "rth")
        filtered_eth = filter_session(df.set_index("time"), "ES", "eth")
        # RTH and ETH are disjoint and should cover all bars
        assert len(filtered_rth) + len(filtered_eth) == len(df)

    def test_filter_unknown_product(self):
        df = _make_1m_bars("UNKNOWN_PRODUCT", n_days=1)
        filtered = filter_session(df.set_index("time"), "UNKNOWN_PRODUCT", "rth")
        assert len(filtered) == len(df)  # fallback: returns all


# ── Aggregation tests ────────────────────────────────────────────────

class TestAggregation:
    def test_basic_aggregation(self):
        df_1m = _make_1m_bars("ES", n_days=5)
        daily = aggregate_1m_to_daily(df_1m, "ES")
        assert len(daily) == 5
        assert set(daily.columns) >= {"date", "open", "high", "low", "close", "volume", "symbol"}

    def test_ohlcv_correctness(self):
        df_1m = _make_1m_bars("ES", n_days=3)
        daily = aggregate_1m_to_daily(df_1m, "ES")
        # Verify each daily bar's OHLCV matches the intraday data
        for _, row in daily.iterrows():
            day_date = pd.Timestamp(row["date"]).date()
            day_bars = df_1m.copy()
            day_bars["_et"] = pd.to_datetime(day_bars["time"], utc=True).dt.tz_convert("America/New_York")
            day_bars = day_bars[day_bars["_et"].dt.date == day_date]
            day_bars = day_bars[(day_bars["_et"].dt.time >= time(9, 30)) &
                               (day_bars["_et"].dt.time < time(16, 0))]
            if day_bars.empty:
                continue
            assert row["open"] == pytest.approx(day_bars["open"].iloc[0], abs=1e-6)
            assert row["high"] == pytest.approx(day_bars["high"].max(), abs=1e-6)
            assert row["low"] == pytest.approx(day_bars["low"].min(), abs=1e-6)
            assert row["close"] == pytest.approx(day_bars["close"].iloc[-1], abs=1e-6)
            assert row["volume"] == pytest.approx(day_bars["volume"].sum(), abs=1e-6)

    def test_empty_input(self):
        df = pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
        result = aggregate_1m_to_daily(df, "ES")
        assert result.empty


class TestSymbologyCache:
    def _db(self, tmp_path):
        return FlexData(str(tmp_path), show_progress=False)

    def _cache_path(self, db):
        return db._store._source_dir("databento/futures") / "symbology_cache.json"

    def test_cache_round_trip(self, tmp_path):
        db = self._db(tmp_path)
        payload = {123: "ESH6", 456: "ESM6"}
        save_symbology_cache(db._store, payload)
        loaded = load_symbology_cache(db._store)
        assert loaded == payload
        assert all(isinstance(k, int) for k in loaded.keys())

    def test_cache_load_missing_file(self, tmp_path):
        db = self._db(tmp_path)
        loaded = load_symbology_cache(db._store)
        assert loaded == {}

    def test_cache_save_overwrites(self, tmp_path):
        db = self._db(tmp_path)
        save_symbology_cache(db._store, {1: "ESH6"})
        save_symbology_cache(db._store, {1: "ESH6", 2: "ESM6"})
        loaded = load_symbology_cache(db._store)
        assert loaded == {1: "ESH6", 2: "ESM6"}

    def test_cache_int_str_coercion(self, tmp_path):
        db = self._db(tmp_path)
        save_symbology_cache(db._store, {7: "NQH6"})
        cache_path = self._cache_path(db)
        with open(cache_path) as f:
            disk = json.load(f)
        assert "GLBX.MDP3" in disk
        assert "7" in disk["GLBX.MDP3"]
        loaded = load_symbology_cache(db._store)
        assert 7 in loaded


class TestResolveAndCache:
    class _DummyConnector:
        def __init__(self, mapping=None, raise_exc=False):
            self.mapping = mapping or {}
            self.raise_exc = raise_exc
            self.calls = []

        def resolve_instrument_ids(self, instrument_ids, reference_date, **kwargs):
            self.calls.append((list(instrument_ids), reference_date, kwargs))
            if self.raise_exc:
                raise RuntimeError("symbology down")
            return {iid: self.mapping[iid] for iid in instrument_ids if iid in self.mapping}

    def _db(self, tmp_path):
        return FlexData(str(tmp_path), show_progress=False)

    def test_resolve_and_cache_skips_known(self, tmp_path):
        db = self._db(tmp_path)
        save_symbology_cache(db._store, {1: "ESH6"})
        conn = self._DummyConnector(mapping={2: "ESM6"})
        out = resolve_and_cache(conn, db._store, [1, 2], "2026-03-01")
        assert out[1] == "ESH6"
        assert out[2] == "ESM6"
        assert len(conn.calls) == 1
        assert conn.calls[0][0] == [2]

    def test_resolve_and_cache_api_failure_returns_partial(self, tmp_path):
        db = self._db(tmp_path)
        save_symbology_cache(db._store, {1: "ESH6"})
        conn = self._DummyConnector(raise_exc=True)
        out = resolve_and_cache(conn, db._store, [1, 2], "2026-03-01")
        assert out.get(1) == "ESH6"
        assert 2 not in out

    def test_resolve_and_cache_updates_cache_file(self, tmp_path):
        db = self._db(tmp_path)
        save_symbology_cache(db._store, {1: "ESH6"})
        conn = self._DummyConnector(mapping={2: "ESM6"})
        resolve_and_cache(conn, db._store, [1, 2], "2026-03-01")
        loaded = load_symbology_cache(db._store)
        assert loaded == {1: "ESH6", 2: "ESM6"}

    def test_resolve_and_cache_all_cached(self, tmp_path):
        db = self._db(tmp_path)
        save_symbology_cache(db._store, {1: "ESH6"})
        conn = self._DummyConnector(mapping={1: "SHOULD_NOT_CALL"})
        out = resolve_and_cache(conn, db._store, [1], "2026-03-01")
        assert out == {1: "ESH6"}
        assert conn.calls == []


# ── Roll detection tests ─────────────────────────────────────────────

class TestRollDetection:
    def test_detect_rolls_instrument_id(self):
        df = _make_1m_bars("ES", n_days=10, roll_day=5)
        rolls = detect_rolls_from_instrument_id(df)
        assert len(rolls) == 1
        assert rolls.iloc[0]["ratio_factor"] != 1.0
        assert "roll_date" in rolls.columns
        assert "prev_close" in rolls.columns
        assert "next_open" in rolls.columns

    def test_no_rolls(self):
        df = _make_1m_bars("ES", n_days=5)
        rolls = detect_rolls_from_instrument_id(df)
        assert len(rolls) == 0

    def test_detect_rolls_no_instrument_id(self):
        df = _make_1m_bars("ES", n_days=5)
        df = df.drop(columns=["instrument_id"])
        rolls = detect_rolls_from_instrument_id(df)
        assert len(rolls) == 0

    def test_detect_rolls_from_gaps(self):
        rng = np.random.default_rng(99)
        dates = pd.bdate_range("2024-01-02", periods=100)
        price = 5000 + rng.standard_normal(100).cumsum() * 0.5
        daily = pd.DataFrame({
            "date": dates,
            "open": price + rng.uniform(-0.5, 0.5, 100),
            "high": price + 1,
            "low": price - 1,
            "close": price,
            "volume": np.full(100, 100000.0),
            "symbol": "ES",
        })
        # Inject a large roll gap at day 50 (shift all subsequent prices)
        daily.loc[50:, "open"] += 50
        daily.loc[50:, "high"] += 50
        daily.loc[50:, "low"] += 50
        daily.loc[50:, "close"] += 50
        rolls = detect_rolls_from_gaps(daily)
        assert len(rolls) >= 1


# ── Back-adjustment tests ────────────────────────────────────────────

class TestBackAdjustment:
    def _make_daily_with_roll(self):
        """Daily data with one known roll."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2024-01-02", periods=20)
        price = np.full(20, 5000.0)
        price[10:] = 5050.0  # roll gap of +50 at day 10
        daily = pd.DataFrame({
            "date": dates,
            "open": price + rng.uniform(-1, 1, 20),
            "high": price + 2,
            "low": price - 2,
            "close": price,
            "volume": np.full(20, 100000.0),
            "symbol": "ES",
        })
        rolls = pd.DataFrame([{
            "roll_date": pd.Timestamp(dates[10]),
            "prev_close": 5000.0,
            "next_open": 5050.0,
            "ratio_factor": 5050.0 / 5000.0,
            "diff_factor": 50.0,
        }])
        return daily, rolls

    def test_ratio_adjustment(self):
        daily, rolls = self._make_daily_with_roll()
        adjusted = ratio_backadjust(daily, rolls)
        # Post-roll prices should be unchanged
        pd.testing.assert_series_equal(
            adjusted["close"].iloc[10:].reset_index(drop=True),
            daily["close"].iloc[10:].reset_index(drop=True),
        )
        # Pre-roll prices should be scaled by ratio
        ratio = 5050.0 / 5000.0
        expected_pre = daily["close"].iloc[:10] * ratio
        pd.testing.assert_series_equal(
            adjusted["close"].iloc[:10].reset_index(drop=True),
            expected_pre.reset_index(drop=True),
        )

    def test_ratio_preserves_returns(self):
        daily, rolls = self._make_daily_with_roll()
        adjusted = ratio_backadjust(daily, rolls)
        # Returns should be smooth (no gap at roll point)
        ret = adjusted["close"].pct_change().dropna()
        # The roll day return should be small (adjusted away)
        assert abs(ret.iloc[9]) < 0.02  # roll gap adjusted away

    def test_difference_adjustment(self):
        daily, rolls = self._make_daily_with_roll()
        adjusted = difference_backadjust(daily, rolls)
        # Pre-roll prices should be shifted up by the +50 roll gap
        expected_pre = daily["close"].iloc[:10] + 50.0
        pd.testing.assert_series_equal(
            adjusted["close"].iloc[:10].reset_index(drop=True),
            expected_pre.reset_index(drop=True),
        )

    def test_no_rolls_returns_copy(self):
        daily = _make_daily_raw("ES", n=20)
        empty_rolls = pd.DataFrame(columns=["roll_date", "prev_close", "next_open",
                                            "ratio_factor", "diff_factor"])
        adjusted = ratio_backadjust(daily, empty_rolls)
        pd.testing.assert_frame_equal(adjusted, daily)

    def test_volume_not_adjusted(self):
        daily, rolls = self._make_daily_with_roll()
        adjusted = ratio_backadjust(daily, rolls)
        pd.testing.assert_series_equal(
            adjusted["volume"].reset_index(drop=True),
            daily["volume"].reset_index(drop=True),
        )

    def test_ratio_returns_match_raw_on_non_roll_days(self):
        """Adjusted pct_change == raw pct_change on all non-roll days."""
        daily, rolls = self._make_daily_with_roll()
        adjusted = ratio_backadjust(daily, rolls)
        raw_ret = daily["close"].pct_change()
        adj_ret = adjusted["close"].pct_change()
        roll_idx = daily["date"].searchsorted(rolls["roll_date"].iloc[0])
        non_roll = [i for i in range(1, len(daily)) if i != roll_idx]
        pd.testing.assert_series_equal(
            raw_ret.iloc[non_roll].reset_index(drop=True),
            adj_ret.iloc[non_roll].reset_index(drop=True),
            atol=1e-10,
        )

    def test_difference_returns_dollar_pnl_preserved(self):
        """Difference-adjusted daily close diffs match raw on non-roll days."""
        daily, rolls = self._make_daily_with_roll()
        adjusted = difference_backadjust(daily, rolls)
        raw_diff = daily["close"].diff()
        adj_diff = adjusted["close"].diff()
        roll_idx = daily["date"].searchsorted(rolls["roll_date"].iloc[0])
        non_roll = [i for i in range(1, len(daily)) if i != roll_idx]
        pd.testing.assert_series_equal(
            raw_diff.iloc[non_roll].reset_index(drop=True),
            adj_diff.iloc[non_roll].reset_index(drop=True),
            atol=1e-10,
        )

    def _make_daily_with_two_rolls(self):
        """Daily data with TWO rolls to catch cumulative adjustment bugs."""
        dates = pd.bdate_range("2024-01-02", periods=30)
        price = np.full(30, 100.0)
        price[10:] = 110.0   # roll 1: gap of +10 at day 10
        price[20:] = 130.0   # roll 2: gap of +20 at day 20
        daily = pd.DataFrame({
            "date": dates,
            "open": price, "high": price + 1, "low": price - 1, "close": price,
            "volume": np.full(30, 1000.0),
            "symbol": "ES",
        })
        rolls = pd.DataFrame([
            {"roll_date": pd.Timestamp(dates[10]), "prev_close": 100.0,
             "next_open": 110.0, "ratio_factor": 110.0 / 100.0, "diff_factor": 10.0},
            {"roll_date": pd.Timestamp(dates[20]), "prev_close": 110.0,
             "next_open": 130.0, "ratio_factor": 130.0 / 110.0, "diff_factor": 20.0},
        ])
        return daily, rolls

    def test_ratio_multi_roll_correctness(self):
        """With 2 rolls, pre-both prices get both factors, between gets one factor."""
        daily, rolls = self._make_daily_with_two_rolls()
        adj = ratio_backadjust(daily, rolls)
        r1 = 110.0 / 100.0  # roll 1
        r2 = 130.0 / 110.0  # roll 2
        # Post-roll-2: unchanged
        assert adj["close"].iloc[25] == pytest.approx(130.0)
        # Between rolls: only roll-2 factor applied
        assert adj["close"].iloc[15] == pytest.approx(110.0 * r2)
        # Pre both rolls: both factors applied
        assert adj["close"].iloc[5] == pytest.approx(100.0 * r1 * r2)

    def test_difference_multi_roll_correctness(self):
        """With 2 rolls, pre-both prices get the cumulative diff added."""
        daily, rolls = self._make_daily_with_two_rolls()
        adj = difference_backadjust(daily, rolls)
        # Post-roll-2: unchanged
        assert adj["close"].iloc[25] == pytest.approx(130.0)
        # Between rolls: only roll-2 diff added
        assert adj["close"].iloc[15] == pytest.approx(110.0 + 20.0)
        # Pre both rolls: both diffs added
        assert adj["close"].iloc[5] == pytest.approx(100.0 + 30.0)

    def test_ratio_multi_roll_returns_preserved(self):
        """Ratio adjustment preserves pct_change on all non-roll days, even with 2 rolls."""
        daily, rolls = self._make_daily_with_two_rolls()
        adj = ratio_backadjust(daily, rolls)
        raw_ret = daily["close"].pct_change()
        adj_ret = adj["close"].pct_change()
        roll_indices = set(daily["date"].searchsorted(rolls["roll_date"]))
        non_roll = [i for i in range(1, len(daily)) if i not in roll_indices]
        pd.testing.assert_series_equal(
            raw_ret.iloc[non_roll].reset_index(drop=True),
            adj_ret.iloc[non_roll].reset_index(drop=True),
            atol=1e-10,
        )


# ── Rebuild pipeline tests ───────────────────────────────────────────

class TestRebuildPipeline:
    @pytest.fixture
    def db(self, tmp_path):
        return FlexData(str(tmp_path))

    def _store_1m(self, db, ticker="ES", n_days=10, roll_day=5):
        """Manually store raw 1m data (bypassing download)."""
        df = _make_1m_bars(ticker, n_days=n_days, roll_day=roll_day)
        source = "databento/futures"
        db._store.upsert_symbol(source, ticker, df, "1m", False)
        return df

    def test_full_rebuild(self, db):
        self._store_1m(db, "ES", n_days=10, roll_day=5)
        stats = rebuild_futures(db._store, "ES", source="databento/futures")
        assert stats["daily_raw"] == 10
        assert stats["rolls"] >= 1
        assert stats["daily_adjusted"] == 10
        # Check files exist
        base = db.path / "databento" / "futures"
        assert (base / "bars" / "1d" / "raw" / "ES.parquet").exists()
        assert (base / "bars" / "1d" / "adjusted" / "ES.parquet").exists()
        assert (base / "rolls" / "ES.parquet").exists()

    def test_read_rolls(self, db):
        self._store_1m(db, "ES", n_days=10, roll_day=5)
        rebuild_futures(db._store, "ES", source="databento/futures")
        rolls = read_rolls(db._store, "ES", source="databento/futures")
        assert len(rolls) >= 1
        assert "ratio_factor" in rolls.columns

    def test_rebuild_no_rolls(self, db):
        self._store_1m(db, "ES", n_days=5, roll_day=None)
        stats = rebuild_futures(db._store, "ES", source="databento/futures")
        assert stats["daily_raw"] == 5
        assert stats["rolls"] == 0
        assert stats["daily_adjusted"] == 5

    def test_rebuild_warns_on_missing_ranges(self, db, caplog):
        """rebuild_futures logs loud warning when missing_ranges exist in state."""
        import logging
        self._store_1m(db, "ES", n_days=5, roll_day=None)
        source = "databento/futures"
        db._store.write_state(source, {"ES": {"missing_ranges": [["2024-01-03", "2024-01-04"]]}})
        with caplog.at_level(logging.WARNING, logger="flexdata"):
            rebuild_futures(db._store, "ES", source=source)
        assert any("missing data range" in r.message.lower() for r in caplog.records)

    def test_rebuild_difference_method(self, db):
        self._store_1m(db, "ES", n_days=10, roll_day=5)
        stats = rebuild_futures(db._store, "ES", method="difference", source="databento/futures")
        assert stats["daily_adjusted"] == 10

    def test_rebuild_writes_meta_ratio(self, db):
        """rebuild_futures persists adjust_method='ratio' in meta."""
        self._store_1m(db, "ES", n_days=5, roll_day=None)
        rebuild_futures(db._store, "ES", method="ratio", source="databento/futures")
        meta = read_futures_meta(db._store, "ES", source="databento/futures")
        assert meta["adjust_method"] == "ratio"

    def test_rebuild_writes_meta_difference(self, db):
        """rebuild_futures persists adjust_method='difference' in meta."""
        self._store_1m(db, "ES", n_days=5, roll_day=None)
        rebuild_futures(db._store, "ES", method="difference", source="databento/futures")
        meta = read_futures_meta(db._store, "ES", source="databento/futures")
        assert meta["adjust_method"] == "difference"

    def test_read_meta_missing_returns_defaults(self, db):
        """Missing meta file returns default ratio."""
        meta = read_futures_meta(db._store, "ES", source="databento/futures")
        assert meta["adjust_method"] == "ratio"


class TestTradeDate:
    def test_sunday_evening_maps_to_monday(self):
        from photondata.sessions import et_to_trade_date
        et = pd.DatetimeIndex([pd.Timestamp("2024-01-07 18:00:00")])
        result = et_to_trade_date(et, "ES")
        assert result[0] == pd.Timestamp("2024-01-08")

    def test_friday_after_close_maps_to_monday(self):
        from photondata.sessions import et_to_trade_date
        et = pd.DatetimeIndex([pd.Timestamp("2024-01-05 16:01:00")])
        result = et_to_trade_date(et, "ES")
        assert result[0] == pd.Timestamp("2024-01-08")

    def test_rth_bar_maps_to_same_day(self):
        from photondata.sessions import et_to_trade_date
        et = pd.DatetimeIndex([pd.Timestamp("2024-01-03 10:00:00")])
        result = et_to_trade_date(et, "ES")
        assert result[0] == pd.Timestamp("2024-01-03")

    def test_pre_open_maps_to_same_day(self):
        from photondata.sessions import et_to_trade_date
        et = pd.DatetimeIndex([pd.Timestamp("2024-01-03 08:00:00")])
        result = et_to_trade_date(et, "ES")
        assert result[0] == pd.Timestamp("2024-01-03")

    def test_overnight_after_close_maps_to_next_day(self):
        from photondata.sessions import et_to_trade_date
        et = pd.DatetimeIndex([pd.Timestamp("2024-01-02 23:00:00")])
        result = et_to_trade_date(et, "ES")
        assert result[0] == pd.Timestamp("2024-01-03")

    def test_unknown_product_falls_back_to_calendar_date(self):
        from photondata.sessions import et_to_trade_date
        et = pd.DatetimeIndex([pd.Timestamp("2024-01-03 10:00:00")])
        result = et_to_trade_date(et, "UNKNOWN_PRODUCT")
        assert result[0] == pd.Timestamp("2024-01-03")


# ── FlexData API integration tests ───────────────────────────────────

class TestFlexDataFuturesAPI:
    @pytest.fixture
    def db_with_data(self, tmp_path):
        """FlexData instance with pre-stored 1m and rebuilt daily."""
        db = FlexData(str(tmp_path))
        df = _make_1m_bars("ES", n_days=10, roll_day=5)
        source = "databento/futures"
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        rebuild_futures(db._store, "ES", source=source)
        # Also add NQ
        df_nq = _make_1m_bars("NQ", n_days=10, roll_day=None)
        db._store.upsert_symbol(source, "NQ", df_nq, "1m", False)
        rebuild_futures(db._store, "NQ", source=source)
        return db

    def test_get_daily_adjusted(self, db_with_data):
        df = db_with_data.get("ES", market="futures", sync=False)
        assert isinstance(df.index, pd.DatetimeIndex)
        assert len(df) == 10
        assert "close" in df.columns

    def test_get_daily_raw(self, db_with_data):
        df = db_with_data.get("ES", market="futures", adjusted=False, sync=False)
        assert len(df) == 10

    def test_get_1m_default_adjusted_rth(self, db_with_data):
        df = db_with_data.get("ES", market="futures", timeframe="1m", sync=False)
        assert len(df) > 0
        assert "instrument_id" not in df.columns  # internal col stripped

    def test_get_1m_raw(self, db_with_data):
        df = db_with_data.get("ES", market="futures", timeframe="1m", adjusted=False, sync=False)
        assert len(df) > 0

    def test_get_1m_full_session(self, db_with_data):
        rth = db_with_data.get("ES", market="futures", timeframe="1m", adjusted=False, sync=False)
        full = db_with_data.get("ES", market="futures", timeframe="1m", adjusted=False, session="full", sync=False)
        assert len(full) >= len(rth)

    @staticmethod
    def _write_one_roll(db, transition_et, ratio=1.0, diff=0.0):
        from photondata.futures import _write_rolls
        t_utc = pd.Timestamp(transition_et, tz="America/New_York").tz_convert("UTC").tz_localize(None)
        _write_rolls(db._store, "databento/futures", "ES", pd.DataFrame([{
            "roll_date": t_utc.normalize(), "prev_close": 100.0, "next_open": 100.0 * ratio,
            "ratio_factor": ratio, "diff_factor": diff, "prev_contract": None,
            "next_contract": None, "transition_time": t_utc, "gap_minutes": 1.0,
        }]))

    def test_intraday_adjustment_follows_switch_time(self, tmp_path):
        """Bars before the stored switch time get the factor; bars at or after it do not."""
        db = FlexData(str(tmp_path))
        source = "databento/futures"
        self._write_one_roll(db, "2024-01-02 23:30", ratio=3.0)
        et_times = [pd.Timestamp("2024-01-02 10:00"), pd.Timestamp("2024-01-02 17:00"),
                    pd.Timestamp("2024-01-02 23:30"), pd.Timestamp("2024-01-03 00:30")]
        utc = [t.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None) for t in et_times]
        df_1m = pd.DataFrame({
            "time": utc, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": 1.0, "instrument_id": [1, 1, 2, 2],
        })
        db._store.upsert_symbol(source, "ES", df_1m, "1m", adjusted=False)
        out = db.get("ES", market="futures", timeframe="1m", session="full", sync=False)
        assert list(out["open"]) == pytest.approx([30.0, 30.0, 10.0, 10.0])
        assert list(out["volume"]) == pytest.approx([1.0] * 4)

    def test_intraday_adjustment_difference_method(self, tmp_path):
        """Intraday adjustment adds the roll gap when method='difference'."""
        db = FlexData(str(tmp_path))
        source = "databento/futures"
        self._write_one_roll(db, "2024-01-03 09:30", diff=10.0)
        from photondata.futures import _write_futures_meta
        _write_futures_meta(db._store, "ES", "difference", source)
        t1_utc = pd.Timestamp("2024-01-02 14:30:00")
        t2_utc = pd.Timestamp("2024-01-03 14:30:00")
        df_1m = pd.DataFrame({
            "time": [t1_utc, t2_utc],
            "open": [50.0, 50.0], "high": [50.0, 50.0],
            "low": [50.0, 50.0], "close": [50.0, 50.0],
            "volume": [1.0, 1.0],
            "instrument_id": [1, 2],
        })
        db._store.upsert_symbol(source, "ES", df_1m, "1m", adjusted=False)
        out = db.get("ES", market="futures", timeframe="1m", sync=False)
        t1_et = pd.Timestamp("2024-01-02 09:30:00")
        t2_et = pd.Timestamp("2024-01-03 09:30:00")
        assert out.loc[t1_et, "open"] == pytest.approx(60.0)
        assert out.loc[t2_et, "open"] == pytest.approx(50.0)

    def test_get_multi_stacked(self, db_with_data):
        df = db_with_data.get(["ES", "NQ"], market="futures", sync=False)
        assert isinstance(df.index, pd.MultiIndex)
        assert set(df.index.get_level_values("symbol").unique()) == {"ES", "NQ"}

    def test_get_multi_wide(self, db_with_data):
        df = db_with_data.get(["ES", "NQ"], market="futures", stack=False, columns="close", sync=False)
        assert "ES" in df.columns
        assert "NQ" in df.columns

    def test_unsupported_timeframe_raises(self, db_with_data):
        # auto_aggregate=False forces the old behaviour: ValueError for non-native TF.
        # With auto_aggregate=True (default), 5m would aggregate from stored 1m.
        with pytest.raises(ValueError, match="auto_aggregate=True"):
            db_with_data.get("ES", market="futures", timeframe="5m",
                             sync=False, auto_aggregate=False)

    def test_futures_rolls(self, db_with_data):
        rolls = db_with_data.futures_rolls("ES")
        assert isinstance(rolls, pd.DataFrame)
        assert len(rolls) >= 1

    def test_rebuild_futures(self, db_with_data):
        result = db_with_data.rebuild_futures("ES")
        assert "ES" in result
        assert result["ES"]["daily_raw"] == 10

    def test_symbols_futures(self, db_with_data):
        syms = db_with_data.symbols(market="futures")
        assert "ES" in syms

    def test_info_futures(self, db_with_data):
        df = db_with_data.info(market="futures")
        assert not df.empty

    def test_info_symbol_futures(self, db_with_data):
        df = db_with_data.info("ES", market="futures")
        assert not df.empty

    def test_clear_symbol_futures(self, db_with_data):
        db_with_data.clear("ES", market="futures")
        with pytest.raises(FileNotFoundError):
            db_with_data.get("ES", market="futures", sync=False)
        # Rolls file should also be cleaned up
        rolls = db_with_data.futures_rolls("ES")
        assert rolls.empty

    def test_clear_all_futures(self, db_with_data):
        db_with_data.clear(market="futures", confirm=True)
        syms = db_with_data.symbols(market="futures")
        assert len(syms) == 0


# ── Module-level convenience tests ───────────────────────────────────

class TestModuleLevelFunctions:
    def test_imports(self):
        import photondata as fd
        assert hasattr(fd, "download_futures")
        assert hasattr(fd, "update_futures")
        assert hasattr(fd, "rebuild_futures")
        assert hasattr(fd, "futures_rolls")
        assert hasattr(fd, "resolve_futures_contracts")


# ── Connector tests ──────────────────────────────────────────────────

class TestDatabentoConnector:
    def test_list_symbols(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector(api_key="dummy")
        syms = conn.list_symbols()
        assert len(syms) > 0
        tickers = [s["ticker"] for s in syms]
        assert "ES" in tickers

    def test_download_bars_rejects_non_1m(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector(api_key="dummy")
        with pytest.raises(ValueError, match="1m"):
            conn.download_bars("ES", "1d", "2024-01-01", "2024-01-10", False)

    def test_import_guard(self):
        from photondata.connectors.databento import _import_databento
        # This will either work (databento installed) or raise ImportError
        # We just verify the function exists and is callable
        assert callable(_import_databento)

    def test_resolve_instrument_ids_success(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.symbology.resolve.return_value = {
                "result": {
                    "1": [{"s": "ESH6"}],
                    "2": [{"s": "ESM6"}],
                }
            }
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            out = conn.resolve_instrument_ids([1, 2], "2026-03-01")
        assert out == {1: "ESH6", 2: "ESM6"}

    def test_resolve_instrument_ids_partial_failure(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()

            def _side_effect(**kwargs):
                if kwargs["symbols"] == [2]:
                    raise RuntimeError("batch failure")
                return {"result": {"1": [{"s": "ESH6"}]}}

            mock_hist.symbology.resolve.side_effect = _side_effect
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            out = conn.resolve_instrument_ids([1, 2], "2026-03-01", batch_size=1, max_retries=1)
        assert out == {1: "ESH6"}

    def test_resolve_instrument_ids_retry(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.symbology.resolve.side_effect = [
                RuntimeError("429"),
                {"result": {"1": [{"s": "ESH6"}]}},
            ]
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            with patch("photondata.connectors.databento.time.sleep", return_value=None):
                out = conn.resolve_instrument_ids([1], "2026-03-01", max_retries=2)
        assert out == {1: "ESH6"}
        assert mock_hist.symbology.resolve.call_count == 2

    def test_resolve_instrument_ids_empty_input(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            conn = DatabentoConnector(api_key="test-key")
            out = conn.resolve_instrument_ids([], "2026-03-01")
        assert out == {}
        mock_db.assert_not_called()

    def test_resolve_instrument_ids_reference_date(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.symbology.resolve.return_value = {"result": {"1": [{"s": "ESH6"}]}}
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            conn.resolve_instrument_ids([1], "2026-03-01", max_retries=1)
            kwargs = mock_hist.symbology.resolve.call_args.kwargs
        assert kwargs["start_date"] == "2026-03-01"
        assert kwargs["end_date"] == "2026-03-02"


class TestFuturesDownloadRobustness:
    class _FakeDatabentoConnector:
        def __init__(self, plan=None):
            import threading
            self.calls = []
            self._plan = list(plan or [])
            self._lock = threading.Lock()

        def download_1min(self, tickers, start: str, end: str):
            sym = tickers[0]
            with self._lock:
                self.calls.append((sym, start, end))
                action = self._plan.pop(0) if self._plan else None
            if action is not None:
                if isinstance(action, Exception):
                    raise action
                if action == "empty":
                    return pd.DataFrame()
            t = pd.Timestamp(start) + pd.Timedelta(hours=12)
            return pd.DataFrame({
                "time": [t],
                "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0],
                "volume": [1.0],
                "instrument_id": [1],
            })

    def test_download_futures_retries_then_succeeds(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeDatabentoConnector(plan=[Exception("429 rate limit"), Exception("429 rate limit")])
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(
                ["ES"],
                start="2024-01-01",
                end="2024-01-05",
                build=False,
                chunk_days=None,
                retries=3,
                backoff_base_seconds=0.0,
            )
        assert res["success"] == 1
        assert res["failed"] == 0
        assert len(fake.calls) == 3  # 2 failures + 1 success
        # end is exclusive; should be next day when end passed as date
        assert fake.calls[-1][2] == "2024-01-06"

    def test_download_chunk_failure_records_missing_range(self, tmp_path):
        """Failed chunks are recorded as missing_ranges in state."""
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeDatabentoConnector(plan=[
            None,  # chunk 1 ok
            Exception("rate"), Exception("rate"), Exception("rate"),  # chunk 2 fails all retries
            None,  # chunk 3 ok
        ])
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            db.download_futures(
                ["ES"], start="2024-01-01", end="2024-01-06",
                build=False, chunk_days=2, retries=3, backoff_base_seconds=0.0,
            )
        state = db._store.read_state("databento/futures")
        es_state = state.get("ES", {})
        missing = es_state.get("missing_ranges", [])
        assert len(missing) >= 1
        assert any("2024-01-03" in str(r) for r in missing)

    def test_download_clears_missing_ranges_on_success(self, tmp_path):
        """Successful full download clears any pre-existing missing_ranges."""
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        db._store.write_state(source, {"ES": {"missing_ranges": [["2024-01-03", "2024-01-04"]]}})
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            db.download_futures(
                ["ES"], start="2024-01-01", end="2024-01-05",
                build=False, chunk_days=None, retries=1, backoff_base_seconds=0.0,
            )
        state = db._store.read_state(source)
        missing = state.get("ES", {}).get("missing_ranges", [])
        assert len(missing) == 0

    def test_download_futures_chunk_failure_continues(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        # 3 chunks (2 days each): middle chunk always fails (after retries) but others succeed
        fake = self._FakeDatabentoConnector(plan=[
            None,  # chunk 1 ok
            Exception("rate"), Exception("rate"), Exception("rate"),  # chunk 2 fails all retries
            None,  # chunk 3 ok
        ])
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(
                ["ES"],
                start="2024-01-01",
                end="2024-01-06",
                build=False,
                chunk_days=2,
                retries=3,
                backoff_base_seconds=0.0,
            )
        assert res["success"] == 0
        assert res["failed"] == 1
        assert res["failed_symbols"] == ["ES"]
        assert "2024-01-03" in res["failure_reasons"]["ES"]
        assert len(fake.calls) == 5  # 1 success + 3 retries + 1 success
        stored = db._store.read_symbol(
            "databento/futures", "ES", "1m", False
        )
        assert len(stored) == 2  # healthy chunks remain usable
        # end values should be exclusive (next day)
        assert all(pd.Timestamp(c[2]).date() >= pd.Timestamp(c[1]).date() for c in fake.calls)

    def test_download_futures_resume_starts_near_existing_max(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        existing = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01 12:00:00"), pd.Timestamp("2024-01-10 12:00:00")],
            "open": [1.0, 1.0], "high": [1.0, 1.0], "low": [1.0, 1.0], "close": [1.0, 1.0],
            "volume": [1.0, 1.0],
            "instrument_id": [1, 1],
        })
        db._store.upsert_symbol(source, "ES", existing, "1m", False)
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            db.download_futures(
                ["ES"],
                start="2024-01-01",
                end="2024-02-01",
                build=False,
                chunk_days=10,
                retries=1,
                backoff_base_seconds=0.0,
                resume=True,
            )
        first_call = fake.calls[0]
        assert first_call[0] == "ES"
        # Existing max is 2024-01-10; resume uses max-1 day overlap → 2024-01-09 or later.
        assert pd.Timestamp(first_call[1]).date() >= pd.Timestamp("2024-01-09").date()

    def test_update_futures_uses_existing_parquet_end_if_state_missing(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        existing = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-10 12:00:00")],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0],
            "volume": [1.0],
            "instrument_id": [1],
        })
        db._store.upsert_symbol(source, "ES", existing, "1m", False)
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.rebuild_futures", lambda *a, **k: {}):
                db.update_futures(products=["ES"], chunk_days=None, retries=1, backoff_base_seconds=0.0)
        first_call = fake.calls[0]
        assert first_call[0] == "ES"
        # existing max is 2024-01-10 -> update should start around 2024-01-09, not 2015-01-01
        assert pd.Timestamp(first_call[1]).date() >= pd.Timestamp("2024-01-09").date()

    def test_download_futures_parallel_symbols(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(
                ["ES", "NQ"],
                start="2024-01-01",
                end="2024-01-03",
                build=False,
                chunk_days=None,
                retries=1,
                backoff_base_seconds=0.0,
                max_workers=2,
            )
        assert res["success"] == 2
        assert res["failed"] == 0
        assert sorted([c[0] for c in fake.calls]) == ["ES", "NQ"]

    def test_download_routes_to_futures_market(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download(
                ["ES", "NQ"],
                market="futures",
                start="2024-01-01",
                end="2024-01-03",
                build=False,
                chunk_days=None,
                retries=1,
                backoff_base_seconds=0.0,
                max_workers=2,
            )
        assert res["success"] == 2
        assert res["failed"] == 0

    # ── FD-1 / FD-7: coverage bookkeeping ──

    @staticmethod
    def _seed_es(db, times):
        frame = pd.DataFrame({
            "time": [pd.Timestamp(t) for t in times],
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0,
            "instrument_id": 1,
        })
        db._store.upsert_symbol("databento/futures", "ES", frame, "1m", False)

    @staticmethod
    def _es_raw_state(db):
        return db._store.read_state("databento/futures")["ES"]["1m"]["raw"]

    def _ensure_downloads(self, db, start):
        """Return whether _ensure_data would download ES again for this start."""
        with patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "download") as mock_dl, \
             patch.object(db, "update_futures") as mock_upd:
            mock_upd.return_value = {"success": 1, "failed": 0, "failed_symbols": []}
            db._ensure_data(["ES"], start=start, end=None, timeframe="1m",
                            source="databento", market="futures", force=False)
            return mock_dl.called

    def test_resumed_download_keeps_stored_start(self, tmp_path):
        """A resumed call must not shrink the state start to its own first chunk."""
        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2024-01-01 12:00", "2024-01-10 12:00"])
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            db.download_futures(["ES"], start="2024-01-05", end="2024-01-12", build=False,
                                chunk_days=None, retries=1, backoff_base_seconds=0.0)
        entry = self._es_raw_state(db)
        assert pd.Timestamp(entry["start"]) == pd.Timestamp("2024-01-01 12:00")
        assert not self._ensure_downloads(db, "2024-01-03")

    def test_download_backfills_before_stored_start_and_marks_checked_from(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2024-01-10 12:00", "2024-01-20 12:00"])
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(["ES"], start="2024-01-01", end="2024-01-21", build=False,
                                      chunk_days=5, retries=1, backoff_base_seconds=0.0)
        assert res["success"] == 1
        assert fake.calls[0][1] == "2024-01-01"  # backfill starts at the requested start
        entry = self._es_raw_state(db)
        assert pd.Timestamp(entry["start"]) == pd.Timestamp("2024-01-01 12:00")
        assert entry["download_start"] == "2024-01-01"
        assert not self._ensure_downloads(db, "2024-01-01")

    def test_request_before_vendor_start_is_remembered(self, tmp_path):
        """Databento's 'before the available start' error counts as checked, not as a hole."""
        vendor_start = pd.Timestamp("2010-06-06", tz="UTC")

        class _Fake(self._FakeDatabentoConnector):
            def download_1min(inner, tickers, start, end):
                if pd.Timestamp(start, tz="UTC") < vendor_start:
                    with inner._lock:
                        inner.calls.append((tickers[0], start, end))
                    raise Exception(
                        "422 data_start_before_available_start\n`start` in query "
                        f"('{start}') was before the available start of dataset GLBX.MDP3 "
                        "('2010-06-06 00:00:00+00:00'). Try requesting with a later `start`.")
                return super().download_1min(tickers, start, end)

        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2010-07-15 12:00", "2010-07-20 12:00"])
        fake = _Fake()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(["ES"], start="2010-05-01", end="2010-07-20", build=False,
                                      chunk_days=30, retries=1, backoff_base_seconds=0.0)
        assert res["success"] == 1, res
        entry = self._es_raw_state(db)
        assert pd.Timestamp(entry["start"]) == pd.Timestamp("2010-06-06 12:00")
        assert entry["download_start"] == "2010-05-01"
        assert "missing_ranges" not in db._store.read_state("databento/futures")["ES"]
        assert not self._ensure_downloads(db, "2010-05-01")

    def test_failed_backfill_is_not_marked_checked(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2024-01-10 12:00", "2024-01-20 12:00"])
        fake = self._FakeDatabentoConnector(plan=[Exception("400 bad request")])
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(["ES"], start="2024-01-01", end="2024-01-21", build=False,
                                      chunk_days=5, retries=1, backoff_base_seconds=0.0)
        assert res["failed"] == 1
        state = db._store.read_state("databento/futures")["ES"]
        assert state["missing_ranges"] == [["2024-01-01", "2024-01-05"]]
        entry = state["1m"]["raw"]
        assert "download_start" not in entry
        assert pd.Timestamp(entry["start"]) == pd.Timestamp("2024-01-06 12:00")
        assert self._ensure_downloads(db, "2024-01-01")  # the hole is retried

    def test_interior_backfill_gap_forces_sync_and_is_retried(self, tmp_path):
        """A failed middle backfill chunk keeps the symbol out of sync until a later call refetches it."""
        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2024-01-10 12:00", "2024-01-20 12:00"])
        fake = self._FakeDatabentoConnector(plan=[None, Exception("400 bad request")])
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            db.download_futures(["ES"], start="2024-01-01", end="2024-01-21", build=False,
                                chunk_days=3, retries=1, backoff_base_seconds=0.0)
        state = db._store.read_state("databento/futures")["ES"]
        assert state["missing_ranges"] == [["2024-01-04", "2024-01-06"]]
        assert pd.Timestamp(state["1m"]["raw"]["start"]) == pd.Timestamp("2024-01-01 12:00")
        assert self._ensure_downloads(db, "2024-01-01")       # the hole is inside the window
        assert not self._ensure_downloads(db, "2024-01-08")   # a window after the hole is fine

        # Required sync still fails while the vendor keeps failing the hole.
        failing = self._FakeDatabentoConnector(plan=[Exception("400 bad request")])
        with patch.object(db, "_has_api_credentials", return_value=True), \
             patch.object(db, "update_futures", return_value={"success": 1, "failed": 0, "failed_symbols": []}), \
             patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = failing
            outcome = db._ensure_data(["ES"], start="2024-01-01", end=None, timeframe="1m",
                                      source="databento", market="futures", force=False, require=True)
        assert outcome["failed_symbols"] == ["ES"]
        assert failing.calls[0][1] == "2024-01-04"

        # A later resumed download refetches the hole and clears it.
        healthy = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = healthy
            res = db.download_futures(["ES"], start="2024-01-01", end="2024-01-21", build=False,
                                      chunk_days=3, retries=1, backoff_base_seconds=0.0)
        assert res["success"] == 1
        assert ("ES", "2024-01-04", "2024-01-07") in healthy.calls
        assert "missing_ranges" not in db._store.read_state("databento/futures")["ES"]
        assert not self._ensure_downloads(db, "2024-01-01")

    def test_unfillable_gap_does_not_break_plain_sync_reads(self, tmp_path):
        """Live provider shape: sync=True with a gap the vendor cannot fill returns cached rows, one try per call."""
        db = FlexData(str(tmp_path), show_progress=False)
        times = pd.date_range("2024-01-02 00:00", "2024-01-12 23:00", freq="h")
        frame = pd.DataFrame({"time": times, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                              "volume": 1.0, "instrument_id": 1, "contract": "ESH4"})
        db._store.upsert_symbol("databento/futures", "ES", frame, "1m", False)
        db._apply_state_updates("databento/futures", [("ES", "1m", False, str(times[0]), str(times[-1]))],
                                download_start="2024-01-01")
        db._store.mutate_state("databento/futures", lambda st: st["ES"].__setitem__(
            "missing_ranges", [["2024-01-09", "2024-01-09"]]))

        class _GapFails(self._FakeDatabentoConnector):
            def download_1min(inner, tickers, start, end):
                if start.startswith("2024-01-09"):
                    with inner._lock:
                        inner.calls.append((tickers[0], start, end))
                    raise Exception("503 internal server error")   # retryable: must still be tried once
                return super().download_1min(tickers, start, end)

        fake = _GapFails()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector), \
             patch.object(db, "_has_api_credentials", return_value=True):
            db._connectors["databento"] = fake
            for _ in range(2):
                df = db.get("ES", market="futures", timeframe="1m", adjusted=False, session="full",
                            include_contract=True, sync=True, realtime=False,
                            start="2024-01-08", end="2024-01-12 12:00")
                assert not df.empty and "contract" in df.columns
                assert (df["contract"] == "ESH4").any()
        gap_calls = [c for c in fake.calls if c[1].startswith("2024-01-09")]
        assert len(gap_calls) == 2   # one try per get(), no retry loop
        assert db._store.read_state("databento/futures")["ES"]["missing_ranges"] == [["2024-01-09", "2024-01-09"]]

    @pytest.mark.parametrize("gap, retried", [
        (["2024-01-13", "2024-01-13"], False),   # Saturday: no Globex session
        (["2024-03-29", "2024-03-30"], False),   # Good Friday + Saturday: CME closed
        (["2024-01-13", "2024-01-14"], True),    # Sunday evening session opens
    ])
    def test_sessionless_gap_counts_as_resolved(self, tmp_path, gap, retried):
        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2024-01-02 12:00", "2024-04-10 12:00"])
        db._apply_state_updates("databento/futures",
                                [("ES", "1m", False, "2024-01-02 12:00", "2024-04-10 12:00")],
                                download_start="2024-01-01")
        db._store.mutate_state("databento/futures", lambda st: st["ES"].__setitem__("missing_ranges", [gap]))
        assert self._ensure_downloads(db, "2024-01-02") is retried

        # A failed chunk with no session is not recorded either.
        fake = self._FakeDatabentoConnector(plan=[Exception("400 bad request")])
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(["ES"], start="2024-04-13", end="2024-04-13", build=False,
                                      chunk_days=None, retries=1, backoff_base_seconds=0.0, resume=False)
        assert res["success"] == 1
        assert ["2024-04-13", "2024-04-13"] not in db._store.read_state("databento/futures")["ES"].get(
            "missing_ranges", [])

    def test_clean_resumed_download_keeps_unrelated_missing_ranges(self, tmp_path):
        """FD-7: a clean call removes only the ranges it re-fetched."""
        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2023-01-01 12:00", "2024-01-10 12:00"])
        db._store.mutate_state("databento/futures", lambda st: st.setdefault("ES", {}).__setitem__(
            "missing_ranges", [["2023-06-01", "2023-06-30"], ["2024-01-11", "2024-01-12"]]))
        fake = self._FakeDatabentoConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(["ES"], start="2023-07-01", end="2024-01-15", build=False,
                                      chunk_days=None, retries=1, backoff_base_seconds=0.0)
        assert res["success"] == 1
        state = db._store.read_state("databento/futures")["ES"]
        assert state["missing_ranges"] == [["2023-06-01", "2023-06-30"]]  # outside this call's window

    def test_download_rebuilds_only_when_rows_written(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        self._seed_es(db, ["2024-01-01 12:00", "2024-01-10 12:00"])
        fake = self._FakeDatabentoConnector(plan=["empty"])
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDatabentoConnector), \
             patch("photondata.futures.rebuild_futures", return_value={}) as rebuild:
            db._connectors["databento"] = fake
            res = db.download_futures(["ES"], start="2024-01-01", end="2024-01-11",
                                      chunk_days=None, retries=1, backoff_base_seconds=0.0)
        assert res["success"] == 1
        rebuild.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# Additional coverage: edge cases in futures.py
# ─────────────────────────────────────────────────────────────────────────────

class TestFuturesEdgeCases:
    """Covers lines in futures.py previously not reached by tests."""

    def _make_1m_single_contract(self, n_days=2, start="2024-01-02"):
        """1m bars with constant instrument_id (no roll)."""
        return _make_1m_bars("ES", n_days=n_days, start=start,
                             instrument_id=1000, roll_day=None)

    def test_detect_rolls_no_change_returns_empty(self):
        """Single-contract 1m data → no instrument_id transition → empty rolls."""
        df = self._make_1m_single_contract()
        rolls = detect_rolls_from_instrument_id(df)
        assert rolls.empty
        assert list(rolls.columns) == ["roll_date", "prev_close", "next_open",
                                       "ratio_factor", "diff_factor",
                                       "prev_contract", "next_contract",
                                       "transition_time", "gap_minutes"]

    def test_detect_rolls_zero_prev_close_uses_ratio_1(self):
        """Roll where prev_close=0 → ratio_factor should be 1.0 (no division by zero)."""
        df = _make_1m_bars("ES", n_days=5, start="2024-01-02",
                           instrument_id=1000, roll_day=2, roll_instrument_id=1001)
        # Force prev_close to 0 at the roll point
        changed = df["instrument_id"] != df["instrument_id"].shift(1)
        roll_idx = df.index[changed][1]
        df.loc[roll_idx - 1, "close"] = 0.0
        rolls = detect_rolls_from_instrument_id(df)
        assert len(rolls) >= 1
        zero_rows = rolls[rolls["prev_close"] == 0.0]
        assert (zero_rows["ratio_factor"] == 1.0).all()

    def test_detect_rolls_from_gaps_too_few_rows_returns_empty(self):
        """detect_rolls_from_gaps on < 10 rows → immediately returns empty."""
        daily = pd.DataFrame({
            "date": pd.date_range("2024-01-02", periods=5, freq="B"),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1e6,
        })
        rolls = detect_rolls_from_gaps(daily)
        assert rolls.empty

    def test_ratio_backadjust_empty_rolls_returns_copy(self):
        """ratio_backadjust with empty rolls → returns copy of input unchanged."""
        daily = pd.DataFrame({
            "date": pd.date_range("2024-01-02", periods=3, freq="B"),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6,
        })
        empty_rolls = pd.DataFrame(columns=["roll_date", "prev_close", "next_open",
                                            "ratio_factor", "diff_factor"])
        result = ratio_backadjust(daily, empty_rolls)
        pd.testing.assert_frame_equal(result, daily)

    def test_difference_backadjust_empty_rolls_returns_copy(self):
        """difference_backadjust with empty rolls → returns copy of input unchanged."""
        daily = pd.DataFrame({
            "date": pd.date_range("2024-01-02", periods=3, freq="B"),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6,
        })
        empty_rolls = pd.DataFrame(columns=["roll_date", "prev_close", "next_open",
                                            "ratio_factor", "diff_factor"])
        result = difference_backadjust(daily, empty_rolls)
        pd.testing.assert_frame_equal(result, daily)

    def test_rebuild_futures_unknown_method_raises(self, tmp_path):
        """rebuild_futures with unknown method → ValueError."""
        db = FlexData(str(tmp_path), show_progress=False)
        source = db._FUTURES_SOURCE
        df_1m = _make_1m_bars("ES", n_days=3, start="2024-01-02")
        db._store.write_symbol(source, "ES", df_1m, "1m", False)
        from photondata.futures import rebuild_futures
        with pytest.raises(ValueError, match="Unknown adjustment method"):
            rebuild_futures(db._store, "ES", method="panama")

    def test_rebuild_futures_no_1m_raises(self, tmp_path):
        """rebuild_futures with no 1m data → FileNotFoundError."""
        db = FlexData(str(tmp_path), show_progress=False)
        from photondata.futures import rebuild_futures
        with pytest.raises(FileNotFoundError, match="No raw 1m data"):
            rebuild_futures(db._store, "ES")

    def test_rebuild_futures_no_session_bars_returns_zero_counts(self, tmp_path):
        """rebuild_futures on 1m data that produces no session bars → zero counts."""
        db = FlexData(str(tmp_path), show_progress=False)
        source = db._FUTURES_SOURCE
        # 1m bars all at midnight UTC — none match RTH ET (9:30–16:00)
        idx = pd.date_range("2024-01-02 00:00:00", periods=60, freq="1min")
        df_1m = pd.DataFrame({
            "time": idx, "symbol": "ES", "instrument_id": 1000,
            "open": 5000.0, "high": 5001.0, "low": 4999.0, "close": 5000.0, "volume": 100.0,
        })
        db._store.write_symbol(source, "ES", df_1m, "1m", False)
        from photondata.futures import rebuild_futures
        result = rebuild_futures(db._store, "ES")
        assert result["daily_raw"] == 0
        assert result["rolls"] == 0
        assert result["daily_adjusted"] == 0

    def test_rebuild_futures_without_instrument_id_uses_gap_detection(self, tmp_path):
        """rebuild_futures on 1m data without instrument_id → falls back to detect_rolls_from_gaps."""
        db = FlexData(str(tmp_path), show_progress=False)
        source = db._FUTURES_SOURCE
        df_1m = _make_1m_bars("ES", n_days=5, start="2024-01-02")
        # Remove instrument_id so the gap-detection branch fires
        df_1m = df_1m.drop(columns=["instrument_id"], errors="ignore")
        db._store.write_symbol(source, "ES", df_1m, "1m", False)
        from photondata.futures import rebuild_futures
        result = rebuild_futures(db._store, "ES")
        assert result["daily_raw"] >= 1   # some bars produced
        assert result["daily_adjusted"] >= 1


# ─────────────────────────────────────────────────────────────────────────────
# E2E: full pipeline value verification
# ─────────────────────────────────────────────────────────────────────────────

def _deterministic_1m(ticker, day_specs):
    """Build 1m bars with flat known prices per day.
    day_specs: list of (date_str, price, instrument_id, extra_bars)
      extra_bars: list of (et_time_str, price) for non-RTH bars
    """
    rows = []
    for day_str, price, iid, *extra in day_specs:
        et_open = pd.Timestamp(f"{day_str} 09:30:00", tz="America/New_York")
        # 9:30..15:59 = 390 bars
        minutes = pd.date_range(et_open, periods=390, freq="min")
        utc = minutes.tz_convert("UTC").tz_localize(None)
        n = len(utc)
        day_df = pd.DataFrame({
            "time": utc, "symbol": ticker,
            "open": price, "high": price + 0.5, "low": price - 0.5,
            "close": price, "volume": 1000.0, "instrument_id": iid,
        })
        rows.append(day_df)
        if extra:
            for et_str, xprice in extra[0]:
                t_et = pd.Timestamp(et_str, tz="America/New_York")
                t_utc = t_et.tz_convert("UTC").tz_localize(None)
                rows.append(pd.DataFrame({
                    "time": [t_utc], "symbol": ticker,
                    "open": [xprice], "high": [xprice + 0.5],
                    "low": [xprice - 0.5], "close": [xprice],
                    "volume": [1000.0], "instrument_id": [iid],
                }))
    return pd.concat(rows, ignore_index=True).sort_values("time").reset_index(drop=True)


class TestE2EFullPipeline:
    """End-to-end: raw 1m → rebuild → get adjusted 1m with value verification."""

    def test_ratio_adjustment_values(self, tmp_path):
        """Full pipeline: 1m with roll → rebuild(ratio) → get adjusted 1m.
        Contract A: days 1-3 close=100, Contract B: days 4-5 close=110.
        Roll ratio=1.1. Pre-roll intraday bars should be scaled by 1.1.
        """
        db = FlexData(str(tmp_path))
        source = "databento/futures"
        df_1m = _deterministic_1m("ES", [
            ("2024-01-02", 100.0, 1000), ("2024-01-03", 100.0, 1000),
            ("2024-01-04", 100.0, 1000),
            ("2024-01-05", 110.0, 1001), ("2024-01-08", 110.0, 1001),
        ])
        db._store.upsert_symbol(source, "ES", df_1m, "1m", False)
        rebuild_futures(db._store, "ES", method="ratio", source=source)
        # Verify daily
        daily_adj = db.get("ES", market="futures", sync=False)
        assert len(daily_adj) == 5
        # All adjusted closes should be ~110 (pre-roll * 1.1, post-roll unchanged)
        for c in daily_adj["close"]:
            assert c == pytest.approx(110.0, abs=0.01)
        # Verify 1m adjusted
        out = db.get("ES", market="futures", timeframe="1m", sync=False)
        assert len(out) > 0
        # Pre-roll day (2024-01-02): raw close=100 → adjusted = 100 * 1.1 = 110
        pre_roll = out.loc["2024-01-02"]
        assert pre_roll["close"].iloc[0] == pytest.approx(110.0, abs=0.01)
        assert pre_roll["open"].iloc[0] == pytest.approx(110.0, abs=0.01)
        assert pre_roll["high"].iloc[0] == pytest.approx(100.5 * 1.1, abs=0.01)
        assert pre_roll["low"].iloc[0] == pytest.approx(99.5 * 1.1, abs=0.01)
        # Post-roll day (2024-01-05): raw close=110 → adjusted = 110 * 1.0 = 110
        post_roll = out.loc["2024-01-05"]
        assert post_roll["close"].iloc[0] == pytest.approx(110.0, abs=0.01)
        # Volume should NOT be adjusted
        assert pre_roll["volume"].iloc[0] == pytest.approx(1000.0)

    def test_difference_adjustment_values(self, tmp_path):
        """Full pipeline: 1m with roll → rebuild(difference) → get adjusted 1m.
        Roll diff=10. Pre-roll intraday bars should be shifted by +10.
        """
        db = FlexData(str(tmp_path))
        source = "databento/futures"
        df_1m = _deterministic_1m("ES", [
            ("2024-01-02", 100.0, 1000), ("2024-01-03", 100.0, 1000),
            ("2024-01-04", 100.0, 1000),
            ("2024-01-05", 110.0, 1001), ("2024-01-08", 110.0, 1001),
        ])
        db._store.upsert_symbol(source, "ES", df_1m, "1m", False)
        rebuild_futures(db._store, "ES", method="difference", source=source)
        # Verify daily adjusted
        daily_adj = db.get("ES", market="futures", sync=False)
        # Pre-roll close: 100 + 10 = 110. Post-roll: 110 unchanged.
        pre_days = daily_adj.loc[:"2024-01-04"]
        for c in pre_days["close"]:
            assert c == pytest.approx(110.0, abs=0.01)
        post_days = daily_adj.loc["2024-01-05":]
        for c in post_days["close"]:
            assert c == pytest.approx(110.0, abs=0.01)
        # Verify 1m adjusted
        out = db.get("ES", market="futures", timeframe="1m", sync=False)
        # Pre-roll bar: raw 100 + delta(+10) = 110
        pre = out.loc["2024-01-02"]
        assert pre["close"].iloc[0] == pytest.approx(110.0, abs=0.01)
        assert pre["high"].iloc[0] == pytest.approx(100.5 + 10.0, abs=0.01)
        # Post-roll bar: raw 110 + delta(0) = 110
        post = out.loc["2024-01-05"]
        assert post["close"].iloc[0] == pytest.approx(110.0, abs=0.01)

    def test_overnight_bars_trade_date_mapping(self, tmp_path):
        """Full pipeline with overnight bars: the factor follows the contract, not the trade date.
        Day 1 (100, iid=1000) + overnight bar at 17:00 ET, still the old contract.
        Day 2 (110, iid=1001). Roll ratio=1.1.
        Overnight bar at 17:00 is before the switch → ratio 1.1 → 110.
        RTH bar on day 1 → ratio 1.1 → 110.
        """
        db = FlexData(str(tmp_path))
        source = "databento/futures"
        df_1m = _deterministic_1m("ES", [
            ("2024-01-02", 100.0, 1000, [("2024-01-02 17:00:00", 100.0)]),
            ("2024-01-03", 110.0, 1001),
        ])
        db._store.upsert_symbol(source, "ES", df_1m, "1m", False)
        rebuild_futures(db._store, "ES", method="ratio", source=source)
        # Get full session (includes overnight bars)
        out = db.get("ES", market="futures", timeframe="1m", session="full", sync=False)
        assert len(out) > 390  # more than 1 RTH day of bars
        # RTH bar on day 1 (e.g. 10:00 ET): trade date = 2024-01-02, ratio = 1.1
        rth_bar = out.loc[pd.Timestamp("2024-01-02 10:00:00")]
        assert rth_bar["close"] == pytest.approx(110.0, abs=0.01)
        # Overnight bar at 17:00 ET: old contract, before the switch, ratio = 1.1
        overnight_bar = out.loc[pd.Timestamp("2024-01-02 17:00:00")]
        assert overnight_bar["close"] == pytest.approx(110.0, abs=0.01)
        # RTH bar on day 2 (e.g. 10:00 ET): trade date = 2024-01-03, ratio = 1.0
        day2_bar = out.loc[pd.Timestamp("2024-01-03 10:00:00")]
        assert day2_bar["close"] == pytest.approx(110.0, abs=0.01)

    def test_download_rebuild_get_e2e(self, tmp_path):
        """Full download pipeline (mocked): download_futures → rebuild → get adjusted.
        Verifies the meta is written and intraday adjustment applied correctly.
        """
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        # Fake connector that returns deterministic 1m bars with a roll
        call_count = [0]
        def fake_download_1min(tickers, start, end):
            sym = tickers[0]
            call_count[0] += 1
            s = pd.Timestamp(start)
            e = pd.Timestamp(end)
            days = pd.bdate_range(s, e - pd.Timedelta(days=1))
            rows = []
            for day in days:
                # Contract A before 2024-01-10, contract B after
                iid = 1000 if day < pd.Timestamp("2024-01-10") else 1001
                price = 100.0 if iid == 1000 else 120.0
                et_open = pd.Timestamp(f"{day.date()} 09:30:00", tz="America/New_York")
                mins = pd.date_range(et_open, periods=390, freq="min")
                utc = mins.tz_convert("UTC").tz_localize(None)
                rows.append(pd.DataFrame({
                    "time": utc, "symbol": sym,
                    "open": price, "high": price + 0.5,
                    "low": price - 0.5, "close": price,
                    "volume": 1000.0, "instrument_id": iid,
                }))
            if not rows:
                return pd.DataFrame()
            return pd.concat(rows, ignore_index=True)

        class FakeConnector:
            def download_1min(self, tickers, start, end):
                return fake_download_1min(tickers, start, end)

        fake = FakeConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", FakeConnector):
            db._connectors["databento"] = fake
            res = db.download_futures(
                ["ES"], start="2024-01-02", end="2024-01-15",
                build=True, method="ratio", chunk_days=None,
                retries=1, backoff_base_seconds=0.0,
            )
        assert res["success"] == 1
        # Verify meta was written
        meta = read_futures_meta(db._store, "ES", source=source)
        assert meta["adjust_method"] == "ratio"
        # Verify rolls detected
        rolls = read_rolls(db._store, "ES", source=source)
        assert len(rolls) == 1
        assert rolls.iloc[0]["ratio_factor"] == pytest.approx(120.0 / 100.0)
        # Verify 1m adjusted values
        out = db.get("ES", market="futures", timeframe="1m", sync=False)
        pre_roll = out.loc["2024-01-02"]
        ratio = 120.0 / 100.0
        assert pre_roll["close"].iloc[0] == pytest.approx(100.0 * ratio, abs=0.01)
        post_roll = out.loc["2024-01-10"]
        assert post_roll["close"].iloc[0] == pytest.approx(120.0, abs=0.01)

    def test_download_with_missing_chunk_rebuild_warns_and_data_usable(self, tmp_path, caplog):
        """Download with failed middle chunk → missing_ranges persisted → rebuild warns → data still usable."""
        import logging
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        call_count = [0]
        def fake_download_1min(tickers, start, end):
            call_count[0] += 1
            s = pd.Timestamp(start)
            # Fail chunk starting around 2024-01-05
            if s.date() >= pd.Timestamp("2024-01-04").date() and s.date() <= pd.Timestamp("2024-01-07").date():
                raise Exception("429 rate limit")
            days = pd.bdate_range(s, pd.Timestamp(end) - pd.Timedelta(days=1))
            rows = []
            for day in days:
                et_open = pd.Timestamp(f"{day.date()} 09:30:00", tz="America/New_York")
                mins = pd.date_range(et_open, periods=390, freq="min")
                utc = mins.tz_convert("UTC").tz_localize(None)
                rows.append(pd.DataFrame({
                    "time": utc, "symbol": tickers[0],
                    "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                    "volume": 1000.0, "instrument_id": 1000,
                }))
            if not rows:
                return pd.DataFrame()
            return pd.concat(rows, ignore_index=True)

        class FakeConnector:
            def download_1min(self, tickers, start, end):
                return fake_download_1min(tickers, start, end)

        fake = FakeConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", FakeConnector):
            db._connectors["databento"] = fake
            with caplog.at_level(logging.WARNING, logger="flexdata"):
                db.download_futures(
                    ["ES"], start="2024-01-02", end="2024-01-15",
                    build=True, method="ratio", chunk_days=3,
                    retries=1, backoff_base_seconds=0.0,
                )
        # Missing ranges persisted
        state = db._store.read_state(source)
        missing = state.get("ES", {}).get("missing_ranges", [])
        assert len(missing) >= 1
        # Rebuild warning was emitted
        assert any("missing data range" in r.message.lower() for r in caplog.records)
        # Data is still usable (non-failed chunks were stored and rebuilt)
        out = db.get("ES", market="futures", timeframe="1m", sync=False)
        assert len(out) > 0
        # Daily adjusted exists and is queryable
        daily = db.get("ES", market="futures", sync=False)
        assert len(daily) > 0


class TestContractIdentifier:
    class _FakeResolveConnector:
        def __init__(self, mapping=None):
            self.mapping = mapping or {1000: "ESH6", 1001: "ESM6", 1002: "ESU6"}
            self.calls = []

        def resolve_instrument_ids(self, instrument_ids, reference_date, **kwargs):
            self.calls.append((tuple(sorted(instrument_ids)), reference_date))
            return {iid: self.mapping[iid] for iid in instrument_ids if iid in self.mapping}

    class _FakeDownloadConnector:
        def __init__(self, *args, **kwargs):
            self.calls = []

        def download_1min(self, tickers, start, end):
            self.calls.append((tickers[0], start, end))
            t = pd.Timestamp(start) + pd.Timedelta(hours=12)
            return pd.DataFrame({
                "time": [t], "symbol": [tickers[0]],
                "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
                "volume": [100.0], "instrument_id": [1],
            })

    class _FakeAvailableEndConnector:
        def __init__(self, *args, **kwargs):
            self.calls = []

        AVAILABLE_END = pd.Timestamp("2026-04-27 20:50:00+00:00")

        def download_1min(self, tickers, start, end):
            self.calls.append((tickers[0], start, end))
            asked = pd.Timestamp(end)
            asked = asked.tz_localize("UTC") if asked.tzinfo is None else asked.tz_convert("UTC")
            if asked > self.AVAILABLE_END:   # past the available end, whatever shape the end has
                raise RuntimeError(
                    "422 data_end_after_available_end\n"
                    "The dataset GLBX.MDP3 has data available up to "
                    "'2026-04-27 20:50:00+00:00'. The `end` in the query "
                    "('2026-04-29 00:00:00+00:00') is after the available range."
                )
            return pd.DataFrame({
                "time": [pd.Timestamp("2026-04-27 20:49:00")],
                "symbol": [tickers[0]],
                "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
                "volume": [100.0], "instrument_id": [1],
            })

    @pytest.fixture
    def db_with_contract_data(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars(
            "ES", n_days=8, roll_day=4, instrument_id=1000, roll_instrument_id=1001,
            contract="ESH6", roll_contract="ESM6",
        )
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        rebuild_futures(db._store, "ES", source=source)
        return db

    def test_rebuild_rolls_have_contract_names(self, db_with_contract_data):
        rolls = db_with_contract_data.futures_rolls("ES")
        assert "prev_contract" in rolls.columns
        assert "next_contract" in rolls.columns
        assert rolls["prev_contract"].notna().any()
        assert rolls["next_contract"].notna().any()

    def test_rebuild_rolls_from_cache_fallback(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3, instrument_id=1000, roll_instrument_id=1001)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        save_symbology_cache(db._store, {1000: "ESH6", 1001: "ESM6"})
        rebuild_futures(db._store, "ES", source=source)
        rolls = read_rolls(db._store, "ES", source=source)
        assert rolls["prev_contract"].iloc[0] == "ESH6"
        assert rolls["next_contract"].iloc[0] == "ESM6"

    def test_rebuild_rolls_no_cache_no_contract(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3, instrument_id=1000, roll_instrument_id=1001)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        rebuild_futures(db._store, "ES", source=source)
        rolls = read_rolls(db._store, "ES", source=source)
        assert "prev_contract" in rolls.columns
        assert "next_contract" in rolls.columns
        assert rolls["prev_contract"].isna().all()
        assert rolls["next_contract"].isna().all()

    def test_rebuild_daily_has_contract(self, db_with_contract_data):
        source = db_with_contract_data.path / "databento" / "futures" / "bars" / "1d"
        raw = pd.read_parquet(source / "raw" / "ES.parquet")
        adj = pd.read_parquet(source / "adjusted" / "ES.parquet")
        assert "contract" in raw.columns
        assert "contract" in adj.columns

    def test_rebuild_daily_contract_is_last_bar(self):
        df = pd.DataFrame({
            "time": pd.to_datetime([
                "2024-01-02 14:30:00", "2024-01-02 14:31:00",
                "2024-01-02 14:32:00", "2024-01-02 14:33:00",
            ]),
            "symbol": ["ES"] * 4,
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [100.0, 101.0, 102.0, 103.0],
            "low": [100.0, 101.0, 102.0, 103.0],
            "close": [100.0, 101.0, 102.0, 103.0],
            "volume": [1.0, 1.0, 1.0, 1.0],
            "contract": ["ESH6", "ESH6", "ESM6", "ESM6"],
        })
        daily = aggregate_1m_to_daily(df, "ES", session_times={"ES": (time(9, 30), time(16, 0))})
        assert daily["contract"].iloc[0] == "ESM6"

    def test_get_daily_include_contract_true(self, db_with_contract_data):
        df = db_with_contract_data.get("ES", market="futures", include_contract=True, sync=False)
        assert "contract" in df.columns
        assert "instrument_id" not in df.columns

    def test_get_daily_include_contract_false(self, db_with_contract_data):
        df = db_with_contract_data.get("ES", market="futures", sync=False)
        assert "contract" not in df.columns
        assert "instrument_id" not in df.columns

    def test_get_1m_include_contract(self, db_with_contract_data):
        df = db_with_contract_data.get(
            "ES", market="futures", timeframe="1m",
            adjusted=False, include_contract=True, sync=False,
        )
        assert "contract" in df.columns
        assert "instrument_id" not in df.columns

    def test_get_include_contract_with_columns_filter(self, db_with_contract_data):
        df = db_with_contract_data.get(
            "ES", market="futures", timeframe="1m", adjusted=False,
            include_contract=True, columns=["close"], sync=False,
        )
        assert "close" in df.columns
        assert "contract" in df.columns

    def test_get_auto_aggregate_preserves_contract(self, db_with_contract_data):
        df = db_with_contract_data.get(
            "ES", market="futures", timeframe="5m", adjusted=False,
            include_contract=True, sync=False,
        )
        assert "contract" in df.columns
        assert df["contract"].notna().any()

    def test_get_old_data_no_contract_stored(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        rebuild_futures(db._store, "ES", source=source)
        out = db.get("ES", market="futures", include_contract=True, sync=False)
        assert "contract" not in out.columns

    def test_aggregate_intraday_preserves_contract(self):
        from photondata.core import _aggregate_intraday_df
        idx = pd.date_range("2024-01-02 14:30:00", periods=10, freq="min")
        df = pd.DataFrame({
            "open": np.arange(10, dtype=float),
            "high": np.arange(10, dtype=float),
            "low": np.arange(10, dtype=float),
            "close": np.arange(10, dtype=float),
            "volume": np.ones(10, dtype=float),
            "contract": ["ESH6"] * 5 + ["ESM6"] * 5,
        }, index=idx)
        agg = _aggregate_intraday_df(df, "5m", tz_groupby="America/New_York")
        assert "contract" in agg.columns
        assert agg["contract"].iloc[0] == "ESH6"
        assert agg["contract"].iloc[1] == "ESM6"

    def test_aggregate_intraday_no_contract_column(self):
        from photondata.core import _aggregate_intraday_df
        idx = pd.date_range("2024-01-02 14:30:00", periods=10, freq="min")
        df = pd.DataFrame({
            "open": np.arange(10, dtype=float),
            "high": np.arange(10, dtype=float),
            "low": np.arange(10, dtype=float),
            "close": np.arange(10, dtype=float),
            "volume": np.ones(10, dtype=float),
        }, index=idx)
        agg = _aggregate_intraday_df(df, "5m", tz_groupby="America/New_York")
        assert "contract" not in agg.columns
        assert len(agg) > 0

    def test_download_adds_contract_column(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeDownloadConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDownloadConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.resolve_and_cache", return_value={1: "ESH6"}):
                res = db.download_futures(
                    ["ES"], start="2024-01-02", end="2024-01-03",
                    build=False, chunk_days=None, retries=1, backoff_base_seconds=0.0,
                )
        assert res["success"] == 1
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert "contract" in out.columns
        assert out["contract"].iloc[0] == "ESH6"

    def test_download_handles_available_end_bound(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeAvailableEndConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeAvailableEndConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.resolve_and_cache", return_value={1: "ESM6"}):
                res = db.download_futures(
                    ["ES"], start="2026-04-01", end="2026-04-28",
                    build=False, chunk_days=None, retries=1,
                    backoff_base_seconds=0.0,
                )
        assert res["success"] == 1
        assert res["failed"] == 0
        assert len(fake.calls) == 2
        assert "T" not in str(fake.calls[0][2])
        assert "T" in str(fake.calls[1][2])
        assert pd.Timestamp(fake.calls[1][2]) == pd.Timestamp("2026-04-27 20:49:00+00:00")
        state = db._store.read_state("databento/futures")
        assert state.get("ES", {}).get("missing_ranges", []) == []
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert pd.to_datetime(out["time"]).max() == pd.Timestamp("2026-04-27 20:49:00")
        assert out["contract"].iloc[0] == "ESM6"

    def test_download_contract_null_on_api_failure(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeDownloadConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDownloadConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.resolve_and_cache", return_value={}):
                res = db.download_futures(
                    ["ES"], start="2024-01-02", end="2024-01-03",
                    build=False, chunk_days=None, retries=1, backoff_base_seconds=0.0,
                )
        assert res["success"] == 1
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert "contract" in out.columns
        assert out["contract"].isna().all()

    def test_download_dedup_with_contract_column(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        fake = self._FakeDownloadConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDownloadConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.resolve_and_cache", return_value={1: "ESH6"}):
                db.download_futures(
                    ["ES"], start="2024-01-02", end="2024-01-03",
                    build=False, chunk_days=None, retries=1, backoff_base_seconds=0.0,
                )
                db.download_futures(
                    ["ES"], start="2024-01-02", end="2024-01-03",
                    build=False, chunk_days=None, retries=1, backoff_base_seconds=0.0,
                )
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert len(out) == 1
        assert out["contract"].iloc[0] == "ESH6"

    def test_download_schema_merge_old_without_contract(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        existing = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02 12:00:00")],
            "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
            "volume": [100.0], "instrument_id": [1],
        })
        db._store.upsert_symbol(source, "ES", existing, "1m", False)
        fake = self._FakeDownloadConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDownloadConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.resolve_and_cache", return_value={1: "ESH6"}):
                db.download_futures(
                    ["ES"], start="2024-01-02", end="2024-01-03",
                    build=False, chunk_days=None, retries=1, backoff_base_seconds=0.0,
                )
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert "contract" in out.columns
        assert len(out) == 1
        assert out["contract"].iloc[0] == "ESH6"

    def test_update_adds_contract_column(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        existing = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02 12:00:00")],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0],
            "volume": [1.0], "instrument_id": [1],
        })
        db._store.upsert_symbol(source, "ES", existing, "1m", False)
        fake = self._FakeDownloadConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeDownloadConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.resolve_and_cache", return_value={1: "ESH6"}):
                with patch("photondata.futures.rebuild_futures", lambda *a, **k: {}):
                    db.update_futures(
                        products=["ES"], chunk_days=None, retries=1, backoff_base_seconds=0.0,
                    )
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert "contract" in out.columns
        assert out["contract"].notna().any()

    def test_update_handles_available_end_bound(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        existing = pd.DataFrame({
            "time": [pd.Timestamp("2026-03-31 23:59:00")],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0],
            "volume": [1.0], "instrument_id": [1],
        })
        db._store.upsert_symbol(source, "ES", existing, "1m", False)
        fake = self._FakeAvailableEndConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeAvailableEndConnector):
            db._connectors["databento"] = fake
            with patch("photondata.futures.resolve_and_cache", return_value={1: "ESM6"}):
                with patch("photondata.futures.rebuild_futures", lambda *a, **k: {}):
                    res = db.update_futures(
                        products=["ES"], chunk_days=None, retries=5, backoff_base_seconds=0.0,
                    )
        assert res["success"] == 1
        assert res["failed"] == 0
        assert len(fake.calls) == 2
        # The first window ends when the newest complete Eastern day ends (REVIEW-1129 2026-12-10,
        # core._futures_fetch_end), so it is a UTC instant at New York midnight, not a UTC date.
        first_end = pd.Timestamp(fake.calls[0][2])
        assert first_end == first_end.tz_convert("US/Eastern").normalize()
        assert pd.Timestamp(fake.calls[1][2]) == pd.Timestamp("2026-04-27 20:49:00+00:00")
        state = db._store.read_state(source)
        assert state.get("ES", {}).get("missing_ranges", []) == []
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert pd.to_datetime(out["time"]).max() == pd.Timestamp("2026-04-27 20:49:00")
        assert "contract" in out.columns
        assert out["contract"].notna().any()

    def test_backadjust_preserves_contract(self):
        daily = pd.DataFrame({
            "date": pd.bdate_range("2024-01-02", periods=5),
            "symbol": ["ES"] * 5,
            "open": [100, 101, 102, 120, 121],
            "high": [100, 101, 102, 120, 121],
            "low": [100, 101, 102, 120, 121],
            "close": [100, 101, 102, 120, 121],
            "volume": [1, 1, 1, 1, 1],
            "contract": ["ESH6", "ESH6", "ESH6", "ESM6", "ESM6"],
        })
        rolls = pd.DataFrame([{
            "roll_date": pd.Timestamp("2024-01-05"),
            "prev_close": 102.0,
            "next_open": 120.0,
            "ratio_factor": 120.0 / 102.0,
            "diff_factor": 18.0,
        }])
        r = ratio_backadjust(daily, rolls)
        d = difference_backadjust(daily, rolls)
        pd.testing.assert_series_equal(r["contract"], daily["contract"])
        pd.testing.assert_series_equal(d["contract"], daily["contract"])

    def test_get_multi_symbol_include_contract(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        es = _make_1m_bars(
            "ES", n_days=5, roll_day=2, instrument_id=1000, roll_instrument_id=1001,
            contract="ESH6", roll_contract="ESM6",
        )
        nq = _make_1m_bars(
            "NQ", n_days=5, roll_day=2, instrument_id=2000, roll_instrument_id=2001,
            contract="NQH6", roll_contract="NQM6",
        )
        db._store.upsert_symbol(source, "ES", es, "1m", False)
        db._store.upsert_symbol(source, "NQ", nq, "1m", False)
        rebuild_futures(db._store, "ES", source=source)
        rebuild_futures(db._store, "NQ", source=source)
        out = db.get(["ES", "NQ"], market="futures", include_contract=True, sync=False)
        assert "contract" in out.columns
        symbols = set(out.index.get_level_values("symbol"))
        assert symbols == {"ES", "NQ"}

    def test_get_adjusted_1m_include_contract(self, db_with_contract_data):
        out = db_with_contract_data.get(
            "ES", market="futures", timeframe="1m",
            adjusted=True, include_contract=True, sync=False,
        )
        assert "contract" in out.columns
        assert out["contract"].notna().any()

    def test_resolve_futures_contracts_populates_cache(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3, instrument_id=1000, roll_instrument_id=1001)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        fake = self._FakeResolveConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeResolveConnector):
            db._connectors["databento"] = fake
            db.resolve_futures_contracts("ES", update_parquets=False)
        cache = load_symbology_cache(db._store)
        assert cache[1000] == "ESH6"
        assert cache[1001] == "ESM6"

    def test_resolve_futures_contracts_rewrites_1m(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3, instrument_id=1000, roll_instrument_id=1001)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        fake = self._FakeResolveConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeResolveConnector):
            db._connectors["databento"] = fake
            db.resolve_futures_contracts("ES", update_parquets=True)
        path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        out = pd.read_parquet(path)
        assert "contract" in out.columns
        assert out["contract"].notna().any()
        result = db.resolve_futures_contracts("ES", update_parquets=True)
        assert "rebuild" in result["ES"]

    def test_resolve_futures_contracts_rebuild_enriches_daily_and_rolls(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3, instrument_id=1000, roll_instrument_id=1001)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        fake = self._FakeResolveConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeResolveConnector):
            db._connectors["databento"] = fake
            db.resolve_futures_contracts("ES", update_parquets=True)
        daily = pd.read_parquet(db.path / "databento" / "futures" / "bars" / "1d" / "raw" / "ES.parquet")
        rolls = read_rolls(db._store, "ES", source=source)
        assert "contract" in daily.columns
        assert daily["contract"].notna().any()
        assert "prev_contract" in rolls.columns
        assert "next_contract" in rolls.columns
        assert rolls["prev_contract"].notna().any()
        assert rolls["next_contract"].notna().any()

    def test_resolve_futures_contracts_idempotent(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3, instrument_id=1000, roll_instrument_id=1001)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        fake = self._FakeResolveConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeResolveConnector):
            db._connectors["databento"] = fake
            db.resolve_futures_contracts("ES", update_parquets=True)
            first_calls = len(fake.calls)
            db.resolve_futures_contracts("ES", update_parquets=True)
            second_calls = len(fake.calls)
        assert first_calls >= 1
        assert second_calls == first_calls

    def test_resolve_futures_contracts_multiple_symbols(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        es = _make_1m_bars("ES", n_days=5, roll_day=2, instrument_id=1000, roll_instrument_id=1001)
        nq = _make_1m_bars("NQ", n_days=5, roll_day=2, instrument_id=2000, roll_instrument_id=2001)
        db._store.upsert_symbol(source, "ES", es, "1m", False)
        db._store.upsert_symbol(source, "NQ", nq, "1m", False)
        fake = self._FakeResolveConnector(mapping={
            1000: "ESH6", 1001: "ESM6", 2000: "NQH6", 2001: "NQM6",
        })
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeResolveConnector):
            db._connectors["databento"] = fake
            results = db.resolve_futures_contracts(["ES", "NQ"], update_parquets=True)
        assert set(results.keys()) == {"ES", "NQ"}
        es_1m = pd.read_parquet(db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet")
        nq_1m = pd.read_parquet(db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "NQ.parquet")
        assert "contract" in es_1m.columns and es_1m["contract"].notna().any()
        assert "contract" in nq_1m.columns and nq_1m["contract"].notna().any()

    def test_instrument_id_zero_or_nan(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = pd.DataFrame({
            "time": pd.to_datetime([
                "2024-01-02 14:30:00", "2024-01-02 14:31:00", "2024-01-02 14:32:00",
            ]),
            "symbol": ["ES", "ES", "ES"],
            "open": [100.0, 101.0, 102.0],
            "high": [100.0, 101.0, 102.0],
            "low": [100.0, 101.0, 102.0],
            "close": [100.0, 101.0, 102.0],
            "volume": [1.0, 1.0, 1.0],
            "instrument_id": [1000, 0, np.nan],
        })
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        fake = self._FakeResolveConnector(mapping={1000: "ESH6"})
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeResolveConnector):
            db._connectors["databento"] = fake
            db.resolve_futures_contracts("ES", update_parquets=True)
        out = pd.read_parquet(db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet")
        assert out.loc[out["instrument_id"] == 1000, "contract"].iloc[0] == "ESH6"
        assert out.loc[out["instrument_id"] == 0, "contract"].isna().all()
        assert out.loc[out["instrument_id"].isna(), "contract"].isna().all()

    def test_resolve_futures_contracts_cache_only_mode(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        source = "databento/futures"
        df = _make_1m_bars("ES", n_days=6, roll_day=3, instrument_id=1000, roll_instrument_id=1001)
        db._store.upsert_symbol(source, "ES", df, "1m", False)
        fake = self._FakeResolveConnector()
        with patch("photondata.connectors.databento.DatabentoConnector", self._FakeResolveConnector):
            db._connectors["databento"] = fake
            db.resolve_futures_contracts("ES", update_parquets=False)
        path_1m = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
        one_min = pd.read_parquet(path_1m)
        assert "contract" not in one_min.columns
        path_1d = db.path / "databento" / "futures" / "bars" / "1d" / "raw" / "ES.parquet"
        daily = pd.read_parquet(path_1d)
        assert "contract" not in daily.columns
        rolls = read_rolls(db._store, "ES", source=source)
        assert "prev_contract" in rolls.columns
        assert "next_contract" in rolls.columns
        assert rolls["prev_contract"].notna().any()
