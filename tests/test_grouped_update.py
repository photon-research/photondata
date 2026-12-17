"""Tests for grouped daily update optimization (Polygon).

"""
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from photondata.core import FlexData
from photondata.connectors.polygon import PolygonConnector
from photondata.connectors.base import BaseConnector

FIXED_NOW = pd.Timestamp("2026-04-01 17:00", tz="US/Eastern")  # after the close
FIXED_TODAY = "2026-04-01"


# ── Helpers ──────────────────────────────────────────────────────────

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


def _make_grouped_response(symbols, date, seed=42):
    """Build a DataFrame mimicking PolygonConnector.grouped_daily() output."""
    rng = np.random.default_rng(seed)
    rows = []
    for sym in symbols:
        rows.append({
            "time": pd.Timestamp(date),
            "symbol": sym,
            "open": 100 + rng.uniform(-5, 5),
            "high": 105 + rng.uniform(0, 5),
            "low": 95 + rng.uniform(-5, 0),
            "close": 100 + rng.uniform(-3, 3),
            "volume": float(rng.integers(10_000, 1_000_000)),
            "vwap": 100 + rng.uniform(-2, 2),
            "cnt": float(rng.integers(100, 10_000)),
        })
    return pd.DataFrame(rows)


def _frozen_now(*args, **kwargs):
    """Replacement for pd.Timestamp.now that returns fixed date."""
    return FIXED_NOW


class FakePolygonConnector(PolygonConnector):
    """PolygonConnector subclass with canned grouped_daily + download_bars."""
    def __init__(self, grouped_data=None, bars_data=None):
        self.api_key = "fake"
        self.timeout = 30.0
        self.max_retries = 0
        self.convert_to_tz = "US/Eastern"
        self.filter_us_regular_hours = False
        self._grouped_data = grouped_data or {}
        self._bars_data = bars_data or {}
        self.grouped_calls = []
        self.download_bars_calls = []

    def grouped_daily(self, date, *, adjusted=True):
        self.grouped_calls.append((date, adjusted))
        return self._grouped_data.get((date, adjusted), pd.DataFrame())

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.download_bars_calls.append((symbol, timeframe, adjusted))
        key = (symbol, timeframe, adjusted)
        if key in self._bars_data:
            return self._bars_data[key].copy()
        bars = _make_bars(symbol, 50, start)
        if timeframe != "1d":
            bars["time"] += pd.Timedelta(hours=15)  # intraday bars inside the US session (UTC)
        return bars


class FakeNonPolygonConnector(BaseConnector):
    def download_bars(self, symbol, timeframe, start, end, adjusted):
        return _make_bars(symbol, 50, start).copy()
    def list_symbols(self, **kw):
        return []


# ── Fixtures ─────────────────────────────────────────────────────────

N_SYMS = 30  # above _GROUPED_MIN_SYMBOLS=20

@pytest.fixture
def db(tmp_path):
    from photondata.sessions import _get_xnys_sessions
    _get_xnys_sessions()
    return FlexData(str(tmp_path))


def _seed_symbols(db, connector, symbols, end_date="2026-03-28", timeframe="1d"):
    """Download symbols so they have local state, then backdate end to simulate staleness."""
    with patch("photondata.core.get_connector", return_value=connector):
        db.download(symbols, source="polygon", timeframe=timeframe)
    state = db._store.read_state("polygon")
    for sym in symbols:
        for adj_key in ("adjusted", "raw"):
            entry = state.get(sym, {}).get(timeframe, {}).get(adj_key)
            if entry:
                entry["end"] = end_date
    db._store.write_state("polygon", state)
    return state


# ── Test: Grouped path activates correctly ───────────────────────────

class TestGroupedActivates:
    def test_grouped_used_when_conditions_met(self, db):
        """30 symbols, daily, Polygon, gap ≤5d → grouped path taken."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        grouped_resp_31 = _make_grouped_response(syms, "2026-03-31")
        grouped_resp_30 = _make_grouped_response(syms, "2026-03-30", seed=77)
        grouped_resp_01 = _make_grouped_response(syms, FIXED_TODAY, seed=99)
        connector = FakePolygonConnector(grouped_data={
            ("2026-03-30", True): grouped_resp_30,
            ("2026-03-30", False): grouped_resp_30,
            ("2026-03-31", True): grouped_resp_31,
            ("2026-03-31", False): grouped_resp_31,
            (FIXED_TODAY, True): grouped_resp_01,
            (FIXED_TODAY, False): grouped_resp_01,
        })
        _seed_symbols(db, connector, syms, end_date="2026-03-28")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(syms, timeframe="1d", source="polygon")
        assert result["success"] == N_SYMS
        assert result["failed"] == 0
        assert len(connector.grouped_calls) > 0, "grouped_daily should have been called"

    def test_grouped_updates_state_end_dates(self, db):
        """State end dates should advance after grouped update."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        grouped_resp = _make_grouped_response(syms, FIXED_TODAY)
        connector = FakePolygonConnector(grouped_data={
            (FIXED_TODAY, True): grouped_resp,
            (FIXED_TODAY, False): grouped_resp,
        })
        _seed_symbols(db, connector, syms, end_date="2026-03-31")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            db.update(syms, timeframe="1d", source="polygon")
        state = db._store.read_state("polygon")
        for sym in syms:
            adj_end = pd.Timestamp(state[sym]["1d"]["adjusted"]["end"])
            assert adj_end >= pd.Timestamp(FIXED_TODAY), f"{sym} adj end didn't advance"

    def test_download_start_preserved_after_grouped_update(self, db):
        """download_start must survive grouped update (same as per-symbol)."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        grouped_resp = _make_grouped_response(syms, FIXED_TODAY)
        connector = FakePolygonConnector(grouped_data={
            (FIXED_TODAY, True): grouped_resp,
            (FIXED_TODAY, False): grouped_resp,
        })
        with patch("photondata.core.get_connector", return_value=connector):
            db.download(syms, source="polygon", timeframe="1d", start="2003-01-01")
        state = db._store.read_state("polygon")
        dl_starts = {}
        for sym in syms:
            entry = state[sym]["1d"]["adjusted"]
            dl_starts[sym] = entry.get("download_start")
            entry["end"] = "2026-03-31"
            raw = state[sym]["1d"].get("raw")
            if raw:
                raw["end"] = "2026-03-31"
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            db.update(syms, timeframe="1d", source="polygon")
        state_after = db._store.read_state("polygon")
        for sym in syms:
            assert state_after[sym]["1d"]["adjusted"].get("download_start") == dl_starts[sym]

    def test_grouped_data_actually_written_to_disk(self, db):
        """Verify new bars from grouped response appear in stored data."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        grouped_resp = _make_grouped_response(syms, FIXED_TODAY)
        connector = FakePolygonConnector(grouped_data={
            (FIXED_TODAY, True): grouped_resp,
            (FIXED_TODAY, False): grouped_resp,
        })
        _seed_symbols(db, connector, syms, end_date="2026-03-31")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            db.update(syms, timeframe="1d", source="polygon")
        df = db.get(syms[0], source="polygon", timeframe="1d", sync=False, adjusted=True)
        assert pd.Timestamp(FIXED_TODAY) in df.index


# ── Test: Grouped path NOT activated ─────────────────────────────────

class TestGroupedSkipped:
    def test_skipped_too_few_symbols(self, db):
        """<20 symbols → per-symbol path, no grouped calls."""
        syms = [f"SYM{i}" for i in range(5)]
        connector = FakePolygonConnector()
        _seed_symbols(db, connector, syms, end_date="2026-03-31")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(syms, timeframe="1d", source="polygon")
        assert result["success"] >= 1
        assert len(connector.grouped_calls) == 0

    def test_skipped_non_polygon_source(self, db):
        """Non-Polygon connector → per-symbol path."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        connector = FakeNonPolygonConnector()
        with patch("photondata.core.get_connector", return_value=connector):
            db.download(syms, source="eodhd", timeframe="1d")
            result = db.update(syms, timeframe="1d", source="eodhd")
        assert result["success"] >= 1

    def test_skipped_intraday_timeframe(self, db):
        """Intraday-only update → no grouped calls."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        connector = FakePolygonConnector()
        with patch("photondata.core.get_connector", return_value=connector):
            db.download(syms, source="polygon", timeframe="5m")
        state = db._store.read_state("polygon")
        for sym in syms:
            entry = state.get(sym, {}).get("5m", {}).get("raw")
            if entry:
                entry["end"] = "2026-03-31"
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(syms, timeframe="5m", source="polygon")
        assert len(connector.grouped_calls) == 0

    def test_skipped_use_grouped_false(self, db):
        """Explicit use_grouped=False → per-symbol path."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        connector = FakePolygonConnector()
        _seed_symbols(db, connector, syms, end_date="2026-03-31")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(syms, timeframe="1d", source="polygon", use_grouped=False)
        assert result["success"] >= 1
        assert len(connector.grouped_calls) == 0

    def test_skipped_gap_too_large(self, db):
        """All symbols >5 days stale → grouped skipped (falls through to per-symbol)."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        connector = FakePolygonConnector()
        _seed_symbols(db, connector, syms, end_date="2026-03-01")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(syms, timeframe="1d", source="polygon")
        assert len(connector.grouped_calls) == 0

    def test_skipped_mixed_daily_and_intraday(self, db):
        """State has both 1d and 5m → all_daily=False → per-symbol for everything."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        connector = FakePolygonConnector()
        # Download both daily and 5m
        with patch("photondata.core.get_connector", return_value=connector):
            db.download(syms, source="polygon", timeframe="1d")
            db.download(syms, source="polygon", timeframe="5m")
        # Backdate everything
        state = db._store.read_state("polygon")
        for sym in syms:
            for tf in ("1d", "5m"):
                for ak in ("adjusted", "raw"):
                    entry = state.get(sym, {}).get(tf, {}).get(ak)
                    if entry:
                        entry["end"] = "2026-03-31"
        db._store.write_state("polygon", state)
        # Update all timeframes (timeframe=None)
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(syms, source="polygon")
        # Grouped should NOT have been used (mixed timeframes)
        assert len(connector.grouped_calls) == 0
        assert result["success"] >= 1


# ── Test: Fallback and mixed scenarios ───────────────────────────────

class TestGroupedFallback:
    def test_symbols_missing_from_grouped_degrade_only_missing_symbols(self, db):
        """Symbols omitted from an expected session are reported incomplete."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        partial_syms = syms[:20]  # only 20 of 30 in grouped response
        grouped_resp = _make_grouped_response(partial_syms, FIXED_TODAY)
        connector = FakePolygonConnector(grouped_data={
            (FIXED_TODAY, True): grouped_resp,
            (FIXED_TODAY, False): grouped_resp,
        })
        _seed_symbols(db, connector, syms, end_date="2026-03-31")
        connector.download_bars_calls.clear()
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(syms, timeframe="1d", source="polygon")
        assert result["success"] == 20
        assert result["failed"] == 10
        assert set(result["failed_symbols"]) == set(syms[20:])
        assert len(connector.grouped_calls) > 0
        assert not connector.download_bars_calls

    def test_empty_grouped_response_weekend_is_noop(self, db):
        """A range containing no exchange session remains a successful no-op."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        connector = FakePolygonConnector(grouped_data={})  # all empty
        _seed_symbols(db, connector, syms, end_date="2026-04-03")
        weekend_now = pd.Timestamp("2026-04-04", tz="US/Eastern")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", return_value=weekend_now):
            result = db.update(syms, timeframe="1d", source="polygon")
        assert result["success"] == N_SYMS
        assert result["failed"] == 0

    def test_mixed_stale_symbols_splits_correctly(self, db):
        """Mix of ≤5d and >5d stale symbols: recent → grouped, old → per-symbol."""
        recent_syms = [f"REC{i}" for i in range(25)]
        old_syms = [f"OLD{i}" for i in range(10)]
        all_syms = recent_syms + old_syms
        grouped_resp = _make_grouped_response(recent_syms, FIXED_TODAY)
        connector = FakePolygonConnector(grouped_data={
            (FIXED_TODAY, True): grouped_resp,
            (FIXED_TODAY, False): grouped_resp,
        })
        with patch("photondata.core.get_connector", return_value=connector):
            db.download(all_syms, source="polygon", timeframe="1d")
        state = db._store.read_state("polygon")
        for sym in recent_syms:
            for ak in ("adjusted", "raw"):
                entry = state.get(sym, {}).get("1d", {}).get(ak)
                if entry:
                    entry["end"] = "2026-03-31"
        for sym in old_syms:
            for ak in ("adjusted", "raw"):
                entry = state.get(sym, {}).get("1d", {}).get(ak)
                if entry:
                    entry["end"] = "2026-02-01"  # >5 days
        db._store.write_state("polygon", state)
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result = db.update(all_syms, timeframe="1d", source="polygon")
        assert result["success"] == len(all_syms)
        assert len(connector.grouped_calls) > 0  # grouped was used for recent
        # Old symbols went through per-symbol
        old_dl = [c for c in connector.download_bars_calls if c[0] in old_syms]
        assert len(old_dl) > 0


# ── Test: High-level API invisible ───────────────────────────────────

class TestHighLevelAPIInvisible:
    def test_fd_get_sync_uses_grouped_transparently(self, db):
        """fd.get(sync=True) should use grouped without caller awareness."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        grouped_resp = _make_grouped_response(syms, FIXED_TODAY)
        connector = FakePolygonConnector(grouped_data={
            (FIXED_TODAY, True): grouped_resp,
            (FIXED_TODAY, False): grouped_resp,
            ("2026-03-31", True): _make_grouped_response(syms, "2026-03-31", seed=88),
            ("2026-03-31", False): _make_grouped_response(syms, "2026-03-31", seed=88),
        })
        # end_date must be < stale_thresh (today - 1d = 2026-03-31) for _ensure_data to trigger update
        _seed_symbols(db, connector, syms, end_date="2026-03-28")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            df = db.get(syms, source="polygon", timeframe="1d", sync=True, realtime=False)
        assert not df.empty
        assert len(connector.grouped_calls) > 0

    def test_update_return_type_unchanged(self, db):
        """update() returns same dict schema regardless of grouped vs per-symbol."""
        syms = [f"SYM{i}" for i in range(N_SYMS)]
        grouped_resp = _make_grouped_response(syms, FIXED_TODAY)
        connector = FakePolygonConnector(grouped_data={
            (FIXED_TODAY, True): grouped_resp,
            (FIXED_TODAY, False): grouped_resp,
        })
        _seed_symbols(db, connector, syms, end_date="2026-03-31")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result_grouped = db.update(syms, timeframe="1d", source="polygon")
        # Per-symbol path (few symbols)
        few_syms = syms[:5]
        _seed_symbols(db, connector, few_syms, end_date="2026-03-31")
        with patch("photondata.core.get_connector", return_value=connector), \
             patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
            result_persym = db.update(few_syms, timeframe="1d", source="polygon")
        # Both should have same keys
        assert set(result_grouped.keys()) == {"success", "failed", "failed_symbols"}
        assert set(result_persym.keys()) == {"success", "failed", "failed_symbols"}


# ── Test: Connector grouped_daily ────────────────────────────────────

class TestPolygonGroupedDaily:
    def test_returns_correct_schema(self):
        """grouped_daily output has expected columns and types."""
        raw_payload = {
            "results": [
                {"T": "AAPL", "t": 1711929600000, "o": 170.0, "h": 172.0,
                 "l": 169.0, "c": 171.0, "v": 50000000, "vw": 170.5, "n": 300000},
                {"T": "MSFT", "t": 1711929600000, "o": 420.0, "h": 425.0,
                 "l": 418.0, "c": 423.0, "v": 20000000, "vw": 421.0, "n": 150000},
            ]
        }
        connector = PolygonConnector(api_key="fake")
        with patch.object(connector, "_request_json", return_value=raw_payload):
            df = connector.grouped_daily("2024-04-01", adjusted=True)
        assert list(df.columns[:6]) == ["time", "symbol", "open", "high", "low", "close"]
        assert len(df) == 2
        assert set(df["symbol"]) == {"AAPL", "MSFT"}
        assert df["time"].dtype == "datetime64[ns]"
        assert df["time"].iloc[0] == pd.Timestamp("2024-04-01")

    def test_time_is_the_requested_session_when_t_is_the_next_utc_day(self):
        """Since 2026-12-07 Polygon stamps grouped bars 20:00 New York (01:00 UTC the next day)."""
        payload = {"results": [{"T": "AAPL", "t": 1796691600000, "o": 348.84, "h": 352.16,
                                "l": 345.33, "c": 349.46, "v": 30017582.8}]}
        connector = PolygonConnector(api_key="fake")
        with patch.object(connector, "_request_json", return_value=payload):
            df = connector.grouped_daily("2026-12-07", adjusted=False)
        assert df["time"].tolist() == [pd.Timestamp("2026-12-07")]
        assert df["time"].dtype == "datetime64[ns]"

    def test_empty_response(self):
        connector = PolygonConnector(api_key="fake")
        with patch.object(connector, "_request_json", return_value={"results": []}):
            df = connector.grouped_daily("2024-04-01")
        assert df.empty

    def test_none_results(self):
        connector = PolygonConnector(api_key="fake")
        with patch.object(connector, "_request_json", return_value={"results": None}):
            df = connector.grouped_daily("2024-04-01")
        assert df.empty

    def test_fallback_time_from_date_arg(self):
        """If 't' column missing, time comes from date argument."""
        raw_payload = {
            "results": [
                {"T": "AAPL", "o": 170.0, "h": 172.0, "l": 169.0,
                 "c": 171.0, "v": 50000000},
            ]
        }
        connector = PolygonConnector(api_key="fake")
        with patch.object(connector, "_request_json", return_value=raw_payload):
            df = connector.grouped_daily("2024-04-01")
        assert df["time"].iloc[0] == pd.Timestamp("2024-04-01")

    def test_adjusted_param_passed(self):
        """Verify adjusted parameter is forwarded to API."""
        connector = PolygonConnector(api_key="fake")
        captured = {}
        def fake_request(path, params=None):
            captured["params"] = params
            return {"results": []}
        with patch.object(connector, "_request_json", side_effect=fake_request):
            connector.grouped_daily("2024-04-01", adjusted=False)
        assert captured["params"]["adjusted"] == "false"


def test_failed_grouped_day_holds_state_before_it(db, caplog):
    """Mon 3/30 fetch fails, Tue-Wed succeed: next sync must retry Monday."""
    syms = [f"SYM{i}" for i in range(N_SYMS)]
    data = {}
    for seed, day in enumerate(("2026-03-31", FIXED_TODAY)):
        resp = _make_grouped_response(syms, day, seed=seed)
        data[(day, True)] = data[(day, False)] = resp

    class _MondayFails(FakePolygonConnector):
        def grouped_daily(self, date, *, adjusted=True):
            if date == "2026-03-30":
                raise RuntimeError("HTTP 502")
            return super().grouped_daily(date, adjusted=adjusted)

    connector = _MondayFails(grouped_data=data)
    _seed_symbols(db, connector, syms, end_date="2026-03-27")
    with patch("photondata.core.get_connector", return_value=connector), \
         patch.object(pd.Timestamp, "now", side_effect=_frozen_now), \
         caplog.at_level("WARNING", logger="flexdata"):
        db.update(syms, timeframe="1d", source="polygon", detailed=True)
    assert "miss a recent session" in caplog.text
    state = db._store.read_state("polygon")
    for sym in syms:
        for adj_key in ("adjusted", "raw"):
            assert pd.Timestamp(state[sym]["1d"][adj_key]["end"]) == pd.Timestamp("2026-03-27")


def test_dead_names_skip_per_symbol_but_a_name_trading_again_keeps_it(db):
    """No bar for >90 days and none on the newest grouped session: skipped, no per-symbol request. A long-stale
    name that is in the newest grouped response (trades again) still gets its per-symbol update."""
    recent = [f"REC{i}" for i in range(25)]
    dead = [f"DEAD{i}" for i in range(10)]
    back, mid = "BACK", "MID"  # BACK: stale >90 d but trading again; MID: 6-90 d stale
    grouped = _make_grouped_response(recent + [back], FIXED_TODAY)
    connector = FakePolygonConnector(grouped_data={(FIXED_TODAY, True): grouped, (FIXED_TODAY, False): grouped})
    with patch("photondata.core.get_connector", return_value=connector):
        db.download(recent + dead + [back, mid], source="polygon", timeframe="1d")
    state = db._store.read_state("polygon")
    ends = {**{s: "2026-03-31" for s in recent}, **{s: "2025-10-01" for s in dead + [back]}, mid: "2026-02-01"}
    for sym, end in ends.items():
        for ak in ("adjusted", "raw"):
            state[sym]["1d"][ak]["end"] = end
    db._store.write_state("polygon", state)
    connector.download_bars_calls.clear()
    with patch("photondata.core.get_connector", return_value=connector), \
         patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
        result = db.update(timeframe="1d", source="polygon", detailed=True)
    asked = {c[0] for c in connector.download_bars_calls}
    assert not asked & set(dead)
    assert {back, mid} <= asked
    assert sorted(result["skipped_inactive"]) == sorted(dead)
    assert not set(dead) & set(result["failed_symbols"])


def test_no_newest_grouped_response_skips_nothing(db):
    """Without a whole-market response for the newest session there is no evidence a name is dead."""
    recent = [f"REC{i}" for i in range(25)]
    dead = [f"DEAD{i}" for i in range(3)]
    connector = FakePolygonConnector(grouped_data={})
    with patch("photondata.core.get_connector", return_value=connector):
        db.download(recent + dead, source="polygon", timeframe="1d")
    state = db._store.read_state("polygon")
    for sym in recent + dead:
        for ak in ("adjusted", "raw"):
            state[sym]["1d"][ak]["end"] = "2026-03-31" if sym in recent else "2025-10-01"
    db._store.write_state("polygon", state)
    connector.download_bars_calls.clear()
    with patch("photondata.core.get_connector", return_value=connector), \
         patch.object(pd.Timestamp, "now", side_effect=_frozen_now):
        result = db.update(timeframe="1d", source="polygon", detailed=True)
    assert set(dead) <= {c[0] for c in connector.download_bars_calls}
    assert "skipped_inactive" not in result
