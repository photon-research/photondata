"""Delisted and halted names in a source-wide pass (2026-11-12).

A Polygon store keeps ~8,000 delisted names next to ~10,000 trading ones. Every night the adjusted refresh
counted each delisted name as "changed" (no provider bar on the compare date) and redownloaded its whole history,
and the daily update redownloaded the whole adjusted history of every name outside the grouped fast path. Both now
act only on evidence: a name with no bar on either side is not refreshed, and a full adjusted redownload in an
update needs new raw bars (or an adjusted lane behind raw).
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from photondata.connectors.base import BaseConnector
from photondata.core import FlexData

NOW = pd.Timestamp("2026-04-01 10:00:00", tz="US/Eastern")  # target 2026-04-01, compare date 2026-03-31


def _bars(symbol, start, n, close=100.0):
    dates = pd.bdate_range(start, periods=n)
    c = close + np.arange(n, dtype=float)
    return pd.DataFrame({"time": dates, "symbol": symbol, "open": c, "high": c + 1, "low": c - 1,
                         "close": c, "volume": 1000.0})


def _seed(db, source, frames, adjusted_only=False):
    for frame in frames:
        sym = frame["symbol"].iloc[0]
        db._store.write_symbol(source, sym, frame, "1d", True)
        if not adjusted_only:
            db._store.write_symbol(source, sym, frame, "1d", False)
    state = db._store.rebuild_state(source)
    db._store.write_state(source, state)
    return state


def _remote(rows):
    return pd.DataFrame([{"symbol": s, "close": c, "time": pd.Timestamp("2026-03-31")} for s, c in rows])


def _close_on(db, source, sym, day="2026-03-31"):
    return float(db._store.read_symbol(source, sym, "1d", True, day, day, ["close"])["close"].iloc[-1])


def _detect(db, source, connector, syms, state):
    with patch.object(pd.Timestamp, "now", lambda *a, **k: NOW):
        return db._diff_detect_changed_symbols(source, connector, syms, state)


def test_a_delisted_name_is_not_refreshed_but_a_split_still_is(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    state = _seed(db, "alpaca", [_bars("LIVE", "2026-03-25", 5), _bars("SPLIT", "2026-03-25", 5),
                                 _bars("DEAD", "2025-01-02", 20)])
    remote = _remote([("LIVE", _close_on(db, "alpaca", "LIVE")), ("SPLIT", _close_on(db, "alpaca", "SPLIT") / 2)])
    connector = MagicMock()
    connector.download_bars_multi.return_value = remote
    assert _detect(db, "alpaca", connector, ["LIVE", "SPLIT", "DEAD"], state) == ["SPLIT"]


def test_a_name_with_no_trade_on_the_compare_date_is_not_refreshed(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    thin = _bars("THIN", "2026-03-25", 5)
    thin = thin[thin["time"] != pd.Timestamp("2026-03-31")]  # traded before and after, not on the compare date
    thin = pd.concat([thin, _bars("THIN", "2026-04-01", 1)])
    state = _seed(db, "alpaca", [_bars("LIVE", "2026-03-25", 5), thin])
    connector = MagicMock()
    connector.download_bars_multi.return_value = _remote([("LIVE", _close_on(db, "alpaca", "LIVE"))])
    assert _detect(db, "alpaca", connector, ["LIVE", "THIN"], state) == []


def test_a_bar_on_one_side_only_is_still_refreshed(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    state = _seed(db, "alpaca", [_bars("GONE", "2026-03-25", 5), _bars("BEHIND", "2026-03-02", 5)])
    connector = MagicMock()
    connector.download_bars_multi.return_value = _remote([("BEHIND", 50.0)])  # provider has it, the store does not
    assert sorted(_detect(db, "alpaca", connector, ["GONE", "BEHIND"], state)) == ["BEHIND", "GONE"]


def test_a_failed_comparison_refreshes_the_trading_names_only(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    state = _seed(db, "alpaca", [_bars("LIVE", "2026-03-25", 5), _bars("DEAD", "2025-01-02", 20)])
    connector = MagicMock()
    connector.download_bars_multi.side_effect = RuntimeError("provider down")
    assert _detect(db, "alpaca", connector, ["LIVE", "DEAD"], state) == ["LIVE"]


def test_a_failed_comparison_on_a_store_not_updated_lately_refreshes_every_name(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    state = _seed(db, "alpaca", [_bars("A", "2026-01-05", 5), _bars("B", "2026-01-06", 4)])
    connector = MagicMock()
    connector.download_bars_multi.side_effect = RuntimeError("provider down")
    assert _detect(db, "alpaca", connector, ["A", "B"], state) == ["A", "B"]


class _Provider(BaseConnector):
    """Per-symbol provider: a name has bars through ``last`` (inclusive)."""
    api_key = "test"

    def __init__(self, last):
        self.last = last
        self.calls = []

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.calls.append((symbol, adjusted, str(pd.Timestamp(start).date())))
        frame = _bars(symbol, "2026-01-02", 80)
        frame = frame[(frame["time"] >= pd.Timestamp(start)) & (frame["time"] <= pd.Timestamp(self.last[symbol]))]
        return frame.reset_index(drop=True)

    def list_symbols(self, **kwargs):
        return []


def _update(db, source, provider, syms):
    with patch("photondata.core.get_connector", return_value=provider), \
            patch.object(pd.Timestamp, "now", lambda *a, **k: NOW):
        return db.update(syms, source=source, timeframe="1d", use_grouped=False)


def test_update_skips_the_full_adjusted_redownload_of_a_name_with_no_new_bars(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    history = _bars("DEAD", "2026-01-02", 80)
    _seed(db, "eodhd", [history[history["time"] <= "2026-02-27"],
                        _bars("LIVE", "2026-01-02", 80).query("time <= '2026-03-27'")])
    provider = _Provider({"DEAD": "2026-02-27", "LIVE": "2026-03-31"})
    _update(db, "eodhd", provider, ["DEAD", "LIVE"])
    dead = [c for c in provider.calls if c[0] == "DEAD"]
    assert dead == [("DEAD", False, "2026-02-27")]  # one small raw request, no adjusted history
    live = sorted(c for c in provider.calls if c[0] == "LIVE")
    assert live == [("LIVE", False, "2026-03-27"), ("LIVE", True, "2026-01-02")]  # new bars: full redownload
    state = db._store.read_state("eodhd")
    assert str(state["LIVE"]["1d"]["adjusted"]["end"])[:10] == "2026-03-31"


def test_update_redownloads_an_adjusted_lane_behind_raw(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    frame = _bars("LAG", "2026-01-02", 80).query("time <= '2026-03-31'")
    db._store.write_symbol("eodhd", "LAG", frame, "1d", False)
    db._store.write_symbol("eodhd", "LAG", frame[frame["time"] <= "2026-03-20"], "1d", True)
    db._store.write_state("eodhd", db._store.rebuild_state("eodhd"))
    provider = _Provider({"LAG": "2026-03-31"})
    _update(db, "eodhd", provider, ["LAG"])
    assert ("LAG", True, "2026-01-02") in provider.calls
    assert str(db._store.read_state("eodhd")["LAG"]["1d"]["adjusted"]["end"])[:10] == "2026-03-31"


def test_update_of_an_adjusted_only_lane_still_redownloads(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed(db, "eodhd", [_bars("ADJ", "2026-01-02", 80).query("time <= '2026-03-27'")], adjusted_only=True)
    provider = _Provider({"ADJ": "2026-03-27"})
    _update(db, "eodhd", provider, ["ADJ"])
    assert provider.calls == [("ADJ", True, "2026-01-02")]


# ── The newest stored session is fetched again (Polygon grouped update) ──────────────────────────────────────────

def _grouped_world(tmp_path):
    from tests.test_grouped_update import FakePolygonConnector, _make_grouped_response
    from photondata.sessions import _get_xnys_sessions
    _get_xnys_sessions()
    db = FlexData(str(tmp_path), show_progress=False)
    syms = [f"S{i:02d}" for i in range(25)] + ["THIN"]
    for sym in syms:
        bars = _bars(sym, "2026-03-02", 22)  # through 2026-03-31
        db._store.write_symbol("polygon", sym, bars, "1d", True)
        db._store.write_symbol("polygon", sym, bars, "1d", False)
    db._store.write_state("polygon", db._store.rebuild_state("polygon"))
    grouped = {}
    for adj in (True, False):
        final = pd.concat([db._store.read_symbol("polygon", s, "1d", adj, "2026-03-31", "2026-03-31").reset_index().assign(symbol=s)
                           for s in syms if s != "THIN"], ignore_index=True)  # THIN: missing from grouped
        final.loc[final["symbol"] == "S00", ["close", "volume"]] = [123.45, 999999.0]  # S00 was preliminary
        grouped[("2026-03-31", adj)] = final
        grouped[("2026-04-01", adj)] = _make_grouped_response(syms[:-1], "2026-04-01")
    return db, FakePolygonConnector(grouped_data=grouped), syms


def test_a_preliminary_last_bar_is_rewritten_and_an_identical_one_is_left_alone(tmp_path):
    db, connector, syms = _grouped_world(tmp_path)
    before = {s: db._store._symbol_path("polygon", "1d", False, s).stat().st_mtime_ns for s in syms}
    with patch("photondata.core.get_connector", return_value=connector), \
            patch.object(pd.Timestamp, "now", lambda *a, **k: pd.Timestamp("2026-04-01 17:00", tz="US/Eastern")):
        result = db.update(syms, source="polygon", timeframe="1d", detailed=True)
    assert ("2026-03-31", False) in connector.grouped_calls
    fixed = db._store.read_symbol("polygon", "S00", "1d", False, "2026-03-31", "2026-03-31")
    assert fixed["close"].iloc[-1] == 123.45 and fixed["volume"].iloc[-1] == 999999.0
    kept = db._store.read_symbol("polygon", "S01", "1d", False, "2026-03-31", "2026-03-31")
    assert kept["close"].iloc[-1] == _bars("S01", "2026-03-02", 22)["close"].iloc[-1]
    # THIN is absent from the grouped payload on its stored session: that is not a failure of the refetch.
    reasons = result.get("failure_reasons", {}).get("THIN", "")
    assert "2026-03-31" not in reasons
    assert db._store._symbol_path("polygon", "1d", False, "THIN").stat().st_mtime_ns == before["THIN"]


def test_the_grouped_refetch_leaves_the_stored_adjusted_bar_for_the_split_check(tmp_path):
    db, connector, syms = _grouped_world(tmp_path)
    with patch("photondata.core.get_connector", return_value=connector), \
            patch.object(pd.Timestamp, "now", lambda *a, **k: pd.Timestamp("2026-04-01 17:00", tz="US/Eastern")):
        db.update(syms, source="polygon", timeframe="1d")
    assert ("2026-03-31", True) in connector.grouped_calls  # fetched for other names' gaps is fine
    adjusted = db._store.read_symbol("polygon", "S00", "1d", True, "2026-03-31", "2026-03-31")
    assert adjusted["close"].iloc[-1] == _bars("S00", "2026-03-02", 22)["close"].iloc[-1]  # not the provider's


def test_update_redownloads_adjusted_after_a_correction_of_the_last_raw_bar(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    _seed(db, "eodhd", [_bars("FIX", "2026-01-02", 80).query("time <= '2026-03-31'")])

    class Corrected(_Provider):
        def download_bars(self, symbol, timeframe, start, end, adjusted):
            frame = super().download_bars(symbol, timeframe, start, end, adjusted)
            frame.loc[frame["time"] == pd.Timestamp("2026-03-31"), "volume"] = 2000.0
            return frame

    provider = Corrected({"FIX": "2026-03-31"})
    _update(db, "eodhd", provider, ["FIX"])
    assert ("FIX", True, "2026-01-02") in provider.calls
    fixed = db._store.read_symbol("eodhd", "FIX", "1d", True, "2026-03-31", "2026-03-31")
    assert fixed["volume"].iloc[-1] == 2000.0


def test_a_failed_comparison_still_refreshes_an_adjusted_lane_behind_raw(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    frame = _bars("LAG", "2026-03-02", 22)
    db._store.write_symbol("alpaca", "LAG", frame, "1d", False)
    db._store.write_symbol("alpaca", "LAG", frame[frame["time"] <= "2026-03-10"], "1d", True)
    for sym in ("LIVE", "DEAD"):
        bars = _bars(sym, "2026-03-25", 5) if sym == "LIVE" else _bars(sym, "2025-01-02", 20)
        db._store.write_symbol("alpaca", sym, bars, "1d", True)
        db._store.write_symbol("alpaca", sym, bars, "1d", False)
    state = db._store.rebuild_state("alpaca")
    db._store.write_state("alpaca", state)
    connector = MagicMock()
    connector.download_bars_multi.side_effect = RuntimeError("provider down")
    assert _detect(db, "alpaca", connector, ["LAG", "LIVE", "DEAD"], state) == ["LAG", "LIVE"]


def test_a_run_after_midnight_does_not_expect_todays_session(tmp_path):
    # 2026-11-13: the nightly job moved to 00:30 New York counted the not-yet-traded session as missing for every
    # name (9,860 failures). Only closed sessions are fetched and expected.
    db, connector, syms = _grouped_world(tmp_path)
    with patch("photondata.core.get_connector", return_value=connector), \
            patch.object(pd.Timestamp, "now", lambda *a, **k: pd.Timestamp("2026-04-02 00:30", tz="US/Eastern")):
        result = db.update(syms, source="polygon", timeframe="1d", detailed=True)
    assert all(day != "2026-04-02" for day, _ in connector.grouped_calls)
    assert not any("2026-04-02" in why for why in result.get("failure_reasons", {}).values())
    assert str(db._store.read_state("polygon")["S01"]["1d"]["raw"]["end"])[:10] == "2026-04-01"


# 2026-11-16: the per-symbol request itself. A source-wide pass still asked every delisted name for new bars one
# by one (Polygon store: 7,592 names with no bar for >90 days, 25 min to 1 h 40 min a night). A name with
# no stored bar for >90 days and none in the provider's whole-market data for the last session is now skipped.

class _SnapshotProvider(_Provider):
    """EODHD-like: per-symbol bars plus a bulk last-day snapshot listing the names that traded."""

    def __init__(self, last, traded):
        super().__init__(last)
        self.traded = traded

    def download_daily_snapshot_multi(self, symbols, date, adjusted):
        return pd.DataFrame([{"symbol": s, "time": pd.Timestamp(date), "close": 1.0}
                             for s in symbols if s in self.traded])


class _BulkProvider(_Provider):
    """Alpaca-like: multi-symbol bars; a name has bars through ``last``."""

    def download_bars_multi(self, symbols, timeframe, start, end, adjusted):
        frames = [self.download_bars(s, timeframe, start, end, adjusted) for s in symbols]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _stale_world(tmp_path, source, live):
    db = FlexData(str(tmp_path), show_progress=False)
    old = _bars("X", "2025-06-02", 60)  # ends 2025-08-22, >90 days before 2026-04-01
    frames = [old.assign(symbol=s) for s in ("DEAD1", "DEAD2", "BACK")]
    frames += [_bars(s, "2026-01-02", 80).query("time <= '2026-03-27'") for s in live]
    _seed(db, source, frames)
    return db


def test_eodhd_update_skips_dead_names_and_keeps_one_trading_again(tmp_path):
    db = _stale_world(tmp_path, "eodhd", ["LIVE"])
    last = {"DEAD1": "2025-08-22", "DEAD2": "2025-08-22", "BACK": "2026-03-31", "LIVE": "2026-03-31"}
    provider = _SnapshotProvider(last, traded={"BACK", "LIVE"})
    with patch("photondata.core.get_connector", return_value=provider), \
            patch.object(pd.Timestamp, "now", lambda *a, **k: NOW):
        result = db.update(source="eodhd", timeframe="1d", detailed=True)
    asked = {c[0] for c in provider.calls}
    assert asked == {"BACK", "LIVE"}
    assert sorted(result["skipped_inactive"]) == ["DEAD1", "DEAD2"]
    assert str(db._store.read_state("eodhd")["BACK"]["1d"]["raw"]["end"])[:10] == "2026-03-31"


def test_a_failed_whole_market_check_skips_nothing(tmp_path):
    db = _stale_world(tmp_path, "eodhd", ["LIVE"])
    provider = _SnapshotProvider({"DEAD1": "2025-08-22", "DEAD2": "2025-08-22", "BACK": "2025-08-22",
                                  "LIVE": "2026-03-31"}, traded=set())
    provider.download_daily_snapshot_multi = MagicMock(side_effect=RuntimeError("HTTP 402"))
    with patch("photondata.core.get_connector", return_value=provider), \
            patch.object(pd.Timestamp, "now", lambda *a, **k: NOW):
        result = db.update(source="eodhd", timeframe="1d", detailed=True)
    assert {c[0] for c in provider.calls} == {"DEAD1", "DEAD2", "BACK", "LIVE"}
    assert "skipped_inactive" not in result


def test_alpaca_bulk_update_brings_back_a_name_trading_again(tmp_path):
    live = [f"L{i:02d}" for i in range(25)]
    db = _stale_world(tmp_path, "alpaca", live)
    last = {**{s: "2026-03-31" for s in live}, "DEAD1": "2025-08-22", "DEAD2": "2025-08-22", "BACK": "2026-03-31"}
    provider = _BulkProvider(last)
    with patch("photondata.core.get_connector", return_value=provider), \
            patch.object(pd.Timestamp, "now", lambda *a, **k: NOW):
        result = db.update(source="alpaca", timeframe="1d", detailed=True)
    assert sorted(result["skipped_inactive"]) == ["DEAD1", "DEAD2"]
    assert str(db._store.read_state("alpaca")["BACK"]["1d"]["raw"]["end"])[:10] == "2026-03-31"
    assert str(db._store.read_state("alpaca")["L00"]["1d"]["raw"]["end"])[:10] == "2026-03-31"
