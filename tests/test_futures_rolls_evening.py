"""Roll timing on full-session (Globex) minutes.

Databento switches the `.n.0` contract in the evening session (or at the Sunday
open), not at the RTH open. These fixtures carry full-session minutes so a roll
dated one session early, a factor that changes at the RTH close instead of at
the switch, or a holiday trade date without a daily bar all fail a test.
"""
import numpy as np
import pandas as pd
import pytest

from photondata.core import FlexData
from photondata.futures import (
    difference_backadjust, rebuild_futures, read_rolls,
)
from photondata.sessions import ET, et_to_trade_date, is_us_equity_trading_day

SOURCE = "databento/futures"
CONTANGO = 1.02          # each new contract trades 2% above the old one


def _price(t_utc: pd.DatetimeIndex) -> np.ndarray:
    """Old-contract price path: ~1% daily swings, ~1e-5 per minute."""
    minutes = (t_utc - pd.Timestamp("2026-01-01")) / pd.Timedelta("1min")
    return 100.0 * (1.0 + 0.01 * np.sin(2 * np.pi * np.asarray(minutes) / (60 * 24 * 3)))


def _full_session_1m(start, end, switches_et, overnight_only=()):
    """ES-style Globex minutes, Sun 18:00 to Fri 17:00 ET with a 17:00-18:00 break.

    `switches_et`: ET wall times of the first bar of each new contract.
    `overnight_only`: dates that trade only 00:00-08:00 and from 18:00 ET (a
    holiday with no RTH bars, so no daily bar).
    """
    overnight_only = {pd.Timestamp(d) for d in overnight_only}
    parts = []
    for day in pd.date_range(start, end, freq="D"):
        wd = day.weekday()
        if day in overnight_only:
            spans = [("00:00", "08:00"), ("18:00", "24:00")]
        elif wd == 5:
            spans = []
        elif wd == 6:
            spans = [("18:00", "24:00")]
        elif wd == 4:
            spans = [("00:00", "17:00")]
        else:
            spans = [("00:00", "17:00"), ("18:00", "24:00")]
        for a, b in spans:
            lo = day + pd.Timedelta(a + ":00")
            hi = day + pd.Timedelta(b + ":00")
            parts.append(pd.date_range(lo, hi - pd.Timedelta("1min"), freq="min"))
    et_wall = parts[0].append(parts[1:])
    t_utc = et_wall.tz_localize(ET).tz_convert("UTC").tz_localize(None)
    sw_utc = pd.DatetimeIndex([pd.Timestamp(s) for s in switches_et]).tz_localize(ET) \
        .tz_convert("UTC").tz_localize(None)
    seg = sw_utc.searchsorted(t_utc, side="right")      # contracts started so far
    px = _price(t_utc) * CONTANGO ** seg
    return pd.DataFrame({
        "time": t_utc, "open": px, "high": px, "low": px, "close": px,
        "volume": 1.0, "instrument_id": 1000 + seg,
    })


def _db(tmp_path, df_1m, method="ratio"):
    db = FlexData(str(tmp_path))
    db._store.upsert_symbol(SOURCE, "ES", df_1m, "1m", False)
    rebuild_futures(db._store, "ES", method=method, source=SOURCE)
    return db


def _same_contract_close(date: str) -> float:
    """Old-contract price of the 15:59 ET bar (the RTH daily close)."""
    t = pd.DatetimeIndex([pd.Timestamp(f"{date} 15:59")]).tz_localize(ET).tz_convert("UTC").tz_localize(None)
    return float(_price(t)[0])


def _utc(et_wall: str) -> pd.Timestamp:
    return pd.Timestamp(et_wall).tz_localize(ET).tz_convert("UTC").tz_localize(None)


# ── Daily roll date ──────────────────────────────────────────────────

class TestRollDate:
    def test_weekday_evening_switch_rolls_on_next_session(self, tmp_path):
        """Switch Tue 20:00 ET: Tuesday's RTH bar is the old contract."""
        df = _full_session_1m("2026-09-10", "2026-09-18", ["2026-09-15 20:00"])
        db = _db(tmp_path, df)
        rolls = read_rolls(db._store, "ES", source=SOURCE)
        assert len(rolls) == 1
        assert rolls["roll_date"].iloc[0] == pd.Timestamp("2026-09-16")
        assert rolls["transition_time"].iloc[0] == _utc("2026-09-15 20:00")
        assert rolls["gap_minutes"].iloc[0] == pytest.approx(1.0)

        adj = db.get("ES", market="futures", sync=False)["close"]
        for prev, day in [("2026-09-14", "2026-09-15"), ("2026-09-15", "2026-09-16"),
                          ("2026-09-16", "2026-09-17")]:
            same = _same_contract_close(day) / _same_contract_close(prev) - 1
            got = adj.loc[day] / adj.loc[prev] - 1
            assert got == pytest.approx(same, abs=1e-4), (day, got, same)

    def test_sunday_switch_rolls_on_monday(self, tmp_path):
        df = _full_session_1m("2026-09-09", "2026-09-17", ["2026-09-13 18:00"])
        db = _db(tmp_path, df)
        rolls = read_rolls(db._store, "ES", source=SOURCE)
        assert rolls["roll_date"].iloc[0] == pd.Timestamp("2026-09-14")
        # Friday 16:59 -> Sunday 18:00
        assert rolls["gap_minutes"].iloc[0] == pytest.approx(49 * 60 + 1)
        raw = db.get("ES", market="futures", adjusted=False, sync=False)["close"]
        adj = db.get("ES", market="futures", sync=False)["close"]
        assert adj.loc["2026-09-11"] == pytest.approx(raw.loc["2026-09-11"] * rolls["ratio_factor"].iloc[0])
        assert adj.loc["2026-09-14"] == pytest.approx(raw.loc["2026-09-14"])

    def test_holiday_eve_switch_rolls_on_next_open_session(self, tmp_path):
        """Switch Wed 18:30 before a closed Thursday: roll date is Friday."""
        df = _full_session_1m("2026-11-20", "2026-12-01", ["2026-11-25 18:30"],
                              overnight_only=["2026-11-26"])
        db = _db(tmp_path, df)
        daily = db.get("ES", market="futures", adjusted=False, sync=False)
        assert pd.Timestamp("2026-11-26") not in daily.index
        rolls = read_rolls(db._store, "ES", source=SOURCE)
        assert rolls["roll_date"].iloc[0] == pd.Timestamp("2026-11-27")


# ── Intraday adjustment by contract segment ──────────────────────────

class TestIntradaySegments:
    def test_factor_changes_exactly_at_switch(self, tmp_path):
        df = _full_session_1m("2026-09-10", "2026-09-18", ["2026-09-15 20:00"])
        db = _db(tmp_path, df)
        ratio = read_rolls(db._store, "ES", source=SOURCE)["ratio_factor"].iloc[0]
        raw = db.get("ES", market="futures", timeframe="1m", session="full",
                     adjusted=False, sync=False)["close"]
        adj = db.get("ES", market="futures", timeframe="1m", session="full", sync=False)["close"]
        assert not adj.isna().any()
        before = adj.loc["2026-09-14 16:00":"2026-09-15 19:59"]
        assert np.allclose(before, raw.loc[before.index] * ratio)
        after = adj.loc["2026-09-15 20:00":]
        assert np.allclose(after, raw.loc[after.index])
        # No fake jump at the RTH close and none at the switch.
        for a, b in [("2026-09-14 15:59", "2026-09-14 16:00"),
                     ("2026-09-15 19:59", "2026-09-15 20:00")]:
            assert adj.loc[b] / adj.loc[a] - 1 == pytest.approx(0.0, abs=1e-4)

    def test_holiday_eve_night_has_no_nan(self, tmp_path):
        df = _full_session_1m("2026-11-20", "2026-12-01", ["2026-11-25 18:30"],
                              overnight_only=["2026-11-26"])
        db = _db(tmp_path, df)
        adj = db.get("ES", market="futures", timeframe="1m", session="full", sync=False)
        night = adj.loc["2026-11-25 16:00":"2026-11-26 08:00", "close"]
        assert len(night) > 0
        assert not night.isna().any()
        assert night.loc["2026-11-25 18:30"] / night.loc["2026-11-25 18:29"] - 1 == \
            pytest.approx(0.0, abs=1e-4)

    def test_reads_with_time_of_day_bounds_have_no_nan(self, tmp_path):
        df = _full_session_1m("2026-09-10", "2026-09-18", ["2026-09-15 20:00"])
        db = _db(tmp_path, df)
        whole = db.get("ES", market="futures", timeframe="1m", session="full", sync=False)
        for start, end in [("2026-09-14 14:00", "2026-09-16 23:00"),
                           ("2026-09-15", "2026-09-15"),
                           ("2026-09-15 21:00", None)]:
            part = db.get("ES", market="futures", timeframe="1m", session="full",
                          start=start, end=end, sync=False)
            assert len(part) > 0
            assert not part["close"].isna().any(), (start, end)
            pd.testing.assert_series_equal(part["close"], whole.loc[part.index, "close"])

    def test_difference_method_segments(self, tmp_path):
        df = _full_session_1m("2026-09-10", "2026-09-18", ["2026-09-15 20:00"])
        db = _db(tmp_path, df, method="difference")
        diff = read_rolls(db._store, "ES", source=SOURCE)["diff_factor"].iloc[0]
        raw = db.get("ES", market="futures", timeframe="1m", session="full",
                     adjusted=False, sync=False)["close"]
        adj = db.get("ES", market="futures", timeframe="1m", session="full", sync=False)["close"]
        before = adj.loc[:"2026-09-15 19:59"]
        assert np.allclose(before, raw.loc[before.index] + diff)
        after = adj.loc["2026-09-15 20:00":]
        assert np.allclose(after, raw.loc[after.index])
        assert adj.loc["2026-09-15 20:00"] - adj.loc["2026-09-15 19:59"] == pytest.approx(0.0, abs=0.01)

    def test_old_rolls_file_without_switch_times_fails_loudly(self, tmp_path):
        df = _full_session_1m("2026-09-10", "2026-09-18", ["2026-09-15 20:00"])
        db = _db(tmp_path, df)
        path = db._store._source_dir(SOURCE) / "rolls" / "ES.parquet"
        pd.read_parquet(path).drop(columns=["transition_time"]).to_parquet(path, index=False)
        with pytest.raises(ValueError, match="rebuild_futures"):
            db.get("ES", market="futures", timeframe="1m", sync=False)


# ── Aggregation, end bound, helpers ──────────────────────────────────

class TestAggregationAndBounds:
    def test_full_session_4h_bars_group_by_trade_date(self, tmp_path):
        """Sunday's 18:00 bars and the overnight are not cut at ET midnight."""
        df = _full_session_1m("2026-09-09", "2026-09-17", [])
        db = _db(tmp_path, df)
        bars = db.get("ES", market="futures", timeframe="4h", session="full",
                      adjusted=False, sync=False)
        assert set(bars.index.hour) <= {16, 18, 20, 0, 4, 8, 12}
        evening = bars[bars.index.hour == 20]
        assert (evening["volume"] == 240).all()
        assert pd.Timestamp("2026-09-13 20:00") in evening.index
        # Bar edges do not depend on where the read starts.
        later = db.get("ES", market="futures", timeframe="4h", session="full",
                       start="2026-09-13", adjusted=False, sync=False)
        pd.testing.assert_frame_equal(later, bars.loc[later.index[0]:])
        # Default RTH bars still start at the RTH open.
        rth = db.get("ES", market="futures", timeframe="1h", adjusted=False, sync=False)
        assert rth.index[0] == pd.Timestamp("2026-09-09 09:30")

    def test_full_session_bars_stay_on_the_clock_for_half_hour_closes(self, tmp_path):
        """CL's RTH close is 14:30; full-session 1h and 30m bars still start on the clock."""
        df = _full_session_1m("2026-09-09", "2026-09-17", [])
        db = FlexData(str(tmp_path))
        db._store.upsert_symbol(SOURCE, "CL", df, "1m", False)
        rebuild_futures(db._store, "CL", source=SOURCE)
        for tf, minutes in [("1h", {0}), ("30m", {0, 30})]:
            bars = db.get("CL", market="futures", timeframe=tf, session="full",
                          adjusted=False, sync=False)
            assert set(bars.index.minute) == minutes, tf

    def test_daily_timestamp_end_is_exclusive_like_equities(self, tmp_path):
        df = _full_session_1m("2026-09-09", "2026-09-17", [])
        db = _db(tmp_path, df)
        stamp = db.get("ES", market="futures", end="2026-09-15 00:00", sync=False)
        assert stamp.index[-1] == pd.Timestamp("2026-09-14")
        date_only = db.get("ES", market="futures", end="2026-09-15", sync=False)
        assert date_only.index[-1] == pd.Timestamp("2026-09-15")

    def test_trade_date_steps_over_holiday_to_next_session(self):
        et = pd.DatetimeIndex([pd.Timestamp("2026-11-25 18:30"), pd.Timestamp("2026-11-25 10:00")])
        sessions = pd.DatetimeIndex(["2026-11-24", "2026-11-25", "2026-11-27"])
        out = et_to_trade_date(et, "ES", sessions=sessions)
        assert list(out) == [pd.Timestamp("2026-11-27"), pd.Timestamp("2026-11-25")]

    def test_us_equity_trading_day_reads_aware_input_in_new_york(self):
        thanksgiving_evening = pd.Timestamp("2026-11-26 20:00", tz=ET).tz_convert("UTC")
        assert is_us_equity_trading_day(thanksgiving_evening) is False

    def test_difference_backadjust_removes_roll_gap(self):
        dates = pd.bdate_range("2024-01-02", periods=6)
        daily = pd.DataFrame({"date": dates, "open": 100.0, "high": 100.0, "low": 100.0,
                              "close": [100.0, 100.0, 100.0, 110.0, 110.0, 110.0]})
        rolls = pd.DataFrame([{"roll_date": dates[3], "prev_close": 100.0, "next_open": 110.0,
                               "ratio_factor": 1.1, "diff_factor": 10.0}])
        adj = difference_backadjust(daily, rolls)
        assert (adj["close"] == 110.0).all()
