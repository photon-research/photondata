"""Stored daily bars that Alpaca corrected later (2026-12-22)."""
import logging
from unittest.mock import patch

import pandas as pd
import pytest

from photondata.connectors.alpaca import AlpacaConnector
from photondata.core import FlexData
from tests.test_refresh_adjusted import _freeze_et

DAYS = pd.DatetimeIndex(["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"])
PRICES = ["open", "high", "low", "close"]


def bars(symbol, factor=1.0):
    return pd.DataFrame({"time": DAYS, "symbol": symbol, "open": 100.0 * factor, "high": 110.0 * factor,
                         "low": 90.0 * factor, "close": 105.0 * factor, "volume": 1000.0})


class Alpaca(AlpacaConnector):
    fetch_ticker_actions = None

    def __init__(self, raw, adjusted):
        self.raw, self.adjusted, self.raw_requests = raw, adjusted, []

    def download_bars_multi(self, symbols, timeframe, start, end, adjusted):
        if not adjusted:
            self.raw_requests.append((start, end))
        frames = [f for s, f in (self.adjusted if adjusted else self.raw).items() if s in symbols]
        out = pd.concat(frames, ignore_index=True)
        return out[(out["time"] >= start) & (out["time"] <= end)]

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        return self.download_bars_multi([symbol], timeframe, start, end, adjusted)


@pytest.fixture
def store(tmp_path):
    """refresh(...) after ``names`` are stored right; the caller spoils stored or served bars first."""
    class Case:
        def __init__(self):
            self.db = FlexData(str(tmp_path))
            self.raw, self.adjusted = {}, {}

        def add(self, symbol, factor=1.0):
            self.raw[symbol], self.adjusted[symbol] = bars(symbol), bars(symbol, factor)
            for adjusted, frame in ((False, self.raw[symbol]), (True, self.adjusted[symbol])):
                self.db._store.write_symbol("alpaca", symbol, frame, "1d", adjusted)

        def set(self, symbol, day, adjusted, **values):
            path = self.db._store._symbol_path("alpaca", "1d", adjusted, symbol)
            frame = pd.read_parquet(path)
            for field, value in values.items():
                frame.loc[frame["time"] == day, field] = value
            self.db._store.write_symbol("alpaca", symbol, frame, "1d", adjusted)

        def get(self, symbol, adjusted):
            return pd.read_parquet(self.db._store._symbol_path("alpaca", "1d", adjusted, symbol)).set_index("time")

        def refresh(self, **kw):
            self.db._store.write_state("alpaca", self.db._store.rebuild_state("alpaca"))
            self.connector = Alpaca(self.raw, self.adjusted)
            with patch.object(pd.Timestamp, "now", _freeze_et(8, "2026-12-22")), \
                    patch.object(self.db, "_get_connector", lambda source: self.connector):
                return self.db.refresh_adjusted("alpaca", **kw)["alpaca"]
    return Case()


def test_corrected_low_is_rewritten_in_both_lanes(store, caplog):
    store.add("MU", factor=0.5)
    store.add("OK")
    store.set("MU", "2026-12-21", False, low=70.0)
    store.set("MU", "2026-12-21", True, low=35.0)
    with caplog.at_level(logging.INFO, logger="flexdata"):
        result = store.refresh()
    assert result["recent_bars"] == {"checked": 2, "rewritten": {"MU": "2026-12-21 low 70 -> 90"}}
    pd.testing.assert_frame_equal(store.get("MU", False), bars("MU").set_index("time"), check_dtype=False)
    pd.testing.assert_frame_equal(store.get("MU", True), bars("MU", 0.5).set_index("time"), check_dtype=False)
    assert "MU 2026-12-21 low 70 -> 90" in caplog.text
    assert store.connector.raw_requests == [("2026-12-17", "2026-12-21")]
    assert "recent_bars" not in store.refresh() and store.connector.raw_requests == []   # once a day


def test_an_adjusted_bar_that_is_already_right_stays(store):
    store.add("MU", factor=0.5)
    store.set("MU", "2026-12-18", False, low=70.0, close=80.0)
    before = store.get("MU", True)
    store.refresh()
    pd.testing.assert_frame_equal(store.get("MU", True), before)
    assert store.get("MU", False).loc["2026-12-18", PRICES].tolist() == [100.0, 110.0, 90.0, 105.0]


def test_volume_and_older_sessions_do_not_trigger(store):
    store.add("MU")
    store.set("MU", "2026-12-21", False, volume=900.0)
    store.set("MU", "2026-12-16", False, low=70.0)
    assert store.refresh()["recent_bars"]["rewritten"] == {}
    got = store.get("MU", False)
    assert got.loc["2026-12-21", "volume"] == 900.0 and got.loc["2026-12-16", "low"] == 70.0


def test_many_changed_names_rewrite_nothing(store, caplog):
    for i in range(6):
        store.add(f"N{i}")
        store.set(f"N{i}", "2026-12-21", False, low=70.0)
    result = store.refresh()
    assert result["recent_bars"] == {"checked": 6, "rewritten": {}, "stopped": "6 of 6 names changed by over 0.1%"}
    assert all(store.get(f"N{i}", False).loc["2026-12-21", "low"] == 70.0 for i in range(6))
    assert "no stored bar is rewritten" in caplog.text


def test_many_cent_corrections_are_written(store):
    for i in range(6):
        store.add(f"N{i}")
        store.set(f"N{i}", "2026-12-21", False, close=105.01)
        store.set(f"N{i}", "2026-12-21", True, close=105.01)
    assert len(store.refresh()["recent_bars"]["rewritten"]) == 6
    assert all(store.get(f"N{i}", lane).loc["2026-12-21", "close"] == 105.0 for i in range(6) for lane in (True, False))


def test_bars_before_a_ticker_change_are_left_alone(store):
    store.add("SUPN")
    store.set("SUPN", "2026-12-17", False, low=70.0)
    store.set("SUPN", "2026-12-21", False, low=70.0)
    store.db._store.write_rename_map("alpaca", {"SUPN": [
        {"ticker": "INDV", "start": None, "end": "2026-12-17"}, {"ticker": "SUPN", "start": "2026-12-18", "end": None}]})
    assert list(store.refresh()["recent_bars"]["rewritten"].values()) == ["2026-12-21 low 70 -> 90"]
    assert store.get("SUPN", False).loc["2026-12-17", "low"] == 70.0


def test_a_refresh_of_named_symbols_and_a_failed_request(store):
    store.add("MU")
    assert "recent_bars" not in store.refresh(symbols=["MU"])
    with patch("photondata._recent_bars.reask", side_effect=ConnectionError("down")):
        result = store.refresh(force=True)
    assert result["status"] == "ok" and "down" in result["recent_bars"]["stopped"]
