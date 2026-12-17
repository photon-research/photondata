"""A daily sync during the US session must not store the forming bar of that day."""
from unittest.mock import patch

import pandas as pd
import pytest

from photondata.connectors.base import BaseConnector
from photondata.connectors.polygon import PolygonConnector
from photondata.core import FlexData
from photondata.sessions import _get_xnys_calendar, last_closed_us_equity_session

TODAY = pd.Timestamp("2026-10-01")          # Thursday, regular 16:00 close
IN_SESSION = pd.Timestamp("2026-10-01 12:00", tz="US/Eastern")
AFTER_CLOSE = pd.Timestamp("2026-10-01 16:05", tz="US/Eastern")
PARTIAL_VOLUME, FINAL_VOLUME = 1_000.0, 50_000.0


def _bars(symbol, start, today, *, final):
    """Daily bars from ``start`` through ``today``; today's bar is partial unless ``final``."""
    days = pd.bdate_range(start, today)
    volume = [FINAL_VOLUME] * (len(days) - 1) + [FINAL_VOLUME if final else PARTIAL_VOLUME]
    return pd.DataFrame({"time": days, "symbol": symbol, "open": 10.0, "high": 11.0,
                         "low": 9.0, "close": 10.5, "volume": volume})


def _clock(now):
    return patch("photondata.core.pd.Timestamp.now", return_value=now)


class FakeDailyConnector(BaseConnector):
    """Returns bars up to the frozen 'today', ignoring the requested end like a live vendor."""

    def __init__(self, today=TODAY):
        self.today = today
        self.final = False
        self.calls = []

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.calls.append((symbol, start, end, adjusted))
        return _bars(symbol, start, self.today, final=self.final)

    def list_symbols(self, **kwargs):
        return []


class FakeGroupedPolygon(PolygonConnector):
    def __init__(self):
        self.final = False
        self.grouped_calls = []

    def grouped_daily(self, date, *, adjusted=True):
        self.grouped_calls.append(date)
        syms = [f"S{i}" for i in range(25)]
        rows = [_bars(s, date, date, final=self.final) for s in syms]
        return pd.concat(rows, ignore_index=True)

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        return _bars(symbol, start, pd.Timestamp("2026-09-30"), final=True)


@pytest.fixture
def db(tmp_path):
    _get_xnys_calendar()   # build before pandas' Timestamp.now is patched
    return FlexData(str(tmp_path), show_progress=False)


def _stored(db, source, sym, adjusted):
    return db._store.read_symbol(source, sym, "1d", adjusted)


def _state_end(db, source, sym, lane):
    return pd.Timestamp(db._store.read_state(source)[sym]["1d"][lane]["end"]).normalize()


@pytest.mark.parametrize("now, last_closed", [
    ("2026-10-01 09:00", "2026-09-30"),     # before the open
    ("2026-10-01 15:59", "2026-09-30"),     # during the session
    ("2026-10-01 16:00", "2026-10-01"),     # at the close
    ("2025-11-28 12:59", "2025-11-26"),     # early-close day (13:00), Thanksgiving before it
    ("2025-11-28 13:00", "2025-11-28"),
    ("2026-10-04 12:00", "2026-10-02"),     # Sunday
])
def test_last_closed_session(now, last_closed):
    assert last_closed_us_equity_session(pd.Timestamp(now)) == pd.Timestamp(last_closed)


@pytest.mark.parametrize("now, today_stored", [(IN_SESSION, False), (AFTER_CLOSE, True)])
def test_download_stores_today_only_after_close(db, now, today_stored):
    connector = FakeDailyConnector()
    connector.final = today_stored
    with patch("photondata.core.get_connector", return_value=connector), _clock(now):
        result = db.download("AAPL", start="2026-09-28", source="polygon", detailed=True)
    assert result["failed"] == 0
    expected_last = TODAY if today_stored else pd.Timestamp("2026-09-30")
    for adjusted, lane in ((True, "adjusted"), (False, "raw")):
        assert _stored(db, "polygon", "AAPL", adjusted).index.max() == expected_last
        assert _state_end(db, "polygon", "AAPL", lane) == expected_last


def test_next_update_after_close_refetches_dropped_day(db):
    connector = FakeDailyConnector()
    with patch("photondata.core.get_connector", return_value=connector), _clock(IN_SESSION):
        db.download("AAPL", start="2026-09-28", source="polygon")
        db.update("AAPL", timeframe="1d", source="polygon")
    assert _stored(db, "polygon", "AAPL", False).index.max() == pd.Timestamp("2026-09-30")

    connector.final = True
    connector.calls.clear()
    with patch("photondata.core.get_connector", return_value=connector), _clock(AFTER_CLOSE):
        result = db.update("AAPL", timeframe="1d", source="polygon", detailed=True)
    assert result["failed"] == 0
    assert all(pd.Timestamp(start) <= TODAY for _, start, _, _ in connector.calls)
    for adjusted in (True, False):
        bars = _stored(db, "polygon", "AAPL", adjusted)
        assert bars.index.max() == TODAY
        assert bars.loc[TODAY, "volume"] == FINAL_VOLUME


def test_grouped_update_skips_forming_day_then_fetches_it(db):
    syms = [f"S{i}" for i in range(25)]
    connector = FakeGroupedPolygon()
    with patch("photondata.core.get_connector", return_value=connector), _clock(IN_SESSION):
        db.download(syms, start="2026-09-28", source="polygon")
        result = db.update(syms, timeframe="1d", source="polygon", detailed=True)
    assert result["failed"] == 0
    assert _state_end(db, "polygon", "S0", "adjusted") == pd.Timestamp("2026-09-30")
    assert _stored(db, "polygon", "S0", True).index.max() == pd.Timestamp("2026-09-30")

    connector.final = True
    connector.grouped_calls.clear()
    with patch("photondata.core.get_connector", return_value=connector), _clock(AFTER_CLOSE):
        result = db.update(syms, timeframe="1d", source="polygon", detailed=True)
    assert result["failed"] == 0
    assert "2026-10-01" in connector.grouped_calls
    bars = _stored(db, "polygon", "S0", True)
    assert bars.loc[TODAY, "volume"] == FINAL_VOLUME
    assert _state_end(db, "polygon", "S0", "adjusted") == TODAY


def test_get_during_session_does_not_resync_for_forming_day(db, monkeypatch):
    connector = FakeDailyConnector()
    with patch("photondata.core.get_connector", return_value=connector), _clock(IN_SESSION):
        db.download("AAPL", start="2026-09-28", source="polygon")
    calls = []
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    monkeypatch.setattr(db, "_adj_refresh_needed", lambda *a: False)
    monkeypatch.setattr(db, "update", lambda syms, **kw: calls.append(syms) or {})
    for end in ("2026-10-01", None):
        with _clock(IN_SESSION):
            db._ensure_data(["AAPL"], start=None, end=end, timeframe="1d",
                            source="polygon", market=None, force=False)
    assert calls == []
    with _clock(AFTER_CLOSE):
        db._ensure_data(["AAPL"], start=None, end="2026-10-01", timeframe="1d",
                        source="polygon", market=None, force=False)
    assert calls == [["AAPL"]]


def test_realtime_read_returns_forming_bar_without_storing_it(db, monkeypatch):
    connector = FakeDailyConnector()
    with patch("photondata.core.get_connector", return_value=connector), _clock(IN_SESSION):
        db.download("AAPL", start="2026-09-28", source="alpaca")
    snapshot = _bars("AAPL", TODAY, TODAY, final=False)
    monkeypatch.setattr(db, "_ensure_data", lambda *a, **kw: None)
    monkeypatch.setattr(db, "_should_fetch_realtime", lambda end: True)
    monkeypatch.setattr(db, "_fetch_realtime_candle", lambda *a, **kw: snapshot)
    with _clock(IN_SESSION):
        out = db.get("AAPL", source="alpaca", adjusted=False, realtime=True)
    assert out.index.max() == TODAY
    assert out.loc[TODAY, "volume"] == PARTIAL_VOLUME
    assert _stored(db, "alpaca", "AAPL", False).index.max() == pd.Timestamp("2026-09-30")


def test_require_read_before_open_with_calendar_that_rejects_dates(db, monkeypatch):
    """A live read on Monday before the open, on exchange-calendars 4.11 under pandas 3.

    That pinned version rejects every date passed to a calendar method as out of
    bounds (and its error message then fails to render), so the freshness check
    must use the calendar's precomputed closes only.
    """
    connector = FakeDailyConnector(today=pd.Timestamp("2026-10-01"))
    connector.final = True
    with patch("photondata.core.get_connector", return_value=connector), \
            _clock(pd.Timestamp("2026-10-01 17:00", tz="US/Eastern")):
        db.download(["SPY", "AAPL"], start="2026-09-28", source="alpaca")
    monkeypatch.setattr(_get_xnys_calendar(), "_date_oob", lambda date: True)
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    monkeypatch.setattr(db, "_adj_refresh_needed", lambda *a: False)
    connector.today = pd.Timestamp("2026-10-02")
    with patch("photondata.core.get_connector", return_value=connector), \
            _clock(pd.Timestamp("2026-10-05 01:49", tz="US/Eastern")):
        out = db.get(["SPY", "AAPL"], source="alpaca", market="stocks", start="2026-09-28",
                     end="2026-10-02", timeframe="1d", adjusted=True, sync="require")
    assert not out.attrs["flexdata_sync_outcome"]["failed_symbols"]
    last = out.reset_index().groupby("symbol")["time"].max()
    assert (last == pd.Timestamp("2026-10-02")).all()
