"""download() never removes stored bars: no truncation, no gaps, one adjustment basis."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from photondata.connectors.base import BaseConnector
from photondata.core import FlexData, _bound_to_utc_naive, _is_date_only_bound
from photondata.storage import ParquetStore

HISTORY = pd.bdate_range("2010-01-04", "2026-10-02")


def _bars(symbol, times, version=0.0):
    close = np.arange(len(times), dtype=float) + 100 + version
    return pd.DataFrame({"time": times, "symbol": symbol, "open": close, "high": close + 1,
                         "low": close - 1, "close": close, "volume": 1e6})


class _Provider(BaseConnector):
    """Serves bars inside the requested window; ``first`` limits how far back history goes."""

    def __init__(self, first="2010-01-04", version=0.0):
        self.first, self.version, self.calls = pd.Timestamp(first), version, []

    def _times(self, timeframe, start, end):
        if timeframe == "1d":   # midnight bars; date-only end inclusive, timestamp end exclusive
            lo, hi = (pd.Timestamp(x).tz_localize(None) if pd.Timestamp(x).tzinfo else pd.Timestamp(x)
                      for x in (start, end))
            days = HISTORY[HISTORY >= max(lo, self.first)]
            return days[days <= hi] if _is_date_only_bound(end) else days[days < hi]
        # Intraday: a bar every 30 minutes, 13:30-19:30 UTC; bounds follow FlexData's public rules.
        lo = _bound_to_utc_naive(start, local_tz="US/Eastern", is_end=False)
        hi = _bound_to_utc_naive(end, local_tz="US/Eastern", is_end=True)
        days = HISTORY[(HISTORY >= max(lo.normalize(), self.first)) & (HISTORY <= hi.normalize())]
        times = pd.DatetimeIndex([d + pd.Timedelta(minutes=810 + 30 * k) for d in days for k in range(13)])
        return times[(times >= lo) & (times <= hi)]

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.calls.append((symbol, str(start)[:10], str(end)[:10], adjusted))
        return _bars(symbol, self._times(timeframe, start, end), self.version)

    def download_bars_multi(self, symbols, timeframe, start, end, adjusted, **kw):
        self.calls.append(("*", str(start)[:10], str(end)[:10], adjusted))
        return pd.concat([_bars(s, self._times(timeframe, start, end), self.version) for s in symbols],
                         ignore_index=True)

    def list_symbols(self, market="stocks", type="CS"):
        return []


@pytest.fixture
def db(tmp_path):
    return FlexData(str(tmp_path), show_progress=False)


def _download(db, provider, symbols, **kw):
    with patch("photondata.core.get_connector", return_value=provider):
        return db.download(symbols, **kw)


def _span(db, source, symbol, timeframe="1d", adjusted=True):
    t = pd.to_datetime(db._store.read_symbol(source, symbol, timeframe, adjusted).index)
    return str(t.min().date()), str(t.max().date()), len(t)


def _no_gaps(db, source, symbol, timeframe="1d", adjusted=True):
    t = pd.to_datetime(db._store.read_symbol(source, symbol, timeframe, adjusted).index)
    if timeframe != "1d":
        expected = _Provider()._times(timeframe, str(t.min()) + "+00:00", str(t.max() + pd.Timedelta(seconds=1)) + "+00:00")
        return t.equals(expected)
    t = t.normalize().unique()
    expected = HISTORY[(HISTORY >= t.min()) & (HISTORY <= t.max())]
    return len(t) == len(expected)


@pytest.mark.parametrize("adjusted", [True, False])
def test_old_closed_window_keeps_newer_history_without_a_gap(db, adjusted):
    _download(db, _Provider(), ["SPY"], source="polygon", start="2018-01-01")
    _download(db, _Provider(), ["SPY"], source="polygon", start="2015-01-01", end="2016-12-31")

    assert _span(db, "polygon", "SPY", adjusted=adjusted)[:2] == ("2015-01-01", "2026-10-02")
    assert _no_gaps(db, "polygon", "SPY", adjusted=adjusted)
    entry = db._store.read_state("polygon")["SPY"]["1d"]["adjusted" if adjusted else "raw"]
    assert entry["start"].startswith("2015-01-01") and entry["end"].startswith("2026-10-02")
    assert entry["download_start"] == "2015-01-01"


def test_later_start_keeps_older_history_on_one_adjustment_basis(db):
    _download(db, _Provider(version=0.0), ["SPY"], source="polygon", start="2015-01-01")
    provider = _Provider(version=0.5)   # e.g. a split since: every adjusted price is different now
    _download(db, provider, ["SPY"], source="polygon", start="2024-01-01")

    stored = db._store.read_symbol("polygon", "SPY", "1d", True)
    assert str(stored.index.min().date()) == "2015-01-01"
    assert set(stored["close"] - np.floor(stored["close"])) == {0.5}   # the old rows were re-fetched too
    assert {(start, adjusted) for _, start, _, adjusted in provider.calls} == {("2015-01-01", True), ("2015-01-01", False)}


def test_bars_the_provider_no_longer_serves_are_kept(db):
    _download(db, _Provider(), ["SPY"], source="polygon", start="2015-01-01")
    _download(db, _Provider(first="2020-07-27"), ["SPY"], source="polygon", start="2015-01-01")

    assert _span(db, "polygon", "SPY")[:2] == ("2015-01-01", "2026-10-02")
    assert _no_gaps(db, "polygon", "SPY")
    assert db._store.read_state("polygon")["SPY"]["1d"]["adjusted"]["download_start"] == "2015-01-01"


def test_first_download_requests_exactly_the_window(db):
    provider = _Provider()
    _download(db, provider, ["SPY"], source="polygon", start="2018-01-01", end="2019-12-31")
    assert set(provider.calls) == {("SPY", "2018-01-01", "2019-12-31", True), ("SPY", "2018-01-01", "2019-12-31", False)}
    assert _span(db, "polygon", "SPY")[:2] == ("2018-01-01", "2019-12-31")


def test_intraday_window_before_stored_data_is_stretched_only_to_meet_it(db):
    _download(db, _Provider(), ["AAPL"], source="polygon", timeframe="5m", start="2024-01-02")
    provider = _Provider()
    _download(db, provider, ["AAPL"], source="polygon", timeframe="5m", start="2023-06-01", end="2023-06-30")

    assert provider.calls == [("AAPL", "2023-06-01", "2024-01-02", False)]
    assert _span(db, "polygon", "AAPL", "5m", False)[:2] == ("2023-06-01", "2026-10-02")
    assert _no_gaps(db, "polygon", "AAPL", "5m", False)


def test_alpaca_bulk_download_keeps_history(db):
    symbols = [f"S{i:02d}" for i in range(25)]
    _download(db, _Provider(), symbols, source="alpaca", start="2018-01-01")
    provider = _Provider()
    _download(db, provider, symbols, source="alpaca", start="2015-01-01", end="2016-12-31")

    assert ("*", "2015-01-01", "2026-10-02", True) in provider.calls
    for symbol in (symbols[0], symbols[-1]):
        for adjusted in (True, False):
            assert _span(db, "alpaca", symbol, adjusted=adjusted)[:2] == ("2015-01-01", "2026-10-02")
            assert _no_gaps(db, "alpaca", symbol, adjusted=adjusted)


def test_replace_span_overwrites_inside_and_keeps_outside(tmp_path):
    store = ParquetStore(tmp_path)
    store.write_symbol("src", "X", _bars("X", HISTORY[:10]), "1d", True)
    start, end = store.replace_span("src", "X", _bars("X", HISTORY[3:6], version=0.5), "1d", True)

    stored = store.read_symbol("src", "X", "1d", True)
    assert (start, end) == (HISTORY[0], HISTORY[9])
    assert len(stored) == 10
    assert list(stored["close"] % 1) == [0, 0, 0, 0.5, 0.5, 0.5, 0, 0, 0, 0]


def test_databento_narrow_download_preserves_existing_history(db, monkeypatch):
    from photondata.connectors.databento import DatabentoConnector
    connector = DatabentoConnector(api_key="test")
    monkeypatch.setattr(connector, "download_equities_bars", lambda symbols, start, end, **kw:
                        _bars(symbols[0], pd.date_range(f"{start} 14:30", periods=2, freq="min")))
    monkeypatch.setattr(db, "_get_connector", lambda *a: connector)
    for day in ["2024-03-04", "2024-01-03"]:
        db.download("AAPL", source="databento", market="equities", timeframe="1m", start=day, end=day)
    assert db._store.get_symbol_time_bounds("databento/equities", "AAPL", "1m", False)[1] == pd.Timestamp("2024-03-04 14:31")


def test_timezone_aware_bounds_are_accepted(db):
    _download(db, _Provider(), ["SPY"], source="polygon", start="2018-01-01")
    start = pd.Timestamp("2015-01-02 09:30", tz="US/Eastern")
    end = pd.Timestamp("2016-12-30 16:00", tz="US/Eastern")
    _download(db, _Provider(), ["SPY"], source="polygon", start=start, end=end)
    assert _span(db, "polygon", "SPY")[:2] == ("2015-01-05", "2026-10-02")   # 09:30 is after the 2015-01-02 bar


def test_same_day_intraday_windows_join_without_a_gap(db):
    _download(db, _Provider(), ["AAPL"], source="polygon", timeframe="5m",
              start="2024-06-03 09:30:00", end="2024-06-03 10:30:00")
    _download(db, _Provider(), ["AAPL"], source="polygon", timeframe="5m",
              start="2024-06-03 11:30:00", end="2024-06-03 12:30:00")
    stored = pd.to_datetime(db._store.read_symbol("polygon", "AAPL", "5m", False).index)
    assert list(stored.strftime("%H:%M")) == ["13:30", "14:00", "14:30", "15:00", "15:30", "16:00"]


def test_daily_timestamp_end_on_the_last_stored_day_refreshes_that_day(db):
    _download(db, _Provider(version=0.0), ["SPY"], source="polygon", start="2024-06-03", end="2024-06-07")
    _download(db, _Provider(version=0.5), ["SPY"], source="polygon",
              start="2024-06-03", end=pd.Timestamp("2024-06-07"))   # a timestamp end excludes June 7 itself
    stored = db._store.read_symbol("polygon", "SPY", "1d", True)
    assert len(stored) == 5 and set(stored["close"] % 1) == {0.5}


def test_databento_narrow_daily_download_keeps_one_adjustment_basis(db, monkeypatch):
    # A later narrow download serves a new adjusted basis (as after a split); older stored bars must follow it.
    from photondata.connectors.databento import DatabentoConnector
    providers = {"polygon": _Provider(version=0.0)}
    monkeypatch.setattr(db, "_get_connector",
                        lambda name, *a: providers.get(name) or DatabentoConnector(api_key="test"))
    db.download("AAPL", source="databento", market="equities", timeframe="1d", start="2024-06-03", end="2024-06-14",
                source_opts={"adjustment_source": "polygon"})
    providers["polygon"] = _Provider(version=0.5)
    db.download("AAPL", source="databento", market="equities", timeframe="1d", start="2024-06-13", end="2024-06-14",
                source_opts={"adjustment_source": "polygon"})
    adjusted = db._store.read_symbol("databento/equities", "AAPL", "1d", True)
    assert len(adjusted) == 10 and set(adjusted["close"] % 1) == {0.5}
    raw = db._store.read_symbol("databento/equities", "AAPL", "1d", False)
    assert len(raw) == 10
