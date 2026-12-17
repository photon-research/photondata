"""Alpaca is the default price source for US equities/ETFs; stale daily data fails loudly.

Each test says RED (fails before the change) or TWIN (passes before and after).
No network: connectors are fakes, stores live in tmp dirs, the clock is frozen.
"""
from unittest.mock import patch

import pandas as pd
import pytest

import photondata
from photondata.connectors.base import BaseConnector
from photondata.core import FlexData
from photondata.sessions import _get_xnys_calendar


class FakeConnector(BaseConnector):
    """Daily bars from ``start`` through ``last`` with a fixed close; no API key, so get() never syncs."""

    def __init__(self, provider, close=1.0, last="2026-11-25"):
        self.provider = provider
        self.close = close
        self.last = pd.Timestamp(last)

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        days = [d for d in pd.bdate_range(start, self.last)
                if d.date() in _get_xnys_calendar().sessions.date]
        return pd.DataFrame({"time": days, "symbol": symbol, "open": self.close,
                             "high": self.close, "low": self.close, "close": self.close,
                             "volume": 1000.0})

    def list_symbols(self, **kwargs):
        return []


def _clock(now):
    return patch("photondata.core.pd.Timestamp.now", return_value=pd.Timestamp(now, tz="US/Eastern"))


def _seed(db, source, symbol, *, close, last, start="2026-06-01"):
    conn = FakeConnector(source, close=close, last=last)
    # Seed after the last bar's close so the bar counts as final.
    with patch("photondata.core.get_connector", return_value=conn), \
            _clock(pd.Timestamp(last) + pd.Timedelta(hours=20)):
        res = db.download(symbol, start=start, source=source, detailed=True)
    assert res["failed"] == 0, res


@pytest.fixture
def db(tmp_path):
    _get_xnys_calendar()   # build before pandas' Timestamp.now is patched
    return FlexData(str(tmp_path), show_progress=False)


def _get(db, symbols, now, **kw):
    kw.setdefault("realtime", False)
    conns = {}

    def _fake_get_connector(provider, **opts):
        return conns.setdefault(provider, FakeConnector(provider))

    with patch("photondata.core.get_connector", side_effect=_fake_get_connector), _clock(now):
        return db.get(symbols, **kw)


# ── default source ───────────────────────────────────────────────────────────

NOW = "2026-12-02 12:00"   # Wednesday in session: last closed 12-01, previous 11-30


def test_default_get_reads_alpaca_store(db):
    """RED: a plain US equity get() with no source reads the alpaca store."""
    _seed(db, "alpaca", "SPY", close=1.0, last="2026-12-01")
    _seed(db, "polygon", "SPY", close=2.0, last="2026-12-01")
    df = _get(db, "SPY", NOW)
    assert df["close"].iloc[-1] == 1.0


def test_default_update_uses_alpaca_connector(db):
    """RED: update() with no source fetches from the alpaca connector."""
    _seed(db, "alpaca", "SPY", close=1.0, last="2026-11-25")
    _seed(db, "polygon", "SPY", close=2.0, last="2026-11-25")
    used = []

    def _fake_get_connector(provider, **opts):
        used.append(provider)
        return FakeConnector(provider, last="2026-12-01")

    with patch("photondata.core.get_connector", side_effect=_fake_get_connector), _clock(NOW):
        db.update("SPY", timeframe="1d")
    assert used and set(used) == {"alpaca"}, used


def test_default_audit_quality_uses_alpaca_store(db):
    """RED: audit_quality() with no source audits the alpaca store."""
    _seed(db, "alpaca", "SPY", close=1.0, last="2026-12-01")
    _seed(db, "polygon", "SPY", close=2.0, last="2026-12-01")
    with _clock(NOW):
        out = db.audit_quality("SPY")
    assert out.attrs["manifest"]["source"] == "alpaca"


def test_explicit_polygon_still_polygon(db):
    """TWIN: an explicit source='polygon' is honored exactly."""
    _seed(db, "alpaca", "SPY", close=1.0, last="2026-12-01")
    _seed(db, "polygon", "SPY", close=2.0, last="2026-12-01")
    df = _get(db, "SPY", NOW, source="polygon")
    assert df["close"].iloc[-1] == 2.0


def test_explicit_polygon_update_still_polygon(db):
    """TWIN: update(source='polygon') fetches from polygon."""
    _seed(db, "polygon", "SPY", close=2.0, last="2026-11-25")
    used = []

    def _fake_get_connector(provider, **opts):
        used.append(provider)
        return FakeConnector(provider, last="2026-12-01")

    with patch("photondata.core.get_connector", side_effect=_fake_get_connector), _clock(NOW):
        db.update("SPY", timeframe="1d", source="polygon")
    assert used and set(used) == {"polygon"}, used


@pytest.mark.parametrize("symbol", ["VIX", "I:VIX"])
def test_index_symbol_default_stays_polygon(db, symbol):
    """TWIN: an index symbol with no source reads the polygon store."""
    _seed(db, "alpaca", symbol, close=1.0, last="2026-12-01")
    _seed(db, "polygon", symbol, close=3.0, last="2026-12-01")
    df = _get(db, symbol, NOW)
    assert df["close"].iloc[-1] == 3.0


def test_index_update_default_stays_polygon(db):
    """TWIN: update() of an index symbol with no source fetches from polygon."""
    _seed(db, "polygon", "VIX", close=3.0, last="2026-11-25")
    used = []

    def _fake_get_connector(provider, **opts):
        used.append(provider)
        return FakeConnector(provider, last="2026-12-01")

    with patch("photondata.core.get_connector", side_effect=_fake_get_connector), _clock(NOW):
        db.update("VIX", timeframe="1d")
    assert used and set(used) == {"polygon"}, used


def _outcome(fn):
    try:
        df = fn()
    except Exception as exc:  # compare the failure, not the traceback
        return ("raised", type(exc).__name__)
    return ("ok", len(df), list(df.columns))


@pytest.mark.parametrize("symbols", ["SKEW", ["VIX", "VVIX", "VIX3M"]])
def test_index_with_no_data_behaves_as_today(db, symbols):
    """TWIN: an index symbol with no stored bars gives the same result as an explicit polygon read."""
    default = _outcome(lambda: _get(db, symbols, NOW))
    explicit = _outcome(lambda: _get(db, symbols, NOW, source="polygon"))
    assert default == explicit


def test_futures_routing_unchanged(db, monkeypatch):
    """TWIN: market='futures' still routes to databento/futures."""
    seen = {}

    def _fake_futures(symbols, **kw):
        seen["source"] = kw["source"]
        return pd.DataFrame()

    monkeypatch.setattr(db, "_get_futures", _fake_futures)
    _get(db, "ES", NOW, market="futures", sync=False)
    assert seen["source"] == "databento/futures"


@pytest.mark.parametrize("market, store", [("crypto", "binance/crypto"),
                                           ("crypto-spot", "binance-spot/crypto")])
def test_crypto_routing_unchanged(db, monkeypatch, market, store):
    """TWIN: crypto markets still route to the binance stores."""
    seen = []
    monkeypatch.setattr(db._store, "read_symbol",
                        lambda source, *a, **k: seen.append(source) or pd.DataFrame())
    _get(db, "BTCUSDT", NOW, market=market, sync=False)
    assert seen == [store]


def test_mixed_index_and_equity_default_stays_polygon(db):
    """TWIN: a default read mixing an index and an equity keeps today's polygon source."""
    _seed(db, "alpaca", ["SPY", "VIX"], close=1.0, last="2026-12-01")
    _seed(db, "polygon", ["SPY", "VIX"], close=2.0, last="2026-12-01")
    df = _get(db, ["SPY", "VIX"], NOW)
    assert set(df["close"]) == {2.0}




# ── stale-data alarm ─────────────────────────────────────────────────────────

def _stale_warnings(caplog):
    return [r for r in caplog.records if r.levelname == "WARNING" and "Stale daily data" in r.getMessage()]


@pytest.mark.parametrize("last", ["2026-11-25", "2026-11-27"])
def test_stale_default_warns_and_marks_attrs(db, caplog, last):
    """RED: by default a current daily read 2+ sessions behind logs one warning and lists the symbol in df.attrs."""
    _seed(db, "alpaca", "SPY", close=1.0, last=last)
    with caplog.at_level("WARNING", logger="flexdata"):
        df = _get(db, "SPY", NOW, source="alpaca")
    assert df.attrs.get("flexdata_stale") == [
        {"symbol": "SPY", "source": "alpaca", "last_bar": last, "expected": "2026-11-30"}]
    warnings = _stale_warnings(caplog)
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert "SPY" in msg and "alpaca" in msg and last in msg and "2026-11-30" in msg
    assert df.index.max() == pd.Timestamp(last)   # data is still served


def test_stale_multi_symbol_lists_only_the_stale_symbol(db, caplog):
    """RED: in a multi-symbol default read only the stale symbol is listed; all symbols are served."""
    _seed(db, "alpaca", "SPY", close=1.0, last="2026-12-01")
    _seed(db, "alpaca", "QQQ", close=1.0, last="2026-11-25")
    with caplog.at_level("WARNING", logger="flexdata"):
        df = _get(db, ["SPY", "QQQ"], NOW, source="alpaca")
    assert df.attrs.get("flexdata_stale") == [
        {"symbol": "QQQ", "source": "alpaca", "last_bar": "2026-11-25", "expected": "2026-11-30"}]
    assert len(_stale_warnings(caplog)) == 1
    assert set(df.index.get_level_values("symbol")) == {"SPY", "QQQ"}


def test_stale_raise_opt_in(db):
    """RED: stale='raise' raises photondata.StaleDataError (a RuntimeError) naming symbol, source and dates."""
    _seed(db, "alpaca", "SPY", close=1.0, last="2026-11-25")
    with pytest.raises(Exception) as info:
        _get(db, "SPY", NOW, source="alpaca", stale="raise")
    assert type(info.value).__name__ == "StaleDataError"
    from photondata import StaleDataError
    assert isinstance(info.value, StaleDataError) and isinstance(info.value, RuntimeError)
    msg = str(info.value)
    assert "SPY" in msg and "alpaca" in msg and "2026-11-25" in msg and "2026-11-30" in msg


@pytest.mark.parametrize("now, last, end", [
    ("2026-10-05 10:00", "2026-10-02", None),          # Monday: Friday is the last closed session
    ("2026-10-05 10:00", "2026-10-01", None),          # Monday, Friday's bar not in yet
    ("2026-11-27 09:00", "2026-11-24", None),          # day after Thanksgiving, before the open
    ("2026-11-30 10:00", "2026-11-25", None),          # Monday after the 11-27 half day, its bar not in yet
    ("2026-11-27 13:05", "2026-11-25", None),          # just after the 11-27 half day closed
    ("2026-11-27 13:05", "2026-11-27", None),          # half day bar already in
    ("2026-12-01 16:05", "2026-11-30", None),          # after the close, before today's bar exists
    ("2026-12-02 12:00", "2026-11-30", None),          # in session, yesterday's bar not in yet
    ("2026-12-02 12:00", "2026-09-30", "2026-09-30"),  # historical read with an explicit past end
    ("2026-12-02 12:00", "2026-11-25", "2026-11-27"),  # explicit end before the last closed session
])
def test_no_stale_alarm(db, caplog, now, last, end):
    """TWIN: no alarm on Monday, after a holiday or half day, before today's bar, or for historical ends."""
    _seed(db, "alpaca", "SPY", close=1.0, last=last)
    with caplog.at_level("WARNING", logger="flexdata"):
        df = _get(db, "SPY", now, source="alpaca", end=end)
    assert df.index.max() == pd.Timestamp(last)
    assert "flexdata_stale" not in df.attrs
    assert not _stale_warnings(caplog)


def test_no_alarm_with_sync_disabled(db, caplog):
    """TWIN: sync=False reads local data as-is."""
    _seed(db, "alpaca", "SPY", close=1.0, last="2026-11-25")
    with caplog.at_level("WARNING", logger="flexdata"):
        df = _get(db, "SPY", NOW, source="alpaca", sync=False)
    assert df.index.max() == pd.Timestamp("2026-11-25")
    assert "flexdata_stale" not in df.attrs
    assert not _stale_warnings(caplog)
