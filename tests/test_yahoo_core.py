"""Yahoo connector registration, storage and sync.

D: registration, defaults, anonymous-sync hook, missing extra, maintenance skip, packaging.
E: store/state, start-side cap, incremental sync, retry, stale record.

Each test says RED (fails before the Yahoo build) or TWIN (passes before and after).
The fake yfinance serves synthetic prices. Other connectors are patched over
``photondata.core.get_connector``, and stores live in tmp_path.

Time is frozen with ``_clock(now)``: it patches ``pd.Timestamp.now`` (seen by core, sessions and the
connector through ``photondata.core.pd``, which is pandas itself) to a fixed US/Eastern instant. The XNYS
calendar is built before the patch (``db`` fixture). Backoff sleeps are patched to no-ops.
"""
from __future__ import annotations

import sys
import time
import tomllib
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from photondata.connectors.base import BaseConnector
from photondata.core import FlexData
from photondata.sessions import _get_xnys_calendar

from tests import yahoo_fake

PIP_HINT = "pip install 'photondata[yahoo]'"
REPO = Path(__file__).resolve().parents[1]


# ── helpers ──────────────────────────────────────────────────────────────────

def _clock(now):
    return patch("photondata.core.pd.Timestamp.now", return_value=pd.Timestamp(now, tz="US/Eastern"))


@pytest.fixture
def db(tmp_path):
    _get_xnys_calendar()   # build before pandas' Timestamp.now is patched
    return FlexData(str(tmp_path), show_progress=False)


@pytest.fixture
def fresh_registry(monkeypatch):
    """An empty connector registry, so registration runs again under this test's sys.modules."""
    import photondata.connectors as connectors
    monkeypatch.setattr(connectors, "_REGISTRY", {})
    monkeypatch.setattr(connectors, "_INSTANCES", {})


@pytest.fixture
def fake_yf(monkeypatch, fresh_registry):
    fake = yahoo_fake.install(monkeypatch)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    return fake


def _no_sleep_in_yahoo_module(monkeypatch):
    """The connector may hold its own ``sleep`` name; make it a no-op too (call after import)."""
    module = sys.modules.get("photondata.connectors.yahoo")
    if module is not None and hasattr(module, "sleep"):
        monkeypatch.setattr(module, "sleep", lambda *_a, **_k: None)


def _windowed(payload: pd.DataFrame):
    """A fake yfinance answer: the synthetic payload cut to the request's [start, end)."""
    def answer(kwargs):
        idx = payload.index

        def ts(x):
            t = pd.Timestamp(x)
            return t.tz_localize(idx.tz) if t.tzinfo is None else t.tz_convert(idx.tz)

        mask = pd.Series(True, index=idx)
        if kwargs.get("start") is not None:
            mask &= idx >= ts(kwargs["start"])
        if kwargs.get("end") is not None:
            mask &= idx < ts(kwargs["end"])
        return payload[mask.to_numpy()].copy()
    return answer


def _history_calls(fake, symbol="KO"):
    """Bar requests only (the full-history actions fetch uses period='max')."""
    return [kw for sym, kw in fake.calls if sym == symbol and kw.get("period") != "max"]


def _ny_date(value):
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("America/New_York").tz_localize(None)
    return t.date()


def _daily_bars(symbol, start, last, close=1.0):
    days = [d for d in pd.bdate_range(start, last) if d.date() in _get_xnys_calendar().sessions.date]
    return pd.DataFrame({"time": days, "symbol": symbol, "open": close, "high": close,
                         "low": close, "close": close, "volume": 1000.0})


def _yahoo_bars(start, end, *, intraday=False):
    """Make a yfinance-shaped history on XNYS trading days."""
    days = pd.DatetimeIndex(_daily_bars("KO", start, end)["time"]).tz_localize("America/New_York")
    if intraday:
        days += pd.Timedelta(hours=10, minutes=30)
    return pd.DataFrame({
        "Open": 60.0, "High": 62.0, "Low": 59.0, "Close": 61.0,
        "Adj Close": 61.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0,
    }, index=days)


class _Daily(BaseConnector):
    """Daily bars through ``last``; class attributes decide the credential check."""

    last = "2026-12-01"

    def __init__(self, **_opts):
        self.calls = []

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.calls.append((symbol, timeframe, start, end, adjusted))
        return _daily_bars(symbol, start, self.last)

    def list_symbols(self, **kwargs):
        return []


class _AlpacaLike(_Daily):
    """Mimics alpaca/databento without a key: no api_key, no supports_anonymous_sync attribute."""


class _ExplicitlyNotAnonymous(_Daily):
    supports_anonymous_sync = False


class _Anonymous(_Daily):
    supports_anonymous_sync = True


def _patched_connectors(instances: dict):
    def _factory(provider, **opts):
        return instances[provider]
    return patch("photondata.core.get_connector", side_effect=_factory)


NOW = "2026-12-02 12:00"   # Wednesday in session: last closed 12-01, previous 11-30


# ── D: defaults unchanged ────────────────────────────────────────────────────

@pytest.mark.parametrize("symbols, market, expected", [
    ("AAPL", None, "alpaca"),
    (["AAPL", "MSFT"], None, "alpaca"),
    (None, None, "alpaca"),
    (["^VIX", "AAPL"], None, "polygon"),
    (["VIX", "VIX3M"], None, "polygon"),
    ("^VIX", None, "polygon"),
    ("I:SPX", None, "polygon"),
    ("CLF27.NYM", None, "alpaca"),
    ("CL=F", None, "alpaca"),
    ("ES", "futures", "polygon"),
    ("BTCUSDT", "crypto", "polygon"),
    ("BTCUSDT", "crypto-spot", "polygon"),
])
def test_default_price_source_unchanged(symbols, market, expected):
    """TWIN: _default_price_source never picks yahoo; equities, indices, futures, crypto keep today's value."""
    from photondata.core import _default_price_source
    assert _default_price_source(symbols, market) == expected


@pytest.mark.parametrize("source, market, expected", [
    ("alpaca", None, "alpaca"),
    ("polygon", None, "polygon"),
    ("alpaca", "equities", "alpaca"),
    ("databento", "equities", "databento/equities"),
    ("polygon", "futures", "databento/futures"),
    ("databento", "futures", "databento/futures"),
    ("polygon", "crypto", "binance/crypto"),
    ("polygon", "crypto-spot", "binance-spot/crypto"),
    ("eodhd", None, "eodhd"),
    ("eodhd/XETRA", None, "eodhd/xetra"),
    ("yahoo", None, "yahoo"),
])
def test_resolve_source_unchanged(source, market, expected):
    """TWIN: _resolve_source maps every market exactly as today; yahoo stays its own store."""
    assert FlexData._resolve_source(source, market) == expected


# ── D: registration ──────────────────────────────────────────────────────────

def test_yahoo_registered_with_label_and_anonymous_flag(fake_yf):
    """RED: get_connector('yahoo') gives a YahooConnector (anonymous sync on, licence label) when yfinance imports."""
    from photondata.connectors import get_connector
    from photondata.connectors.yahoo import YahooConnector

    conn = get_connector("yahoo")
    assert isinstance(conn, YahooConnector)
    assert YahooConnector.supports_anonymous_sync is True
    note = YahooConnector.LICENSE_NOTE.lower()
    assert "unofficial" in note and "off by default" in note and "not for redistribution" in note


def test_yahoo_has_credentials_without_api_key(db, fake_yf):
    """RED: the credential check passes for yahoo with no key (anonymous sync hook)."""
    assert db._has_api_credentials("yahoo", None) is True


# ── D: anonymous-sync hook ───────────────────────────────────────────────────

def test_anonymous_connector_syncs_without_api_key(db):
    """RED: a connector class with supports_anonymous_sync=True and no api_key syncs (no credential skip)."""
    conn = _Anonymous()
    with _patched_connectors({"anonfake": conn}), _clock(NOW):
        assert db._has_api_credentials("anonfake", None) is True
        df = db.get("AAPL", source="anonfake", start="2026-11-02", realtime=False, sync="require")
    assert conn.calls, "the anonymous connector was never asked for bars"
    assert not df.empty
    assert df.attrs["flexdata_sync_outcome"]["failed"] == 0


@pytest.mark.parametrize("cls", [_AlpacaLike, _ExplicitlyNotAnonymous])
@pytest.mark.parametrize("source, market", [("alpaca", None), ("databento", "equities")])
def test_keyless_connectors_still_skip_and_raise(db, cls, source, market):
    """TWIN: alpaca/databento-like connectors without api_key still skip (False) and require raises SyncUnavailable."""
    from photondata import SyncUnavailable
    conn = cls()
    with _patched_connectors({"alpaca": conn, "databento": conn}), _clock(NOW):
        assert db._has_api_credentials(source, market) is False
        with pytest.raises(SyncUnavailable):
            db.get("AAPL", source=source, market=market, start="2026-11-02",
                   realtime=False, sync="require")
        with pytest.raises(FileNotFoundError):
            db.get("AAPL", source=source, market=market, start="2026-11-02",
                   realtime=False, sync=True)
    assert conn.calls == []


def test_keyless_databento_futures_still_skip(db):
    """TWIN: the futures credential check (databento connector) without a key stays False; crypto stays True."""
    with _patched_connectors({"databento": _AlpacaLike()}):
        assert db._has_api_credentials("polygon", "futures") is False
        assert db._has_api_credentials("databento", "futures") is False
    assert db._has_api_credentials("polygon", "crypto") is True
    assert db._has_api_credentials("polygon", "crypto-spot") is True


# ── D: missing extra ─────────────────────────────────────────────────────────

@pytest.fixture
def no_yfinance(monkeypatch, fresh_registry):
    monkeypatch.setitem(sys.modules, "yfinance", None)   # import yfinance -> ImportError
    monkeypatch.setitem(sys.modules, "yfinance.exceptions", None)


def test_missing_extra_download_names_the_extra(db, no_yfinance):
    """RED: download(source='yahoo') without yfinance raises an error naming pip install 'photondata[yahoo]'."""
    with _clock(NOW), pytest.raises(Exception) as info:
        db.download("KO", source="yahoo", start="2026-11-02", end="2026-11-20", detailed=True)
    msg = str(info.value)
    assert PIP_HINT in msg
    assert "credential" not in msg.lower()


def test_missing_extra_required_get_names_the_extra(db, no_yfinance):
    """RED: get(source='yahoo', sync='require') without yfinance names the extra, not a credential problem."""
    with _clock(NOW), pytest.raises(Exception) as info:
        db.get("KO", source="yahoo", start="2026-11-02", realtime=False, sync="require")
    msg = str(info.value)
    assert PIP_HINT in msg
    assert "credential" not in msg.lower()


# ── D: maintenance skips yahoo unless named ──────────────────────────────────

def _seed_yahoo_daily_state(db, symbol="KO", last="2026-11-25"):
    bars = _daily_bars(symbol, "2026-11-02", last)
    updates = []
    for adj in (True, False):
        db._store.write_symbol("yahoo", symbol, bars, "1d", adj)
        updates.append((symbol, "1d", adj, str(bars["time"].min()), str(bars["time"].max())))
    db._store.apply_state_updates("yahoo", updates, download_start="2026-11-02")
    assert (Path(db.path) / "yahoo" / "state.json").exists()


def test_sourceless_refresh_adjusted_skips_yahoo(db, fake_yf):
    """RED: refresh_adjusted() with no sources does not touch the yahoo store even though yahoo/state.json exists."""
    _seed_yahoo_daily_state(db)
    with _clock(NOW):
        results = db.refresh_adjusted()
    assert "yahoo" not in results
    assert fake_yf.calls == []


def test_named_refresh_adjusted_includes_yahoo(db, fake_yf):
    """TWIN: refresh_adjusted('yahoo') names the store, so it is included."""
    _seed_yahoo_daily_state(db)
    fake_yf.answers["KO"] = _windowed(_yahoo_bars("2026-10-19", "2026-11-25"))
    fake_yf.actions["KO"] = _yahoo_bars("2026-10-19", "2026-10-19")
    with _clock(NOW):
        results = db.refresh_adjusted(sources="yahoo")
    assert "yahoo" in results


# ── D: packaging ─────────────────────────────────────────────────────────────

def _pyproject():
    return tomllib.loads((REPO / "pyproject.toml").read_text())


def _req_name(req: str) -> str:
    import re
    return re.split(r"[<>=!~\[ ;]", req.strip(), maxsplit=1)[0].lower()


def test_pyproject_declares_yahoo_extra():
    """RED: pyproject has optional extra 'yahoo' requiring yfinance>=0.2.58."""
    extras = _pyproject()["project"].get("optional-dependencies", {})
    reqs = [r.replace(" ", "") for r in extras.get("yahoo", [])]
    assert "yfinance>=0.2.58" in reqs


def test_yfinance_not_a_main_dependency():
    """TWIN: yfinance is never a main dependency (hosts without the extra keep working)."""
    deps = _pyproject()["project"]["dependencies"]
    assert "yfinance" not in {_req_name(d) for d in deps}


# ── E: start-side cap through sync ───────────────────────────────────────────

AVAILABLE_START = pd.Timestamp("2026-11-30 14:30", tz="UTC")


class _CappingYahooLike(BaseConnector):
    """Stands in for a Yahoo intraday answer clamped to Yahoo's window: bars from the window start
    only, with the connector's start-side cap record in attrs. Has a key, so the cap path is tested
    apart from the anonymous hook."""

    api_key = "unused"
    available_start = AVAILABLE_START

    def __init__(self, **_opts):
        self.calls = []

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.calls.append((symbol, timeframe, start, end, adjusted))
        req = pd.Timestamp(start)
        req = req.tz_localize("America/New_York") if req.tzinfo is None else req
        first = max(req, self.available_start) if self.available_start is not None else req
        end_ts = pd.Timestamp(end)
        end_day = (end_ts.tz_localize(None) if end_ts.tzinfo else end_ts).normalize()
        times = [pd.Timestamp(d) + pd.Timedelta(hours=h, minutes=30)
                 for d in pd.bdate_range(first.tz_convert("UTC").tz_localize(None).normalize(), end_day)
                 for h in range(14, 21)]
        times = [t for t in times if t.tz_localize("UTC") >= first and t.normalize() <= end_day]
        df = pd.DataFrame({"time": times, "symbol": symbol, "open": 1.0, "high": 1.0,
                           "low": 1.0, "close": 1.0, "volume": 10.0})
        if self.available_start is not None and req < self.available_start:
            df.attrs["flexdata_capped"] = {"requested_start": req.isoformat(),
                                           "available_start": self.available_start.isoformat()}
        return df

    def list_symbols(self, **kwargs):
        return []


def _assert_cap_record(record):
    assert pd.Timestamp(record["available_start"]) == AVAILABLE_START
    assert _ny_date(record["requested_start"]) == pd.Timestamp("2024-01-02").date()


def test_download_passes_start_cap_up_and_records_actual_start(db):
    """RED: a connector start-side cap shows as capped[symbol] in download(); state download_start = available_start."""
    conn = _CappingYahooLike()
    with _patched_connectors({"yahoo": conn}), _clock(NOW):
        result = db.download("KO", source="yahoo", timeframe="1h", start="2024-01-02",
                             end="2026-12-01", detailed=True)
    assert result["failed"] == 0 and "KO" not in result["failed_symbols"]
    _assert_cap_record(result["capped"]["KO"])
    entry = db._store.read_state("yahoo")["KO"]["1h"]["raw"]
    assert _ny_date(entry["download_start"]) == AVAILABLE_START.tz_convert("America/New_York").date()


def test_capped_start_is_not_called_complete_next_sync(db):
    """RED: after a capped download, the next sync for the same start asks again (the truncated range is not complete)."""
    conn = _CappingYahooLike()
    with _patched_connectors({"yahoo": conn}), _clock(NOW):
        db.download("KO", source="yahoo", timeframe="1h", start="2024-01-02", end="2026-12-01")
        conn.calls.clear()
        db.get("KO", source="yahoo", timeframe="1h", start="2024-01-02", end="2026-12-01",
               session="full", adjusted=False, realtime=False, sync="require")
    assert any(_ny_date(start) == pd.Timestamp("2024-01-02").date() for _s, _tf, start, _e, _a in conn.calls)


def test_required_get_reports_start_cap_apart_from_success_and_failure(db):
    """RED: get(sync='require') puts the start cap in df.attrs['flexdata_capped'] and counts it apart in the outcome."""
    conn = _CappingYahooLike()
    with _patched_connectors({"yahoo": conn}), _clock(NOW):
        df = db.get("KO", source="yahoo", timeframe="1h", start="2024-01-02", end="2026-12-01",
                    session="full", adjusted=False, realtime=False, sync="require")
    assert not df.empty
    capped = df.attrs.get("flexdata_capped")
    assert isinstance(capped, list), f"no per-symbol cap list in df.attrs: {capped!r}"
    assert [c["symbol"] for c in capped] == ["KO"]
    _assert_cap_record(capped[0])
    outcome = df.attrs["flexdata_sync_outcome"]
    assert outcome["capped"] == ["KO"]
    assert outcome["success"] == 0
    assert outcome["failed"] == 0 and outcome["failed_symbols"] == []


def test_update_passes_start_cap_up(db):
    """RED: update() over a store older than Yahoo's window passes the connector's start cap up as capped[symbol]."""
    conn = _CappingYahooLike()
    with _patched_connectors({"yahoo": conn}):
        conn.available_start = None
        with _clock("2024-01-04 20:00"):
            seeded = db.download("KO", source="yahoo", timeframe="1h", start="2024-01-02",
                                 end="2024-01-03", detailed=True)
        assert seeded["failed"] == 0
        conn.available_start = AVAILABLE_START
        with _clock(NOW):
            result = db.update(["KO"], timeframe="1h", source="yahoo", use_grouped=False, detailed=True)
    assert result["failed"] == 0
    assert pd.Timestamp(result["capped"]["KO"]["available_start"]) == AVAILABLE_START


# ── E: incremental, retry, no data, stale (real connector, fake yfinance) ───

def test_second_sync_fetches_only_from_stored_end(db, fake_yf, monkeypatch):
    """RED: after a first stored 1h range, the next sync asks yfinance only from the stored end."""
    fake_yf.answers["KO"] = _windowed(_yahoo_bars("2026-10-23", "2026-10-30", intraday=True))
    fake_yf.actions["KO"] = _yahoo_bars("2026-10-19", "2026-10-19")
    with _clock("2026-10-28 20:00"):
        first = db.download("KO", source="yahoo", timeframe="1h", start="2026-10-23",
                            end="2026-10-27", detailed=True)
    assert first["failed"] == 0, first
    stored_end = db._store.read_state("yahoo")["KO"]["1h"]["raw"]["end"]
    stored_end_day = pd.Timestamp(stored_end).tz_localize("UTC").tz_convert("America/New_York").date()
    assert stored_end_day == pd.Timestamp("2026-10-27").date()
    fake_yf.calls.clear()
    _no_sleep_in_yahoo_module(monkeypatch)
    with _clock("2026-10-30 20:00"):
        second = db.update(["KO"], timeframe="1h", source="yahoo", detailed=True)
    assert second["failed"] == 0, second
    calls = _history_calls(fake_yf)
    assert calls, "the second sync never asked yfinance"
    assert all(_ny_date(kw["start"]) >= stored_end_day for kw in calls), [kw["start"] for kw in calls]


def test_rate_limit_is_retried_then_succeeds(db, fake_yf, monkeypatch):
    """RED: YFRateLimitError twice, then data: the download succeeds after exactly 3 bar requests."""
    payload = _windowed(_yahoo_bars("2026-10-23", "2026-10-30", intraday=True))
    attempts = {"n": 0}

    def answer(kwargs):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise yahoo_fake.YFRateLimitError("Too Many Requests. Rate limited. Try after a while.")
        return payload(kwargs)

    fake_yf.answers["KO"] = answer
    fake_yf.actions["KO"] = _yahoo_bars("2026-10-19", "2026-10-19")
    from photondata.connectors import yahoo  # noqa: F401  (import so its own sleep can be patched)
    _no_sleep_in_yahoo_module(monkeypatch)
    with _clock("2026-10-30 20:00"):
        result = db.download("KO", source="yahoo", timeframe="1h", start="2026-10-26",
                             end="2026-10-28", detailed=True)
    assert result["success"] == 1 and result["failed"] == 0, result
    assert len(_history_calls(fake_yf)) == 3


def test_no_data_is_not_retried_and_is_a_recorded_failure(db, fake_yf, monkeypatch):
    """RED: an empty ('no data') answer is asked once, not retried, and recorded as a failure for the symbol."""
    fake_yf.answers["KO"] = lambda kwargs: pd.DataFrame()
    fake_yf.actions["KO"] = _yahoo_bars("2026-10-19", "2026-10-19")
    from photondata.connectors import yahoo  # noqa: F401
    _no_sleep_in_yahoo_module(monkeypatch)
    with _clock("2026-10-30 20:00"):
        result = db.download("KO", source="yahoo", timeframe="1h", start="2026-10-26",
                             end="2026-10-28", detailed=True)
    assert result["failed_symbols"] == ["KO"], result
    assert result["failure_reasons"]["KO"]
    assert len(_history_calls(fake_yf)) == 1


def test_stale_daily_yahoo_read_is_marked(db, fake_yf, monkeypatch):
    """RED: a yahoo daily read whose last bar (11-25) is 2+ sessions old syncs anonymously, still ends 11-25,
    and carries df.attrs['flexdata_stale'] like any source."""
    _seed_yahoo_daily_state(db, last="2026-11-25")
    fake_yf.answers["KO"] = _windowed(_yahoo_bars("2026-10-19", "2026-11-25"))   # Yahoo has nothing after 11-25
    fake_yf.actions["KO"] = _yahoo_bars("2026-10-19", "2026-10-19")
    _no_sleep_in_yahoo_module(monkeypatch)
    with _clock(NOW):
        df = db.get("KO", source="yahoo", start="2026-11-02", realtime=False)
    assert _history_calls(fake_yf), "yahoo was not synced (anonymous sync hook)"
    assert df.index.max() == pd.Timestamp("2026-11-25")
    assert df.attrs.get("flexdata_stale") == [
        {"symbol": "KO", "source": "yahoo", "last_bar": "2026-11-25", "expected": "2026-11-30"}]
