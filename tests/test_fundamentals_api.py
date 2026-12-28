"""Tests for the fundamentals public API + fd.get integration (plan T6).

Covers: the byte-identical regression for fd.get without the kwarg; the
exactly-one-of contract and support-matrix errors; the download/update flow with
a fake connector (statuses, min_age skip/force, digest gate, zero-row warning,
update selection); sync semantics; the end-to-end panel; the fd.get join;
profile retrieval and current-only refusal; ranked-cache isolation;
clear_fundamentals; and the acceptance-6 file-tree check.

Stores are built directly via ParquetStore (bars) + FundamentalsStore-backed
downloads (fundamentals) on a temp FLEXDATA_PATH, with a monkeypatched connector.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photondata.core import FlexData
from photondata.storage import ParquetStore
from photondata._fundamentals.store import FundamentalsStore
from photondata.ranked_universe import ranked_cache_root


FIXTURES = Path(__file__).parent / "fixtures" / "fundamentals"


# ── helpers ───────────────────────────────────────────────────────────

def _write_daily(store: ParquetStore, sym: str, start="2024-06-03", n=400,
                 close=190.5, source="polygon"):
    dates = pd.bdate_range(start, periods=n, freq="B")
    df = pd.DataFrame({
        "time": dates, "symbol": sym,
        "open": close - 1, "high": close + 1, "low": close - 2,
        "close": close, "volume": 1_000_000.0,
    })
    store.write_symbol(source, sym, df, "1d", False)
    store.write_symbol(source, sym, df, "1d", True)
    return dates


def _load_fixture(name: str) -> dict:
    with open(FIXTURES / name) as f:
        return json.load(f)


class FakeEodhdConnector:
    """Minimal connector stub: serves fixture payloads, records call counts."""

    def __init__(self, payloads=None, splits=None, calendar=None):
        self.payloads = payloads or {}
        self.splits = splits or {}
        self.calendar = calendar  # DataFrame(symbol, report_date) or None
        self.fund_calls = []
        self.split_calls = []
        self.calendar_calls = []

    def download_fundamentals(self, symbol):
        self.fund_calls.append(symbol)
        return self.payloads.get(symbol, {})

    def download_splits(self, symbol):
        self.split_calls.append(symbol)
        return self.splits.get(symbol, [])

    def earnings_calendar(self, start, end):
        self.calendar_calls.append((start, end))
        if self.calendar is None:
            return pd.DataFrame(columns=["symbol", "report_date"])
        return self.calendar


def _patch_connector(db, conn):
    """Route every _get_connector call to the fake connector."""
    db._get_connector = lambda source: conn


def _aapl_db(tmp_path, *, n=400, start="2024-06-03"):
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", start=start, n=n)
    db = FlexData(str(tmp_path), show_progress=False)
    payload = _load_fixture("synthetic_company.json")
    conn = FakeEodhdConnector(payloads={"AAPL": payload})
    _patch_connector(db, conn)
    return db, conn


# ── REGRESSION: fd.get without the kwarg is byte-identical ─────────────

def test_get_without_fundamentals_is_byte_identical(tmp_path):
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=40)
    _write_daily(store, "MSFT", n=40)

    db_a = FlexData(str(tmp_path), show_progress=False)
    db_b = FlexData(str(tmp_path), show_progress=False)
    kw = dict(symbols=["AAPL", "MSFT"], start="2024-06-03", end="2024-07-31",
              timeframe="1d", adjusted=False, stack=True, realtime=False,
              sync=False, source="polygon")
    out_a = db_a.get(**kw)
    out_b = db_b.get(**kw)
    pd.testing.assert_frame_equal(out_a, out_b)
    assert list(out_a.index.names) == ["time", "symbol"]


def test_get_without_fundamentals_never_calls_join(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=40)
    db = FlexData(str(tmp_path), show_progress=False)

    called = {"n": 0}
    import photondata._fundamentals.api as api

    def _spy(*a, **k):
        called["n"] += 1
        raise AssertionError("join_fundamentals must not run without the kwarg")

    monkeypatch.setattr(api, "join_fundamentals", _spy)
    _ = db.get(symbols=["AAPL"], start="2024-06-03", end="2024-07-31",
               timeframe="1d", adjusted=False, stack=True, realtime=False,
               sync=False, source="polygon")
    assert called["n"] == 0


# ── exactly-one-of + ranked rejection + support matrix ─────────────────

def test_exactly_one_of_symbols_universe(tmp_path):
    db, _ = _aapl_db(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        db.fundamentals(["AAPL"], universe="sp500", sync=False)
    with pytest.raises(ValueError, match="exactly one"):
        db.fundamentals(sync=False)
    with pytest.raises(ValueError, match="exactly one"):
        db.download_fundamentals(["AAPL"], universe="sp500")
    with pytest.raises(ValueError, match="exactly one"):
        db.download_fundamentals()
    with pytest.raises(ValueError, match="exactly one"):
        db.fundamental_profile(["AAPL"], universe="sp500")
    with pytest.raises(ValueError, match="exactly one"):
        db.fundamental_profile()


def test_ranked_universe_rejected_with_helpful_message(tmp_path):
    db, _ = _aapl_db(tmp_path)
    ranked = {"kind": "ranked", "top": 1, "window": 5, "method": "mean",
              "by": "volume", "source": "polygon"}
    with pytest.raises(ValueError, match=r"fd\.get"):
        db.fundamentals(universe=ranked, sync=False)
    with pytest.raises(ValueError, match=r"fd\.get"):
        db.download_fundamentals(universe=ranked)


def test_get_support_matrix_errors(tmp_path):
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=40)
    db = FlexData(str(tmp_path), show_progress=False)
    base = dict(symbols=["AAPL"], start="2024-06-03", end="2024-07-31",
                realtime=False, sync=False, source="polygon",
                fundamentals=["pe_ttm"])
    with pytest.raises(ValueError, match="timeframe"):
        db.get(**{**base, "timeframe": "1h"})
    with pytest.raises(ValueError, match="stack"):
        db.get(**{**base, "timeframe": "1d", "stack": False})
    with pytest.raises(ValueError, match="equities"):
        db.get(**{**base, "timeframe": "1d", "market": "futures"})


# ── download flow: statuses / skip / force / digest gate / warning ─────

def test_download_statuses_ok_empty_error(tmp_path, caplog):
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=40)
    db = FlexData(str(tmp_path), show_progress=False)
    payload = _load_fixture("synthetic_company.json")

    class Conn(FakeEodhdConnector):
        def download_fundamentals(self, symbol):
            self.fund_calls.append(symbol)
            if symbol == "AAPL":
                return payload
            if symbol == "EMPTY":
                return {}
            raise RuntimeError("boom")

    conn = Conn()
    _patch_connector(db, conn)
    with caplog.at_level("WARNING"):
        status = db.download_fundamentals(["AAPL", "EMPTY", "BAD"])
    by = status.set_index("symbol")["status"].to_dict()
    assert by["AAPL"] == "ok"
    assert by["EMPTY"] == "empty"
    assert by["BAD"] == "error"
    # zero-row summary warning names EMPTY (and BAD, which stored nothing)
    assert any("zero statement rows" in r.message for r in caplog.records)


def test_min_age_days_skip_and_force(tmp_path):
    db, conn = _aapl_db(tmp_path)
    r1 = db.download_fundamentals(["AAPL"])
    assert r1.set_index("symbol").loc["AAPL", "status"] == "ok"
    n_after_first = len(conn.fund_calls)

    # Within min_age_days -> skipped, no new connector call.
    r2 = db.download_fundamentals(["AAPL"], min_age_days=30)
    assert bool(r2.set_index("symbol").loc["AAPL", "changed"]) is False
    assert len(conn.fund_calls) == n_after_first

    # force -> re-fetch (connector called again); same payload -> changed False.
    r3 = db.download_fundamentals(["AAPL"], min_age_days=30, force=True)
    assert len(conn.fund_calls) == n_after_first + 1
    assert bool(r3.set_index("symbol").loc["AAPL", "changed"]) is False


def test_digest_gate_no_new_statements_on_unchanged(tmp_path):
    db, conn = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    fstore = FundamentalsStore(db.path, source="eodhd")
    rows1 = len(fstore.read_statements(["AAPL"])["AAPL"])
    # Force a re-fetch of the identical payload; statements unchanged.
    r = db.download_fundamentals(["AAPL"], force=True)
    rows2 = len(fstore.read_statements(["AAPL"])["AAPL"])
    assert rows1 == rows2
    assert bool(r.set_index("symbol").loc["AAPL", "changed"]) is False


# ── F3: splits fetched every successful fetch + preserve-last-good ─────

def test_f3_splits_fetched_on_every_successful_fetch(tmp_path):
    db, conn = _aapl_db(tmp_path)
    conn.splits = {"AAPL": [{"date": "2020-08-31", "split": "4.000000/1.000000"}]}
    db.download_fundamentals(["AAPL"])
    assert conn.split_calls == ["AAPL"]
    # A forced re-fetch of the IDENTICAL payload (digest unchanged) must STILL
    # fetch splits (F3: not gated on the fundamentals digest changing).
    db.download_fundamentals(["AAPL"], force=True)
    assert conn.split_calls == ["AAPL", "AAPL"]


def test_f3_transient_empty_splits_preserve_last_good(tmp_path):
    db, conn = _aapl_db(tmp_path)
    conn.splits = {"AAPL": [{"date": "2020-08-31", "split": "4.000000/1.000000"}]}
    db.download_fundamentals(["AAPL"])
    fstore = FundamentalsStore(db.path, source="eodhd")
    good = fstore.read_splits("AAPL")
    assert len(good) == 1

    # Next fetch returns EMPTY splits (transient); the stored good file survives.
    conn.splits = {"AAPL": []}
    db.download_fundamentals(["AAPL"], force=True)
    after = fstore.read_splits("AAPL")
    assert len(after) == 1
    assert after.iloc[0]["ratio"] == 4.0


# ── F4: error status without advancing freshness + union enumeration ───

def test_f4_transport_error_does_not_advance_last_fetched(tmp_path):
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=40)
    db = FlexData(str(tmp_path), show_progress=False)

    class BoomConn(FakeEodhdConnector):
        def download_fundamentals(self, symbol):
            self.fund_calls.append(symbol)
            raise RuntimeError("transport down")

    conn = BoomConn()
    _patch_connector(db, conn)
    status = db.download_fundamentals(["AAPL"])
    assert status.set_index("symbol").loc["AAPL", "status"] == "error"
    # No state written (last_fetched not advanced) -> the symbol is retried.
    fstore = FundamentalsStore(db.path, source="eodhd")
    st = fstore.get_state("AAPL")
    assert st is None or not st.get("last_fetched")


def test_f4_update_all_store_enumerates_state_union(tmp_path):
    # A symbol that errored/emptied has STATE but no statements file; an
    # all-store update (symbols=None, universe=None) must still enumerate it.
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=40)
    db = FlexData(str(tmp_path), show_progress=False)
    payload = _load_fixture("synthetic_company.json")
    today = pd.Timestamp.now().normalize()

    fstore = FundamentalsStore(db.path, source="eodhd")
    # ERRSYM: state present (empty status, stale), NO statements file.
    fstore.set_state("ERRSYM", {
        "last_fetched": str((today - pd.Timedelta(days=90)).date()),
        "status": "empty", "n_rows": 0})

    conn = FakeEodhdConnector(payloads={"ERRSYM": payload})
    _patch_connector(db, conn)
    status = db.update_fundamentals(max_age_days=30)  # all-store
    # ERRSYM (age-expired, statements-file-less) is selected via the state union.
    assert "ERRSYM" in set(status["symbol"])


# ── F5: raw-close re-read + reuse map use the RESOLVED bar source ──────

def test_f5_join_reads_raw_close_from_resolved_source(tmp_path):
    # equities+databento resolves to a databento-style store source; the
    # raw-close re-read for market_cap must target THAT resolved source (not the
    # raw "databento" alias). Bars are only present under the resolved source, so
    # a finite market_cap proves the read used the resolved source.
    from photondata._fundamentals import api as _api

    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    resolved = db._resolve_source("databento", "equities")
    assert resolved != "databento"  # sanity: the alias really resolves

    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=400, source=resolved)

    seen = {"sources": []}
    real_raw = _api._raw_close_for_index

    def spy_raw(fd, symbols, row_index, *, bar_source, source):
        seen["sources"].append(bar_source)
        return real_raw(fd, symbols, row_index, bar_source=bar_source, source=source)

    orig = _api._raw_close_for_index
    _api._raw_close_for_index = spy_raw
    try:
        joined = db.get(symbols=["AAPL"], start="2024-06-03", end="2025-12-31",
                        timeframe="1d", adjusted=False, stack=True, realtime=False,
                        sync=False, source="databento", market="equities",
                        fundamentals=["market_cap"])
    finally:
        _api._raw_close_for_index = orig

    assert seen["sources"] == [resolved]
    assert "market_cap" in joined.columns
    assert joined["market_cap"].notna().any()
    assert np.isfinite(joined["market_cap"].iloc[-1])


# ── F6: canonicalization at API boundaries + BRK.B round-trip ──────────

def test_f6_lowercase_symbols_canonicalized(tmp_path):
    db, conn = _aapl_db(tmp_path)
    # Lowercase / duplicate input must fetch AAPL exactly once (uppercased).
    status = db.download_fundamentals(["aapl", "AAPL", " aapl "])
    assert list(status["symbol"]) == ["AAPL"]
    assert conn.fund_calls == ["AAPL"]


def test_f6_calendar_class_share_intersection(tmp_path):
    # Calendar returns vendor dash-form BRK-B; requested uses local dot BRK.B.
    # The normalization must let them intersect so BRK.B is selected.
    store = ParquetStore(tmp_path)
    _write_daily(store, "BRK.B", n=40)
    db = FlexData(str(tmp_path), show_progress=False)
    payload = _load_fixture("synthetic_company.json")
    today = pd.Timestamp.now().normalize()

    fstore = FundamentalsStore(db.path, source="eodhd")
    fstore.set_state("BRK.B", {"last_fetched": str(today.date()), "status": "ok",
                               "n_rows": 5})
    calendar = pd.DataFrame({"symbol": ["BRK-B"], "report_date": [today]})
    conn = FakeEodhdConnector(payloads={"BRK.B": payload}, calendar=calendar)
    _patch_connector(db, conn)

    status = db.update_fundamentals(["BRK.B"], max_age_days=30)
    # Fresh, but the calendar reporter (BRK-B -> BRK.B) selects it.
    assert "BRK.B" in set(status["symbol"])


# ── update selection ───────────────────────────────────────────────────

def test_update_selection_calendar_age_never(tmp_path):
    store = ParquetStore(tmp_path)
    _write_daily(store, "AAPL", n=40)
    db = FlexData(str(tmp_path), show_progress=False)
    payload = _load_fixture("synthetic_company.json")
    today = pd.Timestamp.now().normalize()

    # Seed store state: AAPL fetched recently (fresh), MSFT fetched long ago
    # (age-expired). NEW is never-fetched. CAL is fresh but reports earnings.
    fstore = FundamentalsStore(db.path, source="eodhd")
    fstore.set_state("AAPL", {"last_fetched": str(today.date()), "status": "ok",
                              "n_rows": 5})
    fstore.set_state("MSFT", {"last_fetched": str((today - pd.Timedelta(days=90)).date()),
                              "status": "ok", "n_rows": 5})
    fstore.set_state("CAL", {"last_fetched": str(today.date()), "status": "ok",
                             "n_rows": 5})

    calendar = pd.DataFrame({"symbol": ["CAL"], "report_date": [today]})
    conn = FakeEodhdConnector(
        payloads={s: payload for s in ("AAPL", "MSFT", "CAL", "NEW")},
        calendar=calendar,
    )
    _patch_connector(db, conn)

    status = db.update_fundamentals(["AAPL", "MSFT", "CAL", "NEW"], max_age_days=30)
    fetched = set(status["symbol"])
    # MSFT (age), NEW (never), CAL (calendar) selected; AAPL (fresh) not.
    assert fetched == {"MSFT", "NEW", "CAL"}
    assert "AAPL" not in conn.fund_calls
    # No duplicate fetches.
    assert len(conn.fund_calls) == len(set(conn.fund_calls))


# ── sync semantics ─────────────────────────────────────────────────────

def test_sync_true_downloads_missing_only(tmp_path):
    db, conn = _aapl_db(tmp_path)
    # Pre-populate AAPL so it is NOT missing; mark it stale in the store state.
    db.download_fundamentals(["AAPL"])
    old = pd.Timestamp.now().normalize() - pd.Timedelta(days=365)
    fstore = FundamentalsStore(db.path, source="eodhd")
    st = fstore.get_state("AAPL")
    st["last_fetched"] = str(old.date())
    fstore.set_state("AAPL", st)
    calls_before = len(conn.fund_calls)

    out = db.fundamentals(["AAPL"], start="2024-06-03", end="2025-12-31",
                          fields=["pe_ttm"], sync=True)
    # Stale-but-present symbol must NOT be refetched.
    assert len(conn.fund_calls) == calls_before
    assert out["pe_ttm"].notna().any()


def test_sync_false_is_fully_offline(tmp_path):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])

    class Boom(FakeEodhdConnector):
        def download_fundamentals(self, symbol):
            raise AssertionError("connector must not be called with sync=False")

    _patch_connector(db, Boom())
    out = db.fundamentals(["AAPL"], start="2024-06-03", end="2025-12-31",
                          fields=["pe_ttm"], sync=False)
    assert out["pe_ttm"].notna().any()


# ── end-to-end panel ───────────────────────────────────────────────────

def test_fundamentals_panel_end_to_end(tmp_path):
    db, _ = _aapl_db(tmp_path)
    fields = ["pe_ttm", "revenue", "debt_to_equity"]
    out = db.fundamentals(["AAPL"], start="2024-06-03", end="2025-12-31",
                          fields=fields, sync=True)
    assert isinstance(out.index, pd.MultiIndex)
    assert list(out.index.names) == ["time", "symbol"]
    assert list(out.columns) == fields  # column order preserved
    # Finite values in a recent window (post-consecutive-quarters).
    recent = out.xs("AAPL", level="symbol").loc["2025-06-01":]
    assert recent["pe_ttm"].notna().all()
    assert recent["revenue"].notna().all()
    assert recent["debt_to_equity"].notna().all()


def test_prices_come_from_the_store_that_has_them(tmp_path, caplog):
    store = ParquetStore(tmp_path)
    fields = ["close_raw"]
    _write_daily(store, "AAPL", n=10, close=100.0, source="alpaca")
    db = FlexData(str(tmp_path), show_progress=False)
    assert db.fundamentals(["AAPL"], fields=fields, sync=False)["close_raw"].tolist() == [100.0] * 10
    _write_daily(store, "AAPL", n=20, close=200.0, source="polygon")          # the longer history is still first
    assert db.fundamentals(["AAPL"], fields=fields, sync=False)["close_raw"].tolist() == [200.0] * 20
    _write_daily(store, "BABA", n=10, close=50.0, source="alpaca")            # Polygon holds one of two: not lost
    both = db.fundamentals(["AAPL", "BABA"], fields=fields, sync=False)["close_raw"]
    assert both.groupby("symbol").first().to_dict() == {"AAPL": 100.0, "BABA": 50.0}
    with caplog.at_level("WARNING"):
        none = db.fundamentals(["NONE"], fields=fields, sync=False)           # was "Length mismatch"
    assert none.empty and list(none.columns) == fields and none.index.names == ["time", "symbol"]
    assert "no alpaca daily prices for NONE" in caplog.text


# ── fd.get join ────────────────────────────────────────────────────────

def test_get_join_appends_columns_and_preserves_bars(tmp_path):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    plain = db.get(symbols=["AAPL"], start="2024-06-03", end="2025-12-31",
                   timeframe="1d", adjusted=False, stack=True, realtime=False,
                   sync=False, source="polygon")
    joined = db.get(symbols=["AAPL"], start="2024-06-03", end="2025-12-31",
                    timeframe="1d", adjusted=False, stack=True, realtime=False,
                    sync=False, source="polygon",
                    fundamentals=["pe_ttm"])
    # OHLCV intact, same rows, fundamentals appended.
    assert len(joined) == len(plain)
    for col in plain.columns:
        pd.testing.assert_series_equal(joined[col], plain[col])
    assert "pe_ttm" in joined.columns
    assert joined["pe_ttm"].notna().any()


def test_get_join_membership_column_intact(tmp_path, monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test")   # universe="sp500" reads EODHD only with a key
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2024-06-03", n=400)
    db = FlexData(str(tmp_path), show_progress=False)
    payload = _load_fixture("synthetic_company.json")
    conn = FakeEodhdConnector(payloads={"AAPL": payload})
    _patch_connector(db, conn)
    # index universe membership
    monkeypatch.setattr(conn, "get_constituents_history", lambda **_: [
        {"Code": "AAPL", "StartDate": str(dates[0].date()),
         "EndDate": str(dates[-1].date())},
    ], raising=False)
    db.download_fundamentals(["AAPL"])
    joined = db.get(universe="sp500", start=str(dates[0].date()),
                    end=str(dates[-1].date()), timeframe="1d", adjusted=False,
                    membership="column", realtime=False, sync=False,
                    source="polygon", fundamentals=["pe_ttm"])
    assert "is_in_universe" in joined.columns
    assert "pe_ttm" in joined.columns


def test_get_join_non_colliding_field_appends_plainly(tmp_path, caplog):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    with caplog.at_level("WARNING"):
        joined = db.get(symbols=["AAPL"], start="2024-06-03", end="2025-12-31",
                        timeframe="1d", adjusted=False, stack=True,
                        realtime=False, sync=False, source="polygon",
                        fundamentals=["close_raw"])
    # close_raw is not an existing bar column, so no collision/suffix.
    assert "close_raw" in joined.columns
    assert "close" in joined.columns
    assert not any("collides" in r.message for r in caplog.records)


def test_get_join_collision_produces_fund_suffix(tmp_path, caplog):
    # Build a bar store whose panel already carries a column named like a
    # fundamental field ("revenue") to exercise the suffix path.
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-06-03", periods=400, freq="B")
    df = pd.DataFrame({
        "time": dates, "symbol": "AAPL",
        "open": 189.0, "high": 191.0, "low": 188.0, "close": 190.5,
        "volume": 1e6, "revenue": 123.0,
    })
    store.write_symbol("polygon", "AAPL", df, "1d", False)
    store.write_symbol("polygon", "AAPL", df, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    conn = FakeEodhdConnector(payloads={"AAPL": _load_fixture("synthetic_company.json")})
    _patch_connector(db, conn)
    db.download_fundamentals(["AAPL"])
    with caplog.at_level("WARNING"):
        joined = db.get(symbols=["AAPL"], start="2024-06-03", end="2025-12-31",
                        timeframe="1d", adjusted=False, stack=True,
                        realtime=False, sync=False, source="polygon",
                        fundamentals=["revenue"])
    assert "revenue" in joined.columns          # original bar column untouched
    assert (joined["revenue"] == 123.0).all()
    assert "revenue_fund" in joined.columns     # fundamental gets the suffix
    assert any("collides" in r.message for r in caplog.records)


def test_market_cap_is_the_same_over_ibkr_and_as_traded_prices(tmp_path):
    # IBKR's raw bars are split-adjusted as of their download: 10 all along where the stock traded at 40 before a 4:1.
    store = ParquetStore(tmp_path)
    split = pd.Timestamp("2026-06-10")
    dates = pd.bdate_range("2026-06-08", "2026-06-12")
    for source, before in (("polygon", 40.0), ("ibkr", 10.0)):
        px = np.where(dates < split, before, 10.0)
        df = pd.DataFrame({"time": dates, "symbol": "X", "open": px, "high": px, "low": px, "close": px,
                           "volume": 1.0})
        for adjusted in (True, False):
            store.write_symbol(source, "X", df, "1d", adjusted)
            store.set_symbol_state(source, "X", "1d", adjusted, str(dates[0]), str(dates[-1]))
    fund = FundamentalsStore(tmp_path)
    fund.upsert_statements("X", pd.DataFrame([{
        "freq": "q", "period_end": pd.Timestamp("2026-03-31"), "field": "shares_outstanding", "value": 4000.0,
        "currency": "USD", "filing_date_vendor": pd.Timestamp("2026-05-01"), "report_date_vendor": pd.NaT,
        "available_date": pd.Timestamp("2026-05-01"), "available_basis": "vendor_filing"}]), first_seen="2026-07-25")
    fund.write_splits("X", pd.DataFrame({"date": [split], "ratio": [4.0]}))
    db = FlexData(str(tmp_path), show_progress=False)
    fields = ["close_raw", "market_cap"]
    span = dict(start="2026-06-08", end="2026-06-12", sync=False)
    for source in ("polygon", "ibkr"):
        alone = db.fundamentals(["X"], fields=fields, bar_source=source, **span)
        joined = db.get(["X"], source=source, realtime=False, fundamentals=fields, **span)
        for panel in (alone, joined):
            assert panel["close_raw"].tolist() == [40.0, 40.0, 10.0, 10.0, 10.0]
            assert panel["market_cap"].tolist() == [40_000.0] * 5


# ── profile + current-only refusal ─────────────────────────────────────

def test_profile_retrieval(tmp_path):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    prof = db.fundamental_profile(["AAPL"])
    assert not prof.empty
    assert "AAPL" in set(prof["symbol"])
    assert prof.iloc[0]["currency_code"] == "USD"


def test_current_only_field_refused_in_pit_read(tmp_path):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    with pytest.raises(ValueError, match="current-only"):
        db.fundamentals(["AAPL"], start="2024-06-03", end="2025-12-31",
                        fields=["sector"], sync=False)


# ── ranked-cache isolation ─────────────────────────────────────────────

def _ranked_spec():
    return {
        "kind": "ranked",
        "selector": {
            "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
            "top": 1,
            "rebalance": "1D",
            "asof_lag_sessions": 0,
            "eligibility": {"min_price": 1.0},
            "metric": {"kind": "rolling_share_volume", "lookback": 5,
                       "agg": "mean", "min_periods": 1},
        },
    }


def _cache_policy():
    return {"cache": True, "artifact": "final_output_panel",
            "chunk_freq": "YS", "warmup": "auto"}


def test_ranked_cache_isolation(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-06-03", periods=400, freq="B")
    for sym, vol, close in (("AAPL", 10_000.0, 190.5), ("MSFT", 1_000.0, 90.0)):
        df = pd.DataFrame({
            "time": dates, "symbol": sym,
            "open": close, "high": close, "low": close, "close": close,
            "volume": vol,
        })
        store.write_symbol("polygon", sym, df, "1d", False)
        store.write_symbol("polygon", sym, df, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    conn = FakeEodhdConnector(payloads={"AAPL": _load_fixture("synthetic_company.json")})
    _patch_connector(db, conn)
    db.download_fundamentals(["AAPL"])

    start = str(dates[0].date())
    end = str(dates[-1].date())
    common = dict(universe=_ranked_spec(),
                  universe_materialization=_cache_policy(),
                  start=start, end=end, timeframe="1d", adjusted=False,
                  membership="column", realtime=False, sync=False,
                  source="polygon")

    # (0) baseline cache key/manifest WITHOUT the fundamentals kwarg.
    _ = db.get(**common)
    cache_root = ranked_cache_root(tmp_path)
    keys_without = sorted(p.parent.name for p in cache_root.rglob("manifest.json"))

    # Inspect the cached ranks parquet: it must NOT carry fundamental columns.
    for data_path in cache_root.rglob("*.parquet"):
        cols = set(pd.read_parquet(data_path).columns)
        assert "pe_ttm" not in cols

    # (1) uncached-then-cached WITH fundamentals: first call builds, second hits.
    out1 = db.get(**common, fundamentals=["pe_ttm"])
    assert "pe_ttm" in out1.columns
    out2 = db.get(**common, fundamentals=["pe_ttm"])  # cache hit
    assert "pe_ttm" in out2.columns
    pd.testing.assert_frame_equal(out1, out2)

    # Still no fundamental columns inside the cache parquet.
    for data_path in cache_root.rglob("*.parquet"):
        cols = set(pd.read_parquet(data_path).columns)
        assert "pe_ttm" not in cols

    # (3) cache key/manifest identical whether or not fundamentals kwarg present.
    keys_with = sorted(p.parent.name for p in cache_root.rglob("manifest.json"))
    assert keys_with == keys_without


# ── clear_fundamentals ─────────────────────────────────────────────────

def test_clear_fundamentals_removes_subtrees_but_not_bars(tmp_path):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])
    fstore = FundamentalsStore(db.path, source="eodhd")
    assert fstore._statements_path("AAPL").exists()
    fund_dir = db.path / "eodhd" / "fundamentals"
    assert fund_dir.exists()

    # A bar file must survive.
    bar_before = list((db.path / "polygon").rglob("*.parquet"))
    assert bar_before

    db.clear_fundamentals(["AAPL"])
    assert not fstore._statements_path("AAPL").exists()
    assert not fstore._raw_path("AAPL").exists()
    assert not fstore._splits_path("AAPL").exists()
    assert not fstore._profile_path("AAPL").exists()
    assert fstore.get_state("AAPL") is None

    bar_after = list((db.path / "polygon").rglob("*.parquet"))
    assert bar_after == bar_before


# ── acceptance-6: no writes outside fundamentals/ + state ──────────────

def _tree(root: Path) -> set:
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def test_acceptance6_no_unexpected_writes(tmp_path):
    db, _ = _aapl_db(tmp_path)
    db.download_fundamentals(["AAPL"])  # populate before snapshot

    before = _tree(db.path)
    # A pure read with sync=False must not write any file.
    _ = db.fundamentals(["AAPL"], start="2024-06-03", end="2025-12-31",
                        fields=["pe_ttm"], sync=False)
    after_read = _tree(db.path)
    assert after_read == before

    # A fresh download for a new symbol writes ONLY under eodhd/fundamentals/
    # and the fundamentals_state.json (+ .lock), plus its per-file write locks under eodhd/.locks/.
    payload = _load_fixture("synthetic_company.json")
    db._get_connector = lambda source: FakeEodhdConnector(payloads={"MSFT": payload})
    db.download_fundamentals(["MSFT"])
    after_dl = _tree(db.path)
    new_files = after_dl - before
    for rel in new_files:
        assert rel.startswith(("eodhd/fundamentals/", "eodhd/fundamentals_state", "eodhd/.locks/")), rel
