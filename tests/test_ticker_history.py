"""Ticker changes and reuse with hand-written actions and synthetic Alpaca-format bars.

The actions model real ticker changes so the tests can also exercise the
shipped overrides. All bar prices and volumes are made up.
"""
import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from photondata import ticker_history as th
from photondata.connectors.alpaca import AlpacaConnector
from photondata.connectors.polygon import PolygonConnector
from photondata.core import FlexData
from photondata.storage import ParquetStore

ACTIONS = {
    "name_changes": [
        {"old_symbol": old, "new_symbol": new, "process_date": day}
        for old, new, day in (
            ("CBS", "VIAC", "2020-02-13"),
            ("IR", "TT", "2020-03-02"),
            ("GDI", "IR", "2020-03-02"),
            ("META", "METV", "2022-01-31"),
            ("VIAC", "PARA", "2022-02-17"),
            ("FB", "META", "2022-06-09"),
            ("VII", "BNZI", "2023-12-15"),
            ("GPS", "GAP", "2024-08-22"),
            ("BNZI", "PARA", "2026-08-07"),
            ("PSKY", "SKYD", "2026-10-06"),
        )
    ],
    "stock_mergers": [{"acquiree_symbol": "PARA", "effective_date": "2025-08-07"}],
}
OPEN = th.OPEN_END


@pytest.fixture
def no_overrides(monkeypatch):
    """Isolate the automatic rules from the shipped override file."""
    monkeypatch.setattr(th, "load_overrides",
                        lambda: {"symbols": {}, "reuse": {}, "membership": {}, "jumps": {}})


def _events(rows):
    return pd.DataFrame([
        {"symbol": s, "vendor_code": s, "start_date": pd.Timestamp(a), "end_date": pd.Timestamp(b),
         "name": n, "is_active_now": int(pd.Timestamp(b) == OPEN), "is_delisted": 0}
        for s, a, b, n in rows
    ])


VENDOR_ROWS = [
    ("PSKY", "1994-09-30", OPEN, "Paramount Skydance"),   # vendor still lists the old ticker
    ("META", "2013-12-23", OPEN, "Meta Platforms"),       # META was an ETF ticker until 2022-01-31
    ("IR", "1900-01-01", OPEN, "Ingersoll Rand"),         # IR -> TT and GDI -> IR on one day
    ("GPS", "1900-01-01", "2022-02-03", "Gap"),           # left the index before GPS -> GAP
    ("AAPL", "1982-11-30", OPEN, "Apple"),
    ("PARA", "1900-01-01", OPEN, "Banzai International"),  # the vendor follows the reused ticker
]


# ── provider corporate actions -> rename chains ───────────────────────


def test_rename_chain_follows_one_company():
    ren = th.derive_provider_renames(ACTIONS)
    assert [(s["ticker"], s["start"], s["end"]) for s in ren["SKYD"]] == [
        ("PSKY", None, "2026-10-05"), ("SKYD", "2026-10-06", None)]
    assert [s["ticker"] for s in ren["PARA"]] == ["VII", "BNZI", "PARA"]  # Banzai
    assert all(s["origin"] == "alpaca" for chain in ren.values() for s in chain)
    # Paramount (CBS -> VIAC -> PARA) left through the 2025 merger: no current chain.
    assert not any(s["ticker"] == "VIAC" for chain in ren.values() for s in chain)


def test_same_day_ticker_swap_and_reused_old_ticker():
    ren = th.derive_provider_renames(ACTIONS)
    assert [s["ticker"] for s in ren["IR"]] == ["GDI", "IR"]          # Gardner Denver took IR
    assert ren["TT"][0]["ticker"] == "IR" and ren["TT"][0]["reused_from"] == "2020-03-02"
    assert ren["METV"][0]["ticker"] == "META" and ren["METV"][0]["reused_from"] == "2022-06-09"
    assert "reused_from" not in ren["META"][0]                          # FB was not reused


def test_relevant_symbol_filter():
    ren = th.derive_provider_renames(ACTIONS, symbols={"PSKY"})
    assert set(ren) == {"SKYD"}


def test_provider_entries_replace_only_provider_entries():
    manual = [{"ticker": "FB", "start": None, "end": "2022-06-08"},
              {"ticker": "META", "start": "2022-06-09", "end": None}]
    stale = [{"ticker": "OLD", "start": None, "end": "2020-01-01", "origin": "alpaca"},
             {"ticker": "NEW", "start": "2020-01-02", "end": None, "origin": "alpaca"}]
    derived = th.derive_provider_renames(ACTIONS, symbols={"PSKY", "FB"})
    merged = th.merge_provider_entries({"META": manual, "NEW": stale}, derived, "alpaca")
    assert merged["META"] == manual          # hand-written entry wins
    assert "NEW" not in merged               # stale provider entry replaced
    assert merged["SKYD"] == derived["SKYD"]


# ── membership translation ────────────────────────────────────────────


def test_membership_relabels_only_vendor_lag(no_overrides):
    events = _events(VENDOR_ROWS)
    aliases = th.membership_aliases([th.derive_provider_renames(ACTIONS)])
    out = th.translate_index_events(events, aliases)
    assert list(out["symbol"]) == ["SKYD", "META", "IR", "GPS", "AAPL", "PARA"]
    assert out.drop(columns="symbol").equals(events.drop(columns="symbol"))


def test_point_in_time_list_relabels_a_row_that_ends_at_the_rename(no_overrides):
    events = _events([
        ("FB", "2013-12-23", "2022-06-08", "Meta"),   # listed as FB until the day before FB -> META
        ("GPS", "1900-01-01", "2022-02-03", "Gap"),    # left the index long before GPS -> GAP
    ])
    aliases = th.membership_aliases([th.derive_provider_renames(ACTIONS)])
    assert list(th.translate_index_events(events, aliases)["symbol"]) == ["FB", "GPS"]
    out = th.translate_index_events(events, aliases, ends_at_rename=True)
    assert list(out["symbol"]) == ["META", "GPS"]


def test_no_change_without_aliases_or_corrections():
    events = _events(VENDOR_ROWS)
    assert th.translate_index_events(events, {}, None) is events


def test_shipped_overrides_settle_paramount():
    events = _events(VENDOR_ROWS + [("PSKY", "2026-10-06", "2026-10-15", "Paramount Skydance")])
    aliases = th.membership_aliases([th.derive_provider_renames(ACTIONS)])
    corrections = th.load_overrides()["membership"]["GSPC.INDX"]
    out = th.translate_index_events(events, aliases, corrections)
    para = out[out["symbol"].isin(["PARA", "PSKY", "SKYD"])]
    assert para[["symbol", "start_date", "end_date"]].values.tolist() == [
        ["SKYD", pd.Timestamp("1994-09-30"), OPEN]]
    assert set(out["symbol"]) == {"SKYD", "META", "IR", "GPS", "AAPL"}


def test_override_file_is_valid():
    ov = th.load_overrides()
    assert [s["ticker"] for s in ov["symbols"]["SKYD"]["history"]] == [
        "CBS", "VIAC", "PARA", "PSKY", "SKYD"]
    assert ov["reuse"]["PARA"]["current"]["start"] == "2025-08-07"
    assert th.OPEN_END == FlexData._INDEX_OPEN_END
    # Polygon files other companies under MS and WM before 2006 and 2009; EODHD keeps
    # Morgan Stanley's and Waste Management's own history there.
    assert {"MS", "WM"} <= set(th.reuse_overrides("polygon"))
    assert not {"MS", "WM"} & set(th.reuse_overrides("eodhd"))
    assert not {"MS", "WM"} & set(th.reuse_overrides("alpaca"))
    assert "SITC" in th.reuse_overrides("alpaca") and "SITC" not in th.reuse_overrides("eodhd")
    assert {"BHVN", "POM", "SSP", "PARA"} <= set(th.reuse_overrides("eodhd"))
    assert ov["jumps"]["LEH"][0]["date"] == "2008-09-15"


@pytest.mark.parametrize("bad", [
    {"jumps": {"LEH": [{"date": "2008-09-15"}]}},                         # no reason
    {"reuse": {"MS": {"current": {"start": "2006-01-17"}, "prior": [], "sources": "polygon"}}},
])
def test_override_file_rejects_malformed_entries(tmp_path, monkeypatch, bad):
    path = tmp_path / "ticker_overrides.json"
    path.write_text(json.dumps(bad))
    monkeypatch.setattr(th, "OVERRIDES_PATH", path)
    th.load_overrides.cache_clear()
    try:
        with pytest.raises(ValueError):
            th.load_overrides()
    finally:
        th.load_overrides.cache_clear()


# ── FlexData integration ──────────────────────────────────────────────


def _store_bars(store, source, symbol, dates, closes, adjusted_too=True):
    df = pd.DataFrame({"time": pd.DatetimeIndex(dates), "symbol": symbol, "open": closes,
                       "high": closes, "low": closes, "close": closes, "volume": 1000.0})
    for adj in ((False, True) if adjusted_too else (False,)):
        store.write_symbol(source, symbol, df, "1d", adj)


def test_sync_ticker_changes_feeds_rename_map_and_membership(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    _store_bars(store, "alpaca", "PSKY", ["2026-10-01"], [10.0])
    store.write_state("alpaca", {"PSKY": {"1d": {"raw": {"start": "2026-10-01", "end": "2026-10-01"}}}})
    db = FlexData(str(tmp_path), show_progress=False)
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=_events(VENDOR_ROWS))
    connector = db._get_connector("alpaca")
    monkeypatch.setattr(connector, "fetch_ticker_actions", lambda start, end: ACTIONS, raising=False)

    first = db.sync_ticker_changes("alpaca")
    assert first["changed"] and "SKYD" in first["added"]
    rmap = db._store.read_rename_map("alpaca")
    assert {"QQQ", "META", "SKYD"} <= set(rmap)                 # shipped manual entries kept
    assert "origin" not in rmap["META"][0]
    assert db.sync_ticker_changes("alpaca")["changed"] is False  # idempotent

    members = db.index_members("GSPC.INDX", as_of="2026-10-13", offline=True)
    assert "SKYD" in members and "PSKY" not in members and "PARA" not in members
    raw, _ = db._read_index_cache(provider="eodhd", index="GSPC.INDX")
    assert "PSKY" in set(raw["symbol"]) and "PARA" in set(raw["symbol"])  # cache keeps vendor rows


def test_refresh_adjusted_runs_ticker_sync_for_source_wide_refresh(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    _store_bars(store, "alpaca", "AAPL", ["2026-10-01"], [10.0])
    store.write_state("alpaca", {"AAPL": {"1d": {"adjusted": {"start": "2026-10-01", "end": "2026-10-01"}}}})
    db = FlexData(str(tmp_path), show_progress=False)
    calls = []
    monkeypatch.setattr(db, "sync_ticker_changes", lambda source: calls.append(source) or {"status": "ok"})
    monkeypatch.setattr(db, "_diff_detect_changed_symbols", lambda *a, **k: [])
    result = db.refresh_adjusted(sources="alpaca", force=True)
    assert calls == ["alpaca"] and result["alpaca"]["ticker_changes"] == {"status": "ok"}
    db.refresh_adjusted(sources="alpaca", symbols=["AAPL"], force=True)
    assert calls == ["alpaca"]  # a symbol subset is not source-wide maintenance


def test_override_reuse_serves_only_current_company(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2025-08-01", "2025-08-12")
    _store_bars(store, "polygon", "PARA", dates, np.linspace(11, 12, len(dates)))
    _store_bars(store, "polygon", "AAPL", dates, np.linspace(200, 201, len(dates)))
    db = FlexData(str(tmp_path), show_progress=False)
    para = db.get("PARA", source="polygon", sync=False, realtime=False)
    assert para.index.min() == pd.Timestamp("2025-08-07")
    prior = db.get("PARA@1", source="polygon", sync=False, realtime=False)
    assert prior.index.max() == pd.Timestamp("2025-08-06")
    assert len(db.get("AAPL", source="polygon", sync=False, realtime=False)) == len(dates)


def test_source_scoped_reuse_cuts_only_that_source(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2005-12-12", "2006-01-20")
    for source in ("polygon", "eodhd"):
        _store_bars(store, source, "MS", dates, np.linspace(50, 51, len(dates)))
    monkeypatch.setattr(th, "load_overrides", lambda: {
        "symbols": {}, "membership": {}, "jumps": {},
        "reuse": {"MS": {"sources": ["polygon"], "current": {"name": "Morgan Stanley", "start": "2006-01-17"},
                         "prior": [{"name": "other", "end": "2005-12-16"}]}}})
    db = FlexData(str(tmp_path), show_progress=False)
    poly = db.get(["MS"], source="polygon", sync=False, realtime=False, stack=True)
    assert poly.index.get_level_values("time").min() == pd.Timestamp("2006-01-17")
    eod = db.get(["MS"], source="eodhd", sync=False, realtime=False, stack=True)
    assert len(eod) == len(dates)


# ── composing a reviewed history ──────────────────────────────────────


def _barset(symbol, start, end, close):
    dates = pd.bdate_range(start, end, tz="America/New_York").tz_convert("UTC")
    frame = pd.DataFrame({
        "symbol": symbol, "timestamp": dates, "open": close - 0.1,
        "high": close + 0.3, "low": close - 0.3, "close": close,
        "volume": 10_000, "vwap": close, "trade_count": 100,
    })
    barset = MagicMock()
    barset.df = frame.set_index(["symbol", "timestamp"])
    return barset


def _fake_client(requests_seen):
    bars = {
        ("PARA", "2025-08-06", "raw"): ("2025-07-30", "2025-08-06", 10.0),
        ("PARA", "2025-08-06", "all"): ("2025-07-30", "2025-08-06", 8.0),
        ("PSKY", "2026-10-05", "raw"): ("2025-08-07", "2025-08-13", 12.0),
        ("PSKY", "2026-10-05", "all"): ("2025-08-07", "2025-08-13", 11.0),
        ("PARA", "", "raw"): ("2025-07-30", "2025-08-13", 3.0),
    }

    def get_stock_bars(req):
        symbol = req.symbol_or_symbols
        symbol = symbol[0] if isinstance(symbol, list) else symbol
        asof = req.asof or ""
        adj = "raw" if str(req.adjustment).lower().endswith("raw") else "all"
        key = (symbol, asof, adj)
        requests_seen.append(key)
        return _barset(symbol, *bars[key])

    client = MagicMock()
    client.get_stock_bars.side_effect = get_stock_bars
    return client


def test_alpaca_composes_paramount_under_current_ticker():
    c = AlpacaConnector(api_key="x", secret_key="y")
    seen = []
    c._data_client = _fake_client(seen)
    adj = c.download_bars("SKYD", "1d", "2025-07-30", "2025-08-13", True)
    raw = c.download_bars("SKYD", "1d", "2025-07-30", "2025-08-13", False)
    assert ("PARA", "2025-08-06", "all") in seen and ("PSKY", "2026-10-05", "raw") in seen
    assert set(adj["symbol"]) == {"SKYD"} and len(adj) == 11
    # Raw: one price level per synthetic Paramount segment.
    assert raw.loc[raw["time"] == "2025-08-06", "close"].item() == 10.0
    assert raw.loc[raw["time"] == "2025-08-07", "close"].item() == 12.0
    # Adjusted: older segment rescaled so the boundary return equals the raw one.
    adj_ret = adj["close"].iloc[5:7].pct_change().iloc[-1]
    raw_ret = raw["close"].iloc[5:7].pct_change().iloc[-1]
    assert adj_ret == pytest.approx(raw_ret)
    assert adj.loc[adj["time"] == "2025-08-07", "close"].item() == 11.0  # newest basis unchanged


def test_alpaca_normal_symbols_unchanged():
    c = AlpacaConnector(api_key="x", secret_key="y")
    seen = []
    c._data_client = _fake_client(seen)
    banzai = c.download_bars("PARA", "1d", "2025-07-30", "2025-08-13", False)
    assert seen == [("PARA", "", "raw")]                      # one request, no asof
    assert banzai.loc[banzai["time"] == "2025-08-06", "close"].item() == 3.0


def test_alpaca_multi_routes_only_history_symbols():
    c = AlpacaConnector(api_key="x", secret_key="y")
    seen = []
    c._data_client = _fake_client(seen)
    out = c.download_bars_multi(["PARA", "SKYD"], "1d", "2025-07-30", "2025-08-13", adjusted=False)
    assert seen.count(("PARA", "", "raw")) == 1 and ("PARA", "2025-08-06", "raw") in seen
    assert out.groupby("symbol").size().to_dict() == {"PARA": 11, "SKYD": 11}


def test_incremental_update_inside_current_segment_is_a_plain_request():
    assert th.download_plan("SKYD", "1d", "2026-10-07", "2026-10-12") is None
    assert th.download_plan("AAPL", "1d", "2020-01-01", "2026-10-12") is None
    assert th.download_plan("SKYD", "5m", "2020-01-01", "2026-10-12") is None


def _frame(symbol, dates, closes):
    return pd.DataFrame({"time": pd.DatetimeIndex(dates), "symbol": symbol, "close": closes,
                         "open": closes, "volume": 100.0})


def test_compose_refuses_failed_segment_and_implausible_boundary():
    plan = [{"ticker": "OLD", "start": None, "end": pd.Timestamp("2020-01-02"), "asof": "2020-01-02"},
            {"ticker": "NEW", "start": pd.Timestamp("2020-01-03"), "end": None, "asof": None}]

    def failing(seg, adj):
        if seg["ticker"] == "OLD":
            out = pd.DataFrame()
            out.attrs["_flexdata_failed_symbols"] = {"OLD": "HTTP 500"}
            return out
        return _frame("NEW", ["2020-01-03"], [10.0])

    out = th.compose_segments("NEW", plan, False, failing)
    assert out.empty and "HTTP 500" in out.attrs["_flexdata_failed_symbols"]["NEW"]

    def jump(seg, adj):
        if seg["ticker"] == "OLD":
            return _frame("OLD", ["2020-01-02"], [1000.0])
        return _frame("NEW", ["2020-01-03"], [10.0])

    out = th.compose_segments("NEW", plan, False, jump)
    assert out.empty and "0.01x across the boundary" in out.attrs["_flexdata_failed_symbols"]["NEW"]


def test_polygon_composes_by_ticker_in_use():
    c = PolygonConnector(api_key="x")
    seen = []

    def chunk(symbol, timespan, multiplier, start_date, end_date, adjusted):
        seen.append(symbol)
        prices = {"PARA": [(pd.Timestamp("2025-08-06"), 10.0)],
                  "PSKY": [(pd.Timestamp("2025-08-07"), 12.0)]}.get(symbol, [])
        return [{"t": int(t.tz_localize("US/Eastern").timestamp() * 1000), "o": p, "h": p, "l": p,
                 "c": p, "v": 1.0} for t, p in prices if start_date <= t.date() <= end_date]

    c._download_chunk = chunk
    out = c.download_bars("SKYD", "1d", "2025-08-01", "2025-08-08", False)
    assert seen == ["PARA", "PSKY"]
    assert out[["symbol", "close"]].values.tolist() == [["SKYD", 10.0], ["SKYD", 12.0]]


# ── data-sanity backstop for index panels ─────────────────────────────


def test_universe_drops_member_with_tenfold_jump(tmp_path, monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test")   # universe="sp500" reads EODHD only with a key
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2021-01-04", periods=10)
    good = np.linspace(100, 110, 10)
    jump_in = np.r_[np.full(5, 0.5), np.full(5, 50.0)]   # inside membership
    jump_out = np.r_[np.full(8, 40.0), np.full(2, 0.4)]  # after membership ended
    _store_bars(store, "polygon", "GOOD", dates, good)
    _store_bars(store, "polygon", "JIN", dates, jump_in)
    _store_bars(store, "polygon", "JOUT", dates, jump_out)
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda **_: [
        {"Code": "GOOD", "StartDate": "2021-01-04", "EndDate": "2021-01-15"},
        {"Code": "JIN", "StartDate": "2021-01-04", "EndDate": "2021-01-15"},
        {"Code": "JOUT", "StartDate": "2021-01-04", "EndDate": "2021-01-12"},
    ])
    df = db.get(universe="sp500", start="2021-01-04", end="2021-01-15", membership="column",
                realtime=False, sync=False, source="polygon")
    assert set(df.index.get_level_values("symbol")) == {"GOOD", "JOUT"}
    assert "JIN" in df.attrs["_flexdata_failed_symbols"]
    assert "100x" in df.attrs["_flexdata_failed_symbols"]["JIN"]
    alone = db.get("GOOD", start="2021-01-04", end="2021-01-15", source="polygon",
                   realtime=False, sync=False)
    assert np.allclose(df.xs("GOOD", level="symbol")["close"], alone["close"])


def test_backstop_serves_reviewed_crash_only_on_its_day(monkeypatch):
    dates = pd.bdate_range("2008-09-08", periods=6)
    close = {"LEH": [7.8, 7.3, 4.2, 3.6, 3.65, 0.21],    # bankruptcy filing on 2008-09-15
             "XYZ": [7.8, 7.3, 4.2, 3.6, 3.65, 0.21]}    # same move, not reviewed
    rows = [(d, s, c) for s, cs in close.items() for d, c in zip(dates, cs)]
    df = pd.DataFrame(rows, columns=["time", "symbol", "close"]).set_index(["time", "symbol"])
    df["member"] = True
    jumps = {"LEH": [{"date": "2008-09-15", "reason": "Chapter 11"}]}
    monkeypatch.setattr(th, "load_overrides",
                        lambda: {"symbols": {}, "reuse": {}, "membership": {}, "jumps": jumps})
    assert set(th.member_discontinuities(df, "member")) == {"XYZ"}
    jumps["LEH"][0]["date"] = "2008-09-12"   # another day: the backstop still drops it
    assert set(th.member_discontinuities(df, "member")) == {"LEH", "XYZ"}
