"""Free S&P 500 membership from the community list, with a small hand-made copy of its file.

``FILES`` has the upstream shape (``ticker,start_date,end_date``, end = first day out).
``fetch`` is replaced, so no test touches the network. Bars are made up.
"""
import json
import logging

import pandas as pd
import pytest

from photondata import _sp500_community as community
from photondata import config
from photondata.core import FlexData
from photondata.storage import ParquetStore
from photondata.ticker_history import OPEN_END

FILES = {
    community.FILE: b"""ticker,start_date,end_date
AAPL,1996-01-02,
AGC,1996-01-02,2001-08-29
BRK.B,2010-02-16,
FB,2013-12-23,2022-06-09
LEHMQ,1998-01-12,2008-09-17
META,2022-06-09,
NEWN,2022-06-09,
OLD,2000-01-03,2022-06-08
OLDN,2015-01-02,2022-06-09
XYZ,2005-01-03,2022-06-08
XYZ,2024-03-18,
""",
    "LICENSE": b"MIT License (stand-in for the upstream licence text)\n",
}
WEEK = pd.bdate_range("2022-06-06", "2022-06-10")   # OLDN -> NEWN on 2022-06-09, XYZ out on 2022-06-08


@pytest.fixture
def fetches(monkeypatch):
    calls = []

    def fake_fetch(name, timeout=60.0):
        calls.append(name)
        return FILES[name]

    monkeypatch.setattr(community, "fetch", fake_fetch)
    return calls


@pytest.fixture
def no_network(monkeypatch):
    def refuse(name, timeout=60.0):
        raise AssertionError(f"network call for {name}")

    monkeypatch.setattr(community, "fetch", refuse)


@pytest.fixture
def no_eodhd_key(monkeypatch):
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    monkeypatch.setattr(config, "load_local_config", lambda: {})


def _bars(store, sym, dates=WEEK):
    df = pd.DataFrame({"time": dates, "symbol": sym, "open": 10.0, "high": 11.0, "low": 9.0,
                       "close": 10.5, "volume": 1000.0})
    for adjusted in (False, True):
        store.write_symbol("polygon", sym, df, "1d", adjusted)


def _week_db(tmp_path):
    store = ParquetStore(tmp_path)
    for sym in ("AAPL", "BRK.B", "META", "NEWN", "XYZ"):   # no OLDN prices: the source files it as NEWN
        _bars(store, sym)
    _bars(store, "OLD", WEEK[2:])                     # bars only after OLD left: another company's
    return FlexData(str(tmp_path), show_progress=False)


def _chain(old, new, rename_day):
    last_old = str((pd.Timestamp(rename_day) - pd.Timedelta(days=1)).date())
    return {new: [{"ticker": old, "start": None, "end": last_old, "origin": "alpaca"},
                  {"ticker": new, "start": rename_day, "end": None, "origin": "alpaca"}]}


def _intervals(events, symbol):
    rows = events[events["symbol"] == symbol].sort_values("start_date")
    return [(str(a.date()), str(b.date()) if b != OPEN_END else None)
            for a, b in zip(rows["start_date"], rows["end_date"])]


def _member(df, sym, day):
    return bool(df.loc[(pd.Timestamp(day), sym), "is_in_universe"])


# ── the file ──────────────────────────────────────────────────────────


def test_parse_turns_first_day_out_into_last_day_in():
    rows = community.parse(FILES[community.FILE])
    assert list(rows.columns) == ["ticker", "start_date", "end_date"]
    oldn = rows[rows["ticker"] == "OLDN"].iloc[0]
    assert oldn["start_date"] == pd.Timestamp("2015-01-02")
    assert oldn["end_date"] == pd.Timestamp("2022-06-08")      # file says 2022-06-09, NEWN's first day
    assert pd.isna(rows[rows["ticker"] == "AAPL"].iloc[0]["end_date"])   # still a member


def test_events_are_downloaded_once_with_the_licence(tmp_path, fetches):
    db = FlexData(str(tmp_path), show_progress=False)
    events = db.index_constituent_events("GSPC.INDX", provider="community")
    assert _intervals(events, "XYZ") == [("2005-01-03", "2022-06-07"), ("2024-03-18", None)]
    assert _intervals(events, "BRK.B") == [("2010-02-16", None)]
    assert _intervals(events, "LEHMQ") == [("1998-01-12", "2008-09-16")]   # bankrupt names keep the OTC ticker
    assert sorted(fetches) == ["LICENSE", community.FILE]

    folder = tmp_path / "indices" / "community"
    assert (folder / community.LICENSE_FILE).read_text().startswith("MIT License")
    meta = json.loads((folder / "GSPC.INDX.meta.json").read_text())
    assert meta["commit"] == community.COMMIT and meta["provider"] == "community"

    again = db.index_constituent_events("GSPC.INDX", provider="community")
    assert sorted(fetches) == ["LICENSE", community.FILE]          # served from the stored copy
    assert again[["symbol", "start_date", "end_date"]].equals(events[["symbol", "start_date", "end_date"]])


def test_offline_needs_the_stored_copy_and_never_downloads(tmp_path, monkeypatch, fetches):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="offline=True"):
        db.index_members("GSPC.INDX", as_of="2020-01-02", provider="community", offline=True)
    assert fetches == []
    db.index_constituent_events("GSPC.INDX", provider="community")
    monkeypatch.setattr(community, "fetch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    def members(day):
        return db.index_members("GSPC.INDX", as_of=day, provider="community", offline=True)

    assert members("2020-01-02") == ["AAPL", "BRK.B", "META", "OLD", "OLDN", "XYZ"]
    assert "OLDN" in members("2022-06-08") and "NEWN" not in members("2022-06-08")   # OLDN's last day
    assert "NEWN" in members("2022-06-09") and "OLDN" not in members("2022-06-09")


def test_a_copy_of_another_pinned_version_is_downloaded_again(tmp_path, monkeypatch, fetches):
    db = FlexData(str(tmp_path), show_progress=False)
    db.index_constituent_events("GSPC.INDX", provider="community")
    monkeypatch.setattr(community, "COMMIT", "0" * 40)
    db.index_constituent_events("GSPC.INDX", provider="community")
    assert fetches.count(community.FILE) == 2


def test_only_the_sp500(tmp_path, no_network):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="GSPC.INDX"):
        db.index_constituent_events("NDX.INDX", provider="community")


# ── ticker changes ────────────────────────────────────────────────────


def test_renamed_member_joins_its_new_ticker_with_a_rename_map(tmp_path, fetches):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_rename_map("alpaca", {**_chain("OLDN", "NEWN", "2022-06-09"),
                                          **_chain("AGC", "GRAB", "2021-12-02")})
    events = db.index_constituent_events("GSPC.INDX", provider="community")
    assert _intervals(events, "NEWN") == [("2015-01-02", None)]
    assert _intervals(events, "META") == [("2013-12-23", None)]   # FB -> META ships with the package
    assert "OLDN" not in set(events["symbol"]) and "FB" not in set(events["symbol"])
    # AGC left in 2001; the ticker a SPAC took in 2021 is another company: never relabelled.
    assert _intervals(events, "AGC") == [("1996-01-02", "2001-08-28")]
    assert "GRAB" not in set(events["symbol"])
    raw, _ = db._read_index_cache(provider="community", index="GSPC.INDX")
    assert {"FB", "OLDN"} <= set(raw["symbol"])                    # the stored copy keeps the list as published


def test_without_a_rename_map_the_old_ticker_stays(tmp_path, fetches):
    db = FlexData(str(tmp_path), show_progress=False)
    events = db.index_constituent_events("GSPC.INDX", provider="community")
    assert _intervals(events, "OLDN") == [("2015-01-02", "2022-06-08")]
    assert _intervals(events, "NEWN") == [("2022-06-09", None)]
    assert _intervals(events, "META") == [("2013-12-23", None)]


# ── universe reads ────────────────────────────────────────────────────


def test_sp500_without_eodhd_uses_the_free_list_and_reports_members_without_prices(
        tmp_path, fetches, no_eodhd_key, caplog):
    db = _week_db(tmp_path)
    caplog.set_level(logging.WARNING)
    df = db.get(universe="sp500", start="2022-06-06", end="2022-06-10", membership="column",
                realtime=False, sync=False, source="polygon")
    assert "community" in caplog.text and "approximate" in caplog.text
    assert set(df.index.get_level_values("symbol")) == {"AAPL", "BRK.B", "META", "NEWN", "OLD", "XYZ"}
    assert _member(df, "XYZ", "2022-06-07") and not _member(df, "XYZ", "2022-06-08")   # left the index
    assert not _member(df, "NEWN", "2022-06-08") and _member(df, "NEWN", "2022-06-09")
    assert _member(df, "META", "2022-06-06") and _member(df, "BRK.B", "2022-06-06")
    assert "OLDN" in df.attrs["_flexdata_failed_symbols"]         # listed member, no price file
    assert not df.xs("OLD", level="symbol")["is_in_universe"].any()
    # Listed members left out of the panel: no file (OLDN), no bar on a member day (OLD).
    assert df.attrs["universe_members_without_prices"] == ["OLD", "OLDN"]
    assert "2 of 7 listed members" in caplog.text

    members_only = db.get(universe="sp500", start="2022-06-06", end="2022-06-10", membership="filter",
                          realtime=False, sync=False, source="polygon")
    assert members_only["is_in_universe"].all()
    assert members_only.attrs["universe_members_without_prices"] == ["OLD", "OLDN"]


def test_sp500_with_a_rename_map_keeps_the_renamed_member(tmp_path, fetches, no_eodhd_key):
    db = _week_db(tmp_path)
    db._store.write_rename_map("alpaca", _chain("OLDN", "NEWN", "2022-06-09"))
    df = db.get(universe="sp500", start="2022-06-06", end="2022-06-10", membership="column",
                realtime=False, sync=False, source="polygon")
    assert _member(df, "NEWN", "2022-06-06")
    assert "OLDN" not in df.attrs.get("_flexdata_failed_symbols", {})
    assert df.attrs["universe_members_without_prices"] == ["OLD"]


def _fake_eodhd(db, monkeypatch, calls):
    def history(**_):
        calls.append("eodhd")
        return [{"Code": "AAPL", "StartDate": "2022-06-06", "EndDate": "2022-06-07"}]

    monkeypatch.setattr(db._get_connector("eodhd"), "get_constituents_history", history)


def test_sp500_with_an_eodhd_key_stays_on_eodhd(tmp_path, monkeypatch, no_network):
    monkeypatch.setenv("EODHD_API_KEY", "test")
    db = _week_db(tmp_path)
    calls = []
    _fake_eodhd(db, monkeypatch, calls)
    df = db.get(universe="sp500", start="2022-06-06", end="2022-06-10", membership="filter",
                realtime=False, sync=False, source="polygon")
    assert calls == ["eodhd"]
    # EODHD's EndDate is the first day out, stored as the last member day: AAPL is in on 06-06 only.
    assert set(df.index.get_level_values("symbol")) == {"AAPL"} and len(df) == 1


def test_sp500_with_stored_eodhd_history_stays_on_eodhd(tmp_path, monkeypatch, no_network, no_eodhd_key):
    db = _week_db(tmp_path)
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=pd.DataFrame({
        "symbol": ["AAPL"], "vendor_code": ["AAPL"],
        "start_date": [pd.Timestamp("2022-06-06")], "end_date": [pd.Timestamp("2022-06-07")]}))
    df = db.get(universe="sp500", start="2022-06-06", end="2022-06-10", membership="filter",
                realtime=False, sync=False, source="polygon")
    assert set(df.index.get_level_values("symbol")) == {"AAPL"} and len(df) == 2


def test_free_list_chosen_explicitly_even_with_a_key(tmp_path, monkeypatch, fetches):
    monkeypatch.setenv("EODHD_API_KEY", "test")
    db = _week_db(tmp_path)
    calls = []
    _fake_eodhd(db, monkeypatch, calls)
    df = db.get(universe="sp500", universe_provider="community", start="2022-06-06", end="2022-06-10",
                membership="column", realtime=False, sync=False, source="polygon")
    assert calls == []
    assert _member(df, "XYZ", "2022-06-07")


def test_nothing_is_dated_before_the_list_starts(tmp_path, monkeypatch, fetches):
    # The reviewed Paramount correction (SKYD from 1994) applies, but the list starts in 1996.
    monkeypatch.setitem(FILES, community.FILE, FILES[community.FILE] + b"PSKY,2025-08-08,\n")
    db = FlexData(str(tmp_path), show_progress=False)
    events = db.index_constituent_events("GSPC.INDX", provider="community")
    assert _intervals(events, "SKYD") == [("1996-01-02", None)]
    assert db.index_members("GSPC.INDX", as_of="1995-06-01", provider="community") == []


def test_the_shipped_rename_map_does_not_touch_eodhd_membership(tmp_path, no_network, no_eodhd_key):
    db = FlexData(str(tmp_path), show_progress=False)
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=pd.DataFrame({
        "symbol": ["FB"], "vendor_code": ["FB"],
        "start_date": [pd.Timestamp("2013-12-23")], "end_date": [pd.Timestamp("2022-06-20")]}))
    assert db.index_members("GSPC.INDX", as_of="2022-06-15", offline=True) == ["FB"]


def test_a_member_whose_days_have_no_bars_at_all_is_reported(tmp_path, monkeypatch, fetches, no_eodhd_key):
    # GONE is a member through Friday 2022-06-03; no stored bar of any symbol falls on that day.
    monkeypatch.setitem(FILES, community.FILE, FILES[community.FILE] + b"GONE,2020-01-02,2022-06-04\n")
    db = _week_db(tmp_path)
    df = db.get(universe="sp500", start="2022-06-03", end="2022-06-10", membership="filter",
                realtime=False, sync=False, source="polygon")
    assert "GONE" in df.attrs["universe_members_without_prices"]


def test_index_functions_never_fall_back(tmp_path, monkeypatch, no_network, no_eodhd_key):
    # Only the universe="sp500" shorthand falls back; index_* calls (as live code makes them,
    # offline from the stored EODHD history) stay on EODHD even with no key and no history.
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="offline=True"):
        db.index_membership("GSPC.INDX", dates=["2022-06-06"], offline=True, cache=True, refresh=False)
    with pytest.raises(ValueError, match="offline=True"):
        db.index_members("GSPC.INDX", as_of="2022-06-06", offline=True)


@pytest.mark.parametrize("membership", ["column", "filter"])
def test_an_empty_panel_still_names_the_listed_members(tmp_path, fetches, no_eodhd_key, membership):
    db = _week_db(tmp_path)                       # bars only 2022-06-06 .. 2022-06-10
    df = db.get(universe="sp500", start="2022-06-13", end="2022-06-17", membership=membership,
                realtime=False, sync=False, source="polygon")
    assert df.empty
    assert df.attrs["universe_members_without_prices"] == ["AAPL", "BRK.B", "META", "NEWN"]


def test_a_timestamp_end_does_not_report_members_joining_after_it(tmp_path, fetches, no_eodhd_key):
    db = _week_db(tmp_path)
    df = db.get(universe="sp500", start="2022-06-06", end="2022-06-09 00:00:00", membership="column",
                realtime=False, sync=False, source="polygon")
    assert pd.Timestamp("2022-06-09") not in set(df.index.get_level_values("time"))
    assert df.attrs["universe_members_without_prices"] == ["OLD", "OLDN"]     # not NEWN, which joins 06-09
