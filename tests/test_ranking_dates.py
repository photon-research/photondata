"""Which stored dates a ranking may use, and how much history it reads before `start`."""
import logging

import pandas as pd
import pytest

from photondata.core import FlexData
from photondata.sessions import is_us_equity_trading_day
from photondata.storage import ParquetStore

NAMES = [f"S{c}" for c in "ABCDEFGH"]


def _seed(root, bars, source="alpaca", cheap=()):
    """bars: symbol -> {date: volume}. Volume ranks the names; the price is 10, on a `cheap` day 0.5."""
    store = ParquetStore(root)
    for symbol, volumes in bars.items():
        df = pd.DataFrame({"time": pd.DatetimeIndex(volumes), "symbol": symbol, "open": 10.0, "high": 10.0,
                           "low": 10.0, "close": 10.0, "volume": [float(v) for v in volumes.values()]})
        df.loc[df["time"].isin(cheap), "close"] = 0.5
        for adjusted in (False, True):
            store.write_symbol(source, symbol, df, "1d", adjusted)
    return FlexData(str(root), show_progress=False)


def _bars(dates, thin=(), thin_names=1):
    """Volume falls from SA to SH. On a `thin` date only the last `thin_names` of the list have a bar."""
    return {s: {d: 1000 - i for d in dates if d not in thin or i >= len(NAMES) - thin_names}
            for i, s in enumerate(NAMES)}


def _members(db, lag, top=3, window=5, start=None, end=None):
    """date -> members of the ranked read."""
    out = db.get(universe={"kind": "ranked", "selector": {
        "input": {"source": "alpaca", "timeframe": "1d", "adjusted": False}, "top": top, "asof_lag_sessions": lag,
        "metric": {"kind": "rolling_share_volume", "lookback": window, "agg": "mean", "min_periods": 1}}},
        start=start, end=end, membership="column", realtime=False, sync=False, source="alpaca")
    out = out[out["is_in_universe"]].reset_index()
    return out.groupby("time")["symbol"].apply(list).to_dict()


def _universe(db, **kw):
    out = db.universe(method="mean", by="volume", realtime=False, **{"window": 5, "source": "alpaca", **kw})
    return out.reset_index().groupby("time")["symbol"].apply(list).to_dict()


def test_a_bar_on_a_closed_day_is_no_ranking_day_and_no_ranking_input(tmp_path):
    # Vendors carry bars on closed days: Thanksgiving, a Saturday, and the 2018-12-05 day of mourning.
    closed = [pd.Timestamp(d) for d in ("2018-11-22", "2018-12-01", "2018-12-05")]
    days = pd.bdate_range("2018-11-12", "2018-12-07").union(closed)
    bars = _bars(days, thin=closed)
    bars["SH"].update({d: 1e6 for d in closed})   # counted, these bars would make SH the leader for days
    db = _seed(tmp_path, bars)

    sessions = days.difference(closed)
    members = _members(db, lag=1)
    assert members == {d: ["SA", "SB", "SC"] for d in sessions[1:]}   # half day 2018-11-23 included
    assert _universe(db, top=3) == {d: ["SA", "SB", "SC"] for d in sessions}
    assert db.top_symbols_by_volume(top=3, window=5, source="alpaca", as_of="2018-12-05") == ["SA", "SB", "SC"]
    diag = db.universe_diagnostics(universe={"kind": "ranked", "top": 3, "asof_lag_sessions": 1}, source="alpaca")
    assert diag["time"].tolist() == list(sessions[1:])


@pytest.mark.parametrize("source, days", [
    ("binance/crypto", pd.date_range("2024-03-01", periods=12)),        # weekends trade
    ("databento/futures", pd.date_range("2024-03-26", "2024-04-02")),   # own calendar over Good Friday
    ("eodhd/lse", pd.DatetimeIndex(["2024-07-03", "2024-07-04", "2024-07-05"])),
    ("eodhd", pd.bdate_range("1999-11-22", "2000-01-05")),              # the session table starts in 2000
])
def test_other_calendars_and_dates_before_the_session_table_stay(tmp_path, source, days):
    db = _seed(tmp_path, _bars(days), source=source)
    assert list(_universe(db, source=source, top=3)) == list(days)


def test_a_thin_day_takes_the_list_of_the_last_full_day(tmp_path, caplog):
    # Partial refreshes: only SG and SH have a bar on one older day and on the two newest.
    days = pd.bdate_range("2024-06-03", "2024-06-14")
    thin = [pd.Timestamp("2024-06-05"), *days[-2:]]
    db = _seed(tmp_path, _bars(days, thin=thin, thin_names=2))

    with caplog.at_level(logging.WARNING, logger="flexdata"):
        assert _universe(db, top=3) == {d: ["SA", "SB", "SC"] for d in days.difference(thin)}
    assert "3 day(s)" in caplog.text and "2024-06-14 with 2" in caplog.text
    assert _universe(db, top=3, include=["SH"])[days[-3]] == ["SA", "SB", "SC", "SH"]
    assert max(_universe(db, top=3, include=["SH"])) == days[-3]
    assert db.top_symbols_by_volume(top=3, window=5, source="alpaca") == ["SA", "SB", "SC"]

    # Ranked reads keep the thin days. Of the full day's top 7 only SG has a bar there; SH is no member.
    for lag in (0, 1):
        assert _members(db, lag, top=7) == {d: ["SG"] if d in thin else NAMES[:7] for d in days[lag:]}


def test_futures_keep_every_stored_day(tmp_path):
    dates = pd.bdate_range("2024-03-04", periods=6)
    db = _seed(tmp_path, _bars(dates, thin=[dates[3]], thin_names=2), source="databento/futures")
    assert _universe(db, top=3, source="databento/futures")[dates[3]] == ["SG", "SH"]


def test_the_list_of_a_day_never_depends_on_later_days(tmp_path):
    # Refreshes that shrink and recover: a live read on each day must match the same day read later as history.
    days = pd.bdate_range("2024-05-01", "2024-06-28")
    thin = [days[3], days[9], days[10], *days[-22:]]   # the last run outlasts the 20 sessions looked at
    db = _seed(tmp_path, _bars(days, thin=thin, thin_names=3))
    for lag in (0, 1):
        history = _members(db, lag, top=6)
        for day in days[lag:]:
            assert _members(db, lag, top=6, end=str(day.date())).get(day) == history.get(day), day


def test_a_thin_day_after_a_full_day_without_members_has_none(tmp_path):
    # On the last full day every price is under min_price (1.0). The list of the day before must not come back.
    days = pd.bdate_range("2024-06-03", "2024-06-07")
    db = _seed(tmp_path, _bars(days, thin=days[-1:], thin_names=2), cheap=days[-2:-1])
    assert list(_members(db, lag=0, top=8)) == list(days[:-2])


def test_a_read_that_starts_on_a_thin_day_sees_the_full_day_before(tmp_path):
    days = pd.bdate_range("2024-06-03", "2024-06-14")
    db = _seed(tmp_path, _bars(days, thin=days[-1:], thin_names=2))
    assert _members(db, lag=0, top=7, window=1, start=days[-1]) == {days[-1]: ["SG"]}
    kw = dict(top=3, window=1, source="alpaca")
    assert db.top_symbols_by_volume(start=days[-1], **kw) == ["SA", "SB", "SC"]
    assert db.top_symbols_by_volume(start="2024-06-17", **kw) == []   # no stored day from there on
    assert _universe(db, start=days[-1], **kw) == {}


def test_thin_is_judged_on_the_names_that_can_be_ranked(tmp_path):
    # Only the two ETFs are refreshed daily. For an ETF ranking the newest day is complete.
    days = pd.bdate_range("2024-06-03", "2024-06-14")
    db = _seed(tmp_path, _bars(days, thin=days[-1:], thin_names=2))
    db._store.write_tickers("alpaca", pd.DataFrame(
        {"ticker": NAMES, "type": ["CS"] * 6 + ["ETF"] * 2, "active": True}))
    kw = dict(top=8, asset_metadata_source="alpaca")
    assert list(_universe(db, asset_types=["ETF"], **kw))[-1] == days[-1]
    assert list(_universe(db, asset_types=["CS"], **kw))[-1] == days[-2]


def test_universe_ranks_its_first_day_on_the_full_window(tmp_path):
    # SH has one huge day right at `start`; over the whole window it is a small name.
    days = pd.DatetimeIndex([d for d in pd.bdate_range("2022-12-01", "2024-06-28") if is_us_equity_trading_day(d)])
    start = pd.Timestamp("2024-06-03")
    bars = _bars(days)
    bars["SH"] = {d: 1500 if d == start else 1 for d in days}
    db = _seed(tmp_path, bars)

    for kw in ({}, {"min_history_sessions": 252}):   # a year of history, with its holidays
        whole = _universe(db, top=1, window=20, **kw)
        assert whole[start] == ["SA"]
        assert _universe(db, top=1, window=20, start=start, **kw) == {d: v for d, v in whole.items() if d >= start}
