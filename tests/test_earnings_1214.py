"""Earnings dates from Yahoo: one file per symbol, the last good copy kept, a fake fetcher only."""
import pandas as pd
import pytest

import photondata as fd


TODAY = pd.Timestamp("2026-12-14")


def yahoo(*rows):
    """A frame shaped like yfinance ``get_earnings_dates``: (New York time, estimate, reported)."""
    index = pd.DatetimeIndex([pd.Timestamp(t, tz="America/New_York") for t, _, _ in rows],
                             name="Earnings Date")
    return pd.DataFrame({"EPS Estimate": [e for _, e, _ in rows],
                         "Reported EPS": [r for _, _, r in rows],
                         "Surprise(%)": [None if r is None else 1.0 for _, _, r in rows]},
                        index=index)


class Fetcher:
    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    def __call__(self, symbol, limit):
        self.asked.append((symbol, limit))
        answer = self.answers[symbol]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def db(tmp_path):
    return fd.open(tmp_path)


def test_public_api_exists():
    assert hasattr(fd, "update_earnings")
    assert hasattr(fd, "earnings")


def test_rows_keep_the_day_and_the_side_of_the_session(db):
    fetch = Fetcher({"AAPL": yahoo(("2027-01-28 16:00", 2.9, None), ("2026-11-02 16:30", 1.98, 2.10)),
                     "JPM": yahoo(("2027-01-14 08:00", 5.8, None)),
                     "XYZ": yahoo(("2027-01-20 12:00", 1.0, None))})
    out = db.update_earnings(["AAPL", "JPM", "XYZ"], today=TODAY, fetch=fetch)
    assert out["failed"] == {}
    got = db.earnings()
    row = got[(got.symbol == "AAPL") & (got.report_date == pd.Timestamp("2026-11-02"))].iloc[0]
    assert row.before_after_market == "AfterMarket"
    assert row.eps_actual == 2.10 and row.eps_estimate == 1.98
    assert row.time == pd.Timestamp("2026-11-02 21:30", tz="UTC")
    assert got.loc[got.symbol == "JPM", "before_after_market"].tolist() == ["BeforeMarket"]
    # A time inside the session says neither side: left empty, never guessed.
    assert got.loc[got.symbol == "XYZ", "before_after_market"].tolist() == [""]


def test_a_failed_or_empty_fetch_keeps_the_last_good_rows(db):
    db.update_earnings(["AAPL", "MSFT"], today=TODAY,
                       fetch=Fetcher({"AAPL": yahoo(("2027-01-28 16:00", 2.9, None)),
                                      "MSFT": yahoo(("2027-01-27 16:00", 3.1, None))}))
    out = db.update_earnings(["AAPL", "MSFT"], today=TODAY + pd.Timedelta(days=8),
                             fetch=Fetcher({"AAPL": RuntimeError("Too Many Requests"),
                                            "MSFT": yahoo()}))
    assert set(out["failed"]) == {"AAPL", "MSFT"}
    assert "Too Many Requests" in out["failed"]["AAPL"]
    assert sorted(db.earnings().symbol) == ["AAPL", "MSFT"]


def test_a_moved_date_replaces_the_old_one_and_older_history_stays(db):
    db.update_earnings(["AAPL"], today=TODAY, fetch=Fetcher({"AAPL": yahoo(
        ("2027-01-28 16:00", 2.9, None), ("2026-11-02 16:30", 1.98, 2.10),
        ("2026-07-30 16:30", 1.89, 2.02))}))
    db.update_earnings(["AAPL"], today=TODAY + pd.Timedelta(days=8), fetch=Fetcher({"AAPL": yahoo(
        ("2027-01-30 16:00", 2.95, None), ("2026-11-02 16:30", 1.98, 2.10))}))
    days = db.earnings(["AAPL"]).report_date.dt.strftime("%Y-%m-%d").tolist()
    assert days == ["2026-07-30", "2026-11-02", "2027-01-30"]


def test_each_symbol_is_asked_weekly_and_daily_near_its_date(db):
    first = Fetcher({"FAR": yahoo(("2027-02-20 16:00", 1.0, None)),
                     "NEAR": yahoo(("2026-12-20 16:00", 1.0, None))})
    db.update_earnings(["FAR", "NEAR"], today=TODAY, fetch=first)
    # A first fetch asks the long history, later ones only the recent quarters.
    assert first.asked == [("FAR", 100), ("NEAR", 100)]

    nxt = Fetcher({"FAR": yahoo(("2027-02-20 16:00", 1.0, None)),
                   "NEAR": yahoo(("2026-12-20 16:00", 1.0, None))})
    out = db.update_earnings(["FAR", "NEAR"], today=TODAY + pd.Timedelta(days=1), fetch=nxt)
    assert nxt.asked == [("NEAR", 12)]
    assert out["not_due"] == 1

    week = Fetcher(nxt.answers)
    db.update_earnings(["FAR", "NEAR"], today=TODAY + pd.Timedelta(days=7), fetch=week)
    assert [s for s, _ in week.asked] == ["FAR", "NEAR"]


def test_a_dotted_symbol_is_asked_with_a_dash_and_stored_with_its_own_name(db):
    fetch = Fetcher({"BRK-B": yahoo(("2027-03-01 05:00", 5.4, None))})
    db.update_earnings(["BRK.B"], today=TODAY, fetch=fetch)
    assert fetch.asked == [("BRK-B", 100)]
    assert db.earnings(["BRK.B"]).symbol.tolist() == ["BRK.B"]


def test_the_reader_filters_symbols_and_days(db):
    db.update_earnings(["AAPL", "JPM"], today=TODAY, fetch=Fetcher({
        "AAPL": yahoo(("2027-01-28 16:00", 2.9, None), ("2026-11-02 16:30", 1.98, 2.10)),
        "JPM": yahoo(("2027-01-14 08:00", 5.8, None))}))
    got = db.earnings(start="2027-01-01", end="2027-01-20")
    assert got[["symbol", "report_date"]].values.tolist() == [["JPM", pd.Timestamp("2027-01-14")]]
    assert db.earnings(["NOPE"]).empty


def test_clearing_yahoo_bars_keeps_the_earnings_dates(db):
    db.update_earnings(["AAPL"], today=TODAY, fetch=Fetcher({"AAPL": yahoo(("2027-01-28 16:00", 2.9, None))}))
    db.clear(source="yahoo", confirm=True)
    assert db.earnings().symbol.tolist() == ["AAPL"]


def test_the_command_fails_only_when_too_many_symbols_failed(tmp_path, monkeypatch, capsys):
    from photondata import __main__ as cli
    from photondata import _earnings

    answers = {f"S{i}": yahoo(("2027-01-28 16:00", 1.0, None)) for i in range(40)}
    answers["S0"] = RuntimeError("boom")
    monkeypatch.setattr(_earnings, "_yfinance_fetch", Fetcher(answers))
    symbols = ",".join(answers)
    assert cli.main(["earnings", "--path", str(tmp_path), "--symbols", symbols]) == 0
    assert "failed=1: S0 (RuntimeError: boom)" in capsys.readouterr().out
    answers.update({f"S{i}": RuntimeError("boom") for i in range(1, 5)})
    monkeypatch.setattr(_earnings, "_yfinance_fetch", Fetcher(answers))
    # 5 of 40 fresh symbols failing is over the 5% share.
    assert cli.main(["earnings", "--path", str(tmp_path / "b"), "--symbols", symbols]) == 1


def test_midnight_means_the_time_is_unknown_so_no_side(db):
    # Yahoo gives 00:00 New York when it has no time; BeforeMarket would move the effective day.
    db.update_earnings(["PEP"], today=TODAY, fetch=Fetcher({"PEP": yahoo(("2009-04-20 00:00", 0.67, 0.71))}))
    assert db.earnings(["PEP"]).before_after_market.tolist() == [""]


def test_a_postponed_date_leaves_no_ghost_when_the_fetch_has_only_future_rows(db):
    # A new listing: Yahoo knows one upcoming date and nothing older.
    db.update_earnings(["NEW"], today=TODAY, fetch=Fetcher({"NEW": yahoo(("2026-12-18 16:00", 1.0, None))}))
    db.update_earnings(["NEW"], today=TODAY + pd.Timedelta(days=1),
                       fetch=Fetcher({"NEW": yahoo(("2026-12-21 16:00", 1.0, None))}))
    assert db.earnings(["NEW"]).report_date.dt.strftime("%Y-%m-%d").tolist() == ["2026-12-21"]


def test_a_row_without_a_date_is_dropped_and_never_replaces_history(db):
    db.update_earnings(["AAPL"], today=TODAY, fetch=Fetcher({"AAPL": yahoo(
        ("2027-01-28 16:00", 2.9, None), ("2026-11-02 16:30", 1.98, 2.10))}))
    bad = yahoo(("2027-01-28 16:00", 2.9, None))
    bad.index = pd.DatetimeIndex([pd.NaT], tz="America/New_York", name="Earnings Date")
    out = db.update_earnings(["AAPL"], today=TODAY + pd.Timedelta(days=8), fetch=Fetcher({"AAPL": bad}))
    assert "AAPL" in out["failed"]
    assert db.earnings(["AAPL"]).report_date.dt.strftime("%Y-%m-%d").tolist() == ["2026-11-02", "2027-01-28"]


def test_timezone_aware_days_are_read_as_new_york_days(db):
    fetch = Fetcher({"AAPL": yahoo(("2027-01-28 16:00", 2.9, None))})
    db.update_earnings(["AAPL"], today=pd.Timestamp("2026-12-14 09:00", tz="America/New_York"), fetch=fetch)
    db.update_earnings(["AAPL"], today=pd.Timestamp("2026-12-15 09:00", tz="UTC"), fetch=fetch)
    got = db.earnings(start="2027-01-28T00:00:00-05:00", end=pd.Timestamp("2027-01-28 23:00", tz="UTC"))
    assert got.symbol.tolist() == ["AAPL"]


def test_a_symbol_named_twice_is_asked_once(db):
    fetch = Fetcher({"AAPL": RuntimeError("boom"), "MSFT": yahoo(("2027-01-27 16:00", 3.1, None))})
    out = db.update_earnings(["AAPL", "AAPL", "MSFT"], today=TODAY, fetch=fetch)
    assert fetch.asked == [("AAPL", 100), ("MSFT", 100)] and out["asked"] == 2
