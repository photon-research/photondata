"""Missed and vendor-dropped payouts in adjusted daily bars (2026-12-22)."""
import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from photondata.connectors.alpaca import AlpacaConnector
from photondata.connectors.polygon import PolygonConnector
from photondata.connectors.yahoo import YahooConnector
from photondata.core import FlexData
from tests.test_refresh_adjusted import _freeze_et

DAYS = pd.bdate_range("2026-01-05", "2026-04-17")
DAYS = DAYS[~DAYS.isin(pd.to_datetime(["2026-01-19", "2026-02-16", "2026-04-03"]))]   # XNYS holidays
RAW = pd.Series(np.round(50 + np.sin(np.arange(len(DAYS))), 2), index=DAYS)
OLD_EX, YESTERDAY, TODAY = pd.Timestamp("2026-04-08"), DAYS[-2], DAYS[-1]


def factor(steps, days=DAYS):
    """{ex-date: step} -> adjusted / raw factor per day."""
    out = pd.Series(1.0, index=days)
    for ex, step in steps.items():
        out[out.index < ex] *= step
    return out


def bars(close, symbol="SPXL"):
    return pd.DataFrame({"time": close.index, "symbol": symbol, "open": close.to_numpy(), "high": close.to_numpy(),
                         "low": close.to_numpy(), "close": close.to_numpy(), "volume": 1000.0})


class Vendor(AlpacaConnector):
    """Serves raw bars and raw x its own factor, through yesterday (it is before the open), without ``lacks``."""

    def __init__(self, steps, lacks=()):
        self.steps, self.lacks = steps, pd.DatetimeIndex(lacks)

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        close = (RAW * factor(self.steps) if adjusted else RAW).drop(self.lacks)
        end = min(pd.Timestamp(end), YESTERDAY)
        out = bars(close[(close.index >= pd.Timestamp(start)) & (close.index <= end)], symbol)
        if adjusted:    # volume moves with splits only
            splits = factor({ex: step for ex, step in self.steps.items() if step < 0.5})
            out["volume"] /= splits[out["time"]].to_numpy()
        return out

    def download_bars_multi(self, symbols, timeframe, *, start, end, adjusted):
        return pd.concat([self.download_bars(s, timeframe, start, end, adjusted) for s in symbols])

    fetch_ticker_actions = None


class Yahoo:
    _transient_errors = (ConnectionError,)

    def __init__(self, steps, error=None):
        self.steps, self.error, self.calls = steps, error, 0

    def adjustment_factor(self, symbol, since):
        self.calls += 1
        if self.error:
            raise self.error
        return factor(self.steps)[:YESTERDAY]

    def reference_bars(self, symbol, since):
        return pd.DataFrame({"factor": self.adjustment_factor(symbol, since), "high": RAW[:YESTERDAY],
                             "low": RAW[:YESTERDAY]})


@pytest.fixture
def run(tmp_path):
    def go(stored, vendor, yahoo, second_source="yahoo", symbols=("SPXL",), lacks=(), act=None):
        db = FlexData(str(tmp_path))
        if stored is not None:
            for symbol in symbols:
                db._store.write_symbol("alpaca", symbol, bars(stored[:YESTERDAY], symbol), "1d", True)
                db._store.write_symbol("alpaca", symbol, bars(RAW[:YESTERDAY], symbol), "1d", False)
            db._store.write_state("alpaca", db._store.rebuild_state("alpaca"))
        connectors = {"alpaca": Vendor(vendor, lacks), "yahoo": yahoo}
        with patch.object(pd.Timestamp, "now", _freeze_et(8, str(TODAY.date()))), \
                patch.object(db, "_get_connector", lambda source: connectors[source]):
            result = act(db) if act else db.refresh_adjusted(
                "alpaca", force=stored is None, second_source=second_source)["alpaca"]
        got = pd.read_parquet(db._store._symbol_path("alpaca", "1d", True, symbols[0])).set_index("time")["close"]
        return result, (got / RAW[:YESTERDAY])
    return go


def same(got, steps):
    return np.allclose(got, factor(steps)[:YESTERDAY], atol=2e-4)


def test_payout_missed_after_the_last_bar_matched_is_found_and_written(run):
    # The fault: only the bar before the ex-date was stored with the payout in it, all older bars never got it.
    stored = RAW.copy()
    stored[stored.index[stored.index < OLD_EX][-1]] *= 0.97
    result, got = run(stored, {OLD_EX: 0.97}, Yahoo({OLD_EX: 0.97}))
    assert result["refreshed"] == 1 and "kept" not in result
    assert same(got, {OLD_EX: 0.97})


@pytest.mark.parametrize("appended", [1.0, 0.97])
def test_todays_ex_date_is_written_before_the_open_without_yahoo(run, appended):
    stored = RAW.copy()
    stored[YESTERDAY] *= appended        # the update may have appended yesterday's bar with today's factor in it
    yahoo = Yahoo({}, ConnectionError("down"))
    result, got = run(stored, {TODAY: 0.97}, yahoo)
    assert same(got, {TODAY: 0.97}) and yahoo.calls == 0 and "kept" not in result


def test_payout_the_vendor_dropped_keeps_the_stored_file(run, caplog):
    with caplog.at_level(logging.WARNING, logger="flexdata"):
        result, got = run(RAW * factor({OLD_EX: 0.955}), {}, Yahoo({OLD_EX: 0.955}))
    assert same(got, {OLD_EX: 0.955})
    assert result["status"] == "ok" and result["failed"] == 0
    assert result["kept"] == {"SPXL": "2026-04-08 alpaca 0.00% Yahoo 4.50%"}
    assert len([r for r in caplog.records if "kept the stored history of 1 names" in r.getMessage()]) == 1


def test_payout_dropped_the_day_after_its_ex_date_keeps_the_stored_file(run):
    result, got = run(RAW * factor({YESTERDAY: 0.955}), {}, Yahoo({YESTERDAY: 0.955}))
    assert same(got, {YESTERDAY: 0.955}) and "SPXL" in result["kept"]


@pytest.mark.parametrize("appended", [1.0, 0.98])
def test_kept_file_still_gets_todays_step_once(run, appended):
    stored = RAW * factor({OLD_EX: 0.955})
    stored[YESTERDAY] *= appended
    want = {OLD_EX: 0.955, TODAY: 0.98}
    result, got = run(stored, {TODAY: 0.98}, Yahoo({OLD_EX: 0.955}))
    assert same(got, want) and "today's step 2.00% applied" in result["kept"]["SPXL"]
    result, got = run(None, {TODAY: 0.98}, Yahoo({OLD_EX: 0.955}))   # again the same day
    assert same(got, want) and "applied" not in result["kept"]["SPXL"]


def test_split_today_on_a_kept_file(run):
    _, got = run(RAW * factor({OLD_EX: 0.955}), {TODAY: 0.1}, Yahoo({OLD_EX: 0.955}))
    assert np.allclose(got, factor({OLD_EX: 0.955, TODAY: 0.1})[:YESTERDAY], atol=2e-3)


def test_yahoo_down_keeps_files_and_is_asked_once(run):
    yahoo = Yahoo({}, ConnectionError("down"))
    with patch("photondata.core.ThreadPoolExecutor", lambda max_workers: _Serial()):
        result, got = run(RAW, {OLD_EX: 0.97}, yahoo, symbols=("SPXL", "TPOR", "ERX"))
    assert same(got, {}) and len(result["kept"]) == 3 and yahoo.calls == 1


class _Serial:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        from concurrent.futures import Future
        future = Future()
        future.set_result(fn(*args))
        return future


def test_without_a_second_source_the_provider_wins(run):
    yahoo = Yahoo({})
    result, got = run(RAW * factor({OLD_EX: 0.955}), {}, yahoo, second_source=None)
    assert same(got, {}) and yahoo.calls == 0 and "kept" not in result


def test_check_adjusted_names_a_partial_payout(tmp_path):
    db = FlexData(str(tmp_path))
    for symbol, step in (("EWY", 0.955), ("GOOD", 0.87)):
        db._store.write_symbol("alpaca", symbol, bars(RAW * factor({OLD_EX: step}), symbol), "1d", True)
        db._store.write_symbol("alpaca", symbol, bars(RAW, symbol), "1d", False)
    with patch.object(db, "_get_connector", lambda source: Yahoo({OLD_EX: 0.87})):
        result = db.check_adjusted(["EWY", "GOOD", "NOFILE"])
    assert result["wrong"] == {"EWY": "2026-04-08 stored 4.50% Yahoo 13.00%"}
    assert result["checked"] == 2 and list(result["unchecked"]) == ["NOFILE"]


def test_check_adjusted_names_a_low_far_outside_yahoo(tmp_path):
    db = FlexData(str(tmp_path))
    for symbol, low in (("MU", 0.89), ("NEAR", 0.98)):
        raw = bars(RAW[:YESTERDAY], symbol)
        raw.loc[raw.index[-1], "low"] *= low
        for adjusted in (True, False):
            db._store.write_symbol("alpaca", symbol, raw, "1d", adjusted)
    with patch.object(db, "_get_connector", lambda source: Yahoo({})):
        result = db.check_adjusted(["MU", "NEAR"])
    assert list(result["outside"]) == ["MU"] and "2026-04-16 low" in result["outside"]["MU"] and not result["wrong"]


def test_yahoo_factor_counts_dividends_and_splits():
    index = pd.DatetimeIndex(["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"], tz="America/New_York")
    history = pd.DataFrame({"Close": [50.0, 50.0, 50.0, 50.0], "Adj Close": [49.0, 49.0, 49.0, 50.0],
                            "Stock Splits": [0.0, 0.0, 2.0, 0.0], "High": 51.0, "Low": 49.0}, index=index)
    connector = YahooConnector.__new__(YahooConnector)
    connector._yf = MagicMock()
    connector._history = MagicMock(return_value=history)
    got = connector.adjustment_factor("BRK.B", "2026-12-07")
    assert got.tolist() == pytest.approx([0.49, 0.49, 0.98, 1.0])
    connector._yf.Ticker.assert_called_once_with("BRK-B")
    assert connector.reference_bars("BRK.B", "2026-12-07")["high"].tolist() == [102.0, 102.0, 51.0, 51.0]


def test_a_name_listed_last_month_is_compared_too(run):
    ex = pd.Timestamp("2026-04-14")
    listed = RAW[RAW.index >= "2026-03-20"].copy()
    listed[listed.index[listed.index < ex][-1]] *= 0.97
    result, got = run(listed, {ex: 0.97}, Yahoo({ex: 0.97}))
    got = got.dropna()
    assert result["refreshed"] == 1 and np.allclose(got, factor({ex: 0.97})[got.index], atol=2e-4)


RENAMED = pd.Timestamp("2026-03-02")


@pytest.fixture
def renamed(tmp_path):
    """SPXL was OLD until 2026-03-01, and Alpaca's own list says so."""
    FlexData(str(tmp_path))._store.write_rename_map("alpaca", {"SPXL": [
        {"ticker": "OLD", "start": None, "end": "2026-03-01", "origin": "alpaca"},
        {"ticker": "SPXL", "start": "2026-03-02", "end": None, "origin": "alpaca"}]})


@pytest.mark.parametrize("act", [None, lambda db: db.update("SPXL", source="alpaca")], ids=["refresh", "update"])
def test_a_split_after_a_rename_reaches_the_bars_before_it(run, renamed, act):
    stored = RAW[:YESTERDAY].iloc[:-1] if act else RAW      # update() downloads the history when a new bar came
    _, got = run(stored, {OLD_EX: 0.1}, None, None, act=act)
    assert same(got, {OLD_EX: 0.1})


def test_a_download_repairs_an_old_false_step_on_the_rename_day(run, renamed):
    # Every bar the daily check compares is after the rename, so it cannot see the step.
    stored = (RAW * factor({OLD_EX: 0.1})).where(DAYS >= RENAMED, RAW)
    with patch.object(FlexData, "_DIFF_DETECT_OLDER_BAR_BDAYS", (20,)):
        result, got = run(stored, {OLD_EX: 0.1}, None, None)
        assert result["refreshed"] == 0 and not same(got, {OLD_EX: 0.1})
        result, got = run(None, {OLD_EX: 0.1}, None, None, act=lambda db: db.download("SPXL", source="alpaca"))
        assert result["success"] == 1 and same(got, {OLD_EX: 0.1})
        assert run(None, {OLD_EX: 0.1}, None, None)[0]["refreshed"] == 0


@pytest.mark.parametrize("step, volume", [(0.1, 10000.0), (0.97, 1000.0)], ids=["split", "dividend"])
def test_older_bars_stay_when_the_vendors_history_starts_later(run, tmp_path, step, volume):
    # TEVA and SATS in our store. They move with the rest, and no name is refetched or failed night after night.
    lacks = DAYS[:5]
    result, got = run(RAW, {OLD_EX: step}, None, None, lacks=lacks)
    assert result["refreshed"] == 1 and result["failed"] == 0 and same(got, {OLD_EX: step})
    stored = pd.read_parquet(FlexData(str(tmp_path))._store._symbol_path("alpaca", "1d", True, "SPXL"))["volume"]
    assert stored[:6].tolist() == pytest.approx([volume] * 6)
    assert run(None, {OLD_EX: step}, None, None, lacks=lacks)[0]["refreshed"] == 0


def test_a_bar_withdrawn_before_a_split_goes(run):
    gone = DAYS[DAYS < OLD_EX][-1]
    result, got = run(RAW, {OLD_EX: 0.1}, None, None, lacks=[gone])
    assert result["refreshed"] == 1 and got.index[got.isna()].tolist() == [gone]
    assert same(got.fillna(0.1), {OLD_EX: 0.1})


def test_a_reply_that_ends_early_never_replaces_the_stored_history(run):
    result, got = run(RAW, {OLD_EX: 0.1}, None, None, lacks=[YESTERDAY])
    assert same(got, {}) and len(got.dropna()) == len(RAW[:YESTERDAY])
    assert result["failed_symbols"] == ["SPXL"] and "ends 2026-04-15" in result["failure_reasons"]["SPXL"]


class Polygon(PolygonConnector):
    """Whole-market bars of one day, and SPXL's history; before ``since`` the ticker was another company's."""

    def __init__(self, steps, since="2026-01-01"):
        self.close, self.asked = RAW * factor(steps), []
        self.close[self.close.index < since] *= 3

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        self.asked.append(start)
        return bars(self.close[start:min(pd.Timestamp(end), YESTERDAY)], symbol)

    def grouped_daily(self, date, *, adjusted=True):
        return bars(self.close[date:date])

    def _request_json(self, path, *, params=None):
        return {"results": []}


def refresh_polygon(db, vendor):
    with patch.object(pd.Timestamp, "now", _freeze_et(8, str(TODAY.date()))), \
            patch.object(db, "_get_connector", lambda source: vendor):
        result = db.refresh_adjusted("polygon", force=True)["polygon"]
    return result, db._store.read_symbol("polygon", "SPXL", "1d", True, None, None, ["close"])["close"].to_numpy()


def polygon_store(tmp_path, stored):
    db = FlexData(str(tmp_path))
    db._store.write_symbol("polygon", "SPXL", bars(stored[:YESTERDAY]), "1d", True)
    db._store.write_state("polygon", db._store.rebuild_state("polygon"))
    return db


def test_polygon_split_missed_after_the_last_bar_matched_is_found(tmp_path):
    db = polygon_store(tmp_path, RAW)       # bars from the ex-date on match, all older ones never got the split
    result, got = refresh_polygon(db, Polygon({OLD_EX: 0.1}))
    assert result["refreshed"] == 1 and np.allclose(got, (RAW * factor({OLD_EX: 0.1}))[:YESTERDAY])


@pytest.mark.parametrize("last_bar_moved", [True, False])
def test_polygon_plan_with_fewer_years_keeps_the_stored_older_bars(tmp_path, last_bar_moved):
    served = Polygon({OLD_EX: 0.97})
    db = polygon_store(tmp_path, RAW if last_bar_moved else RAW * 2)
    whole, served.download_bars = served.download_bars, lambda s, tf, start, end, adj: whole(
        s, tf, max(pd.Timestamp(start), pd.Timestamp("2026-02-20")), end, adj)
    result, got = refresh_polygon(db, served)
    assert result["refreshed"] == 1 and np.allclose(got, (RAW * factor({OLD_EX: 0.97}))[:YESTERDAY])


def test_polygon_hand_joined_name_is_compared_only_since_its_rename(tmp_path):
    db = polygon_store(tmp_path, RAW)
    db._store.write_rename_map("polygon", {"SPXL": [{"ticker": "OLD", "start": None, "end": "2026-03-01"},
                                                    {"ticker": "SPXL", "start": "2026-03-02", "end": None}]})
    vendor = Polygon({}, since=RENAMED)
    assert refresh_polygon(db, vendor)[0]["refreshed"] == 0 and not vendor.asked
    split = {pd.Timestamp("2026-04-14"): 0.1}
    result, got = refresh_polygon(db, Polygon(split, since=RENAMED))
    want = (RAW * factor(split)).where(DAYS >= RENAMED, RAW)[:YESTERDAY]
    assert result["refreshed"] == 1 and np.allclose(got, want)
    assert refresh_polygon(db, Polygon(split, since=RENAMED))[0]["refreshed"] == 0
