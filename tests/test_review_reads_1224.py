"""Reads and first downloads that lost or mixed numbers (stack review 2026-12-24)."""
import logging
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from photondata.connectors.alpaca import AlpacaConnector
from photondata.connectors.databento import DatabentoConnector
from photondata.core import FlexData
from photondata.storage import ParquetStore
from tests.test_core_alpaca_auctions import _SimpleAlpacaConnector

DAYS = pd.DatetimeIndex(["2026-03-03", "2026-03-04", "2026-03-05"])
READ = dict(sync=False, realtime=False)


def _bars(times, price, volume=1000.0):
    return pd.DataFrame({"time": times, "open": price, "high": price, "low": price, "close": price,
                         "volume": volume, "vwap": price})


def _put(db, source, symbol, df, timeframe="1d", adjusted=False):
    db._store.write_symbol(source, symbol, df.assign(symbol=symbol), timeframe, adjusted)


def _half_hours(days):
    et = pd.DatetimeIndex([d + pd.Timedelta(t) for d in days for t in ("9h30min", "10h", "15h30min")])
    return et.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


def _split_store(tmp_path, source, timeframe, symbols=("AAA",)):
    """4:1 split on the second day: 400 as traded before it, 100 after; adjusted 100 throughout."""
    db = FlexData(str(tmp_path), show_progress=False)
    for symbol in symbols:
        _put(db, source, symbol, _bars(DAYS, [400.0, 100.0, 100.0]))
        _put(db, source, symbol, _bars(DAYS, 100.0), adjusted=True)
        times = _half_hours(DAYS)
        price = [400.0] * 3 + [100.0] * 6
        _put(db, source, symbol, _bars(times, price), timeframe)
        _put(db, source, symbol, pd.DataFrame({
            "time": times, "bid_px": [p - 0.04 for p in price], "ask_px": [p + 0.04 for p in price], "mid": price,
            "spread": 0.08, "spread_bps": [800 / p for p in price], "bid_sz": 10, "ask_sz": 20}), "1m_bbo")
    db._store.set_intraday_time_basis_utc(source)
    return db


@pytest.mark.parametrize("timeframe", ["30m", "1h"])      # stored, and built from the stored bars
def test_adjusted_intraday_vwap_is_on_the_basis_of_the_close(tmp_path, timeframe):
    db = _split_store(tmp_path, "alpaca", "30m")
    out = db.get("AAA", timeframe=timeframe, start="2026-03-03", source="alpaca", **READ)
    assert (out["vwap"] == 100.0).all() and (out["close"] == 100.0).all()


@pytest.mark.parametrize("symbols", ["AAA", ["AAA", "BBB"]])
def test_adjusted_quotes_cover_the_first_day_of_the_read(tmp_path, symbols):
    db = _split_store(tmp_path, "databento/equities", "1m", ("AAA", "BBB"))
    out = db.get(symbols, timeframe="1m", start="2026-03-03", source="databento", market="equities",
                 source_opts={"enhanced": True}, **READ)
    first = out[out.index.get_level_values("time") < pd.Timestamp("2026-03-04")]
    assert (first["mid"] == 100.0).all() and (first["bid_px"] == 99.99).all() and (first["ask_px"] == 100.01).all()
    assert first["spread"].tolist() == pytest.approx([0.02] * len(first))
    assert (first["spread_bps"] == 2.0).all() and (first["bid_sz"] == 40.0).all()
    assert out["mid"].notna().all()


def _ranked(lag):
    return {"kind": "ranked", "selector": {"input": {"source": "alpaca"}, "top": 1, "asof_lag_sessions": lag,
            "metric": {"kind": "rolling_share_volume", "lookback": 1}}}


@pytest.mark.parametrize("start, end", [
    ("2026-03-04 09:30", "2026-03-05 16:00"),
    ("2026-03-04 09:30", "2026-03-04 16:00"),
    (pd.Timestamp("2026-03-04 09:30", tz="America/New_York"), pd.Timestamp("2026-03-04 21:00", tz="UTC")),
])
def test_ranked_read_from_the_open_keeps_its_first_day(tmp_path, start, end):
    db = _split_store(tmp_path, "alpaca", "30m", ("AAA",))
    kw = dict(universe=_ranked(1), timeframe="30m", source="alpaca", membership="column", **READ)
    whole = db.get(start="2026-03-04", end=str(pd.Timestamp(end).date()), **kw)
    out = db.get(start=start, end=end, **kw)
    pd.testing.assert_frame_equal(out, whole)
    assert out["is_in_universe"].all()
    diag = db.universe_diagnostics(universe=_ranked(1), start=start, end=end, source="alpaca")
    assert diag["time"].min() == pd.Timestamp("2026-03-04")


def test_ranked_crypto_read_with_utc_bounds_keeps_its_utc_days(tmp_path):
    store = ParquetStore(tmp_path)
    times = pd.date_range("2026-02-01", "2026-03-10")
    for i, sym in enumerate(("AAAUSDT", "BBBUSDT")):
        store.write_symbol("binance/crypto", sym, pd.DataFrame({
            "time": times, "symbol": sym, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": 100.0 + i}), "1d", False)
    db = FlexData(str(tmp_path), show_progress=False)
    universe = {"kind": "ranked", "selector": {
        "input": {"source": "binance/crypto", "timeframe": "1d", "adjusted": False}, "top": 1, "asof_lag_sessions": 1,
        "metric": {"kind": "rolling_share_volume", "lookback": 3, "agg": "mean", "min_periods": 1}}}
    # 00:00 and 02:00 UTC are still the evening before in New York
    bounds = {"start": "2026-03-03T00:00Z", "end": "2026-03-05T02:00Z"}
    days = db.universe_diagnostics(universe=universe, source="binance/crypto", **bounds)["time"]
    assert days.dt.strftime("%m-%d").tolist() == ["03-03", "03-04", "03-05"]
    out = db.get(universe=universe, timeframe="1d", source="binance/crypto", adjusted=False, membership="column",
                 realtime=False, sync=False, **bounds)
    assert out["is_in_universe"].groupby("time").sum().tolist() == [1] * out.index.unique("time").size


def test_universe_leaves_a_missing_adjusted_bar_empty_and_says_so_once(tmp_path, caplog):
    db = _split_store(tmp_path, "alpaca", "30m", ("AAA", "BBB", "CCC"))
    _put(db, "alpaca", "BBB", _bars(DAYS[1:], 100.0), adjusted=True)
    db._store._symbol_path("alpaca", "1d", True, "CCC").unlink()
    with caplog.at_level(logging.WARNING):
        out = db.universe(top=3, window=1, source="alpaca", start="2026-03-03", realtime=False)
    close = out["close"].unstack()
    assert (close["AAA"] == 100.0).all()
    assert pd.isna(close["BBB"].iloc[0]) and (close["BBB"].iloc[1:] == 100.0).all()
    assert close["CCC"].isna().all() and out.xs("CCC", level="symbol").isna().all().all()
    said = [r.getMessage() for r in caplog.records if "no adjusted bar" in r.getMessage()]
    assert len(said) == 1 and "BBB" in said[0] and "CCC" in said[0] and "AAA" not in said[0]


@pytest.mark.parametrize("source, symbol", [("binance/crypto", "BTCUSDT"), ("yahoo", "ES=F")])
def test_universe_keeps_bars_that_never_have_an_adjusted_copy(tmp_path, source, symbol):
    db = FlexData(str(tmp_path), show_progress=False)
    _put(db, source, symbol, _bars(DAYS, 7.0))
    out = db.universe(top=1, window=1, source=source, realtime=False)
    assert (out["close"] == 7.0).all() and len(out) == 3


def test_a_ticker_alpaca_refuses_costs_only_itself():
    asked = []

    def get_stock_bars(request):
        asked.append(list(request.symbol_or_symbols))
        bad = next((s for s in ("VIX3M", "SKEW") if s in asked[-1]), None)
        if bad:
            raise RuntimeError('{"message":"invalid symbol: %s"}' % bad)
        rows = pd.DataFrame({"symbol": asked[-1], "timestamp": pd.Timestamp("2026-03-03 05:00", tz="UTC"),
                             "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
        return MagicMock(df=rows.set_index(["symbol", "timestamp"]))

    connector = AlpacaConnector(api_key="x", secret_key="y")
    connector._data_client = MagicMock(get_stock_bars=get_stock_bars)
    names = ["VIX3M", *(f"S{i}" for i in range(30)), "SKEW"]
    out = connector.download_bars_multi(names, "1d", "2026-03-03", "2026-03-03", adjusted=False)
    assert set(out["symbol"]) == set(names) - {"VIX3M", "SKEW"}
    failed = out.attrs["_flexdata_failed_symbols"]
    assert set(failed) == {"VIX3M", "SKEW"} and "invalid symbol: SKEW" in failed["SKEW"]
    assert len(asked) == 3


class _Auctions(_SimpleAlpacaConnector):
    """Every asked day has an auction price of 5."""

    def __init__(self):
        super().__init__()
        self.asked = []
        self.download_primary_auction_daily = self._auctions

    def _auctions(self, symbols, start, end, *, asof=None, source_opts=None):
        self.asked.append((str(start.date()), str(end.date())))
        days = pd.bdate_range(start, end)
        daily = pd.concat([pd.DataFrame({"time": days, "symbol": s, "open_auction": 5.0, "close_auction": 5.0,
                                         "open_auction_volume": 1.0, "close_auction_volume": 1.0}) for s in symbols])
        return {"daily": daily, "processed_symbols": set(symbols), "coverage_updates": {s: end for s in symbols}}


def test_auction_prices_before_and_between_earlier_reads_are_fetched(tmp_path):
    days = pd.bdate_range("2024-01-02", "2024-12-31")
    db = FlexData(str(tmp_path), show_progress=False)
    for adjusted in (False, True):
        _put(db, "alpaca", "AAA", _bars(days, 10.0), adjusted=adjusted)
    connector = _Auctions()

    def read(start, end):
        connector.asked.clear()
        out = db.get("AAA", start=start, end=end, source="alpaca", realtime=False, stale=None,
                     get_true_open_close_auction_prices=True, sync=True)
        assert out["close_auction"].notna().all()
        return connector.asked[:]

    with patch.object(db, "_get_connector", return_value=connector), \
            patch.object(db, "_has_api_credentials", return_value=True), \
            patch.object(db, "_ensure_data", return_value=None):
        assert read("2024-06-03", "2024-06-28") == [("2024-06-03", "2024-06-28")]
        assert read("2024-07-01", "2024-07-31") == [("2024-06-29", "2024-07-31")]     # Monday follows Friday
        assert read("2024-03-01", "2024-06-28") == [("2024-03-01", "2024-07-31")]     # joined to the stored stretch
        assert read("2024-04-01", "2024-07-31") == []
        assert read("2024-12-02", "2024-12-31") == [("2024-12-02", "2024-12-31")]     # no more than its own days
        assert read("2024-03-01", "2024-12-31") == [("2024-03-01", "2024-12-31")]     # the days between stayed owed
        assert read("2024-03-01", "2024-12-31") == []


class _Databento(DatabentoConnector):
    """2:1 split on 2024-03-04; the factor request's end is exclusive, as the SDK documents it."""
    SPLIT = pd.Timestamp("2024-03-04")

    def __init__(self):
        self.api_key = "k"

    def has_reference_api(self):
        return True

    def download_equities_bars(self, symbols, start, end, schema=None, dataset=None):
        days = pd.bdate_range(start, end)
        return _bars(days, [100.0 if d < self.SPLIT else 50.0 for d in days]).assign(symbol=symbols[0])

    def download_adjustment_factors(self, symbols, start, end, event_types=None, countries=None):
        if not pd.Timestamp(start) <= self.SPLIT < pd.Timestamp(end):
            return pd.DataFrame()
        return pd.DataFrame({"time": [self.SPLIT], "symbol": symbols, "event": ["split"], "factor": [0.5],
                             "status": ["A"]})


@pytest.mark.parametrize("spans", [
    [("2024-02-01", "2024-03-28"), ("2024-01-02", "2024-02-15")],     # an earlier, shorter span comes second
    [("2024-01-02", "2024-03-04")],                                    # the split day is the newest bar
])
def test_databento_factors_reach_the_last_stored_bar(tmp_path, spans):
    db = FlexData(str(tmp_path), show_progress=False)
    with patch.object(db, "_get_connector", return_value=_Databento()):
        for start, end in spans:
            result = db.download("AAA", start=start, end=end, timeframe="1d", source="databento", market="equities",
                                 source_opts={"adjustment_source": "databento"})
            assert result["failed"] == 0
    close = db._store.read_symbol("databento/equities", "AAA", "1d", True)["close"]
    assert close.index[-1] >= _Databento.SPLIT and (close == 50.0).all()
