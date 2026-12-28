import json
import logging
from unittest.mock import patch

import pandas as pd
import pytest

from photondata.core import FlexData
from photondata.ranked_universe import normalize_ranked_universe_spec, validate_ranked_universe_v1
from photondata.storage import ParquetStore


def _write_daily(store: ParquetStore, sym: str, start="2010-01-01", n=10):
    dates = pd.bdate_range(start, periods=n, freq="B")
    df = pd.DataFrame({
        "time": dates, "symbol": sym,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0,
    })
    store.write_symbol("polygon", sym, df, "1d", False)
    store.write_symbol("polygon", sym, df, "1d", True)
    return dates


def test_index_membership_eodhd_events_and_get_universe_union_flag(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=6)
    _ = _write_daily(store, "MSFT", start="2010-01-01", n=6)
    db = FlexData(str(tmp_path), show_progress=False)

    c = db._get_connector("eodhd")

    def fake_hist(index_symbol: str):
        assert "GSPC" in index_symbol
        return [
            {"Code": "AAPL", "StartDate": str(dates[0].date()), "EndDate": str(dates[2].date()), "IsActiveNow": 0, "IsDelisted": 0, "Name": "Apple"},
            {"Code": "MSFT", "StartDate": str(dates[1].date()), "EndDate": str(dates[4].date()), "IsActiveNow": 0, "IsDelisted": 0, "Name": "Microsoft"},
        ]

    monkeypatch.setattr(c, "get_constituents_history", fake_hist)
    df = db.get(
        universe={"kind": "index", "index": "GSPC.INDX", "provider": "eodhd"},
        start=str(dates[0].date()),
        end=str(dates[4].date()),
        timeframe="1d",
        adjusted=True,
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert isinstance(df.index, pd.MultiIndex)
    assert "is_in_universe" in df.columns
    # The vendor EndDate is the first day out: AAPL is a member on dates[0..1], MSFT on dates[1..3]
    aapl = df.xs("AAPL", level="symbol")
    msft = df.xs("MSFT", level="symbol")
    assert bool(aapl.loc[dates[0], "is_in_universe"]) is True
    assert bool(aapl.loc[dates[1], "is_in_universe"]) is True
    assert bool(aapl.loc[dates[2], "is_in_universe"]) is False
    assert bool(aapl.loc[dates[3], "is_in_universe"]) is False
    assert bool(msft.loc[dates[4], "is_in_universe"]) is False
    assert bool(msft.loc[dates[0], "is_in_universe"]) is False
    assert bool(msft.loc[dates[2], "is_in_universe"]) is True


def test_get_universe_members_only_filters(tmp_path, monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test")   # universe="sp500" reads EODHD only with a key
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=6)
    _ = _write_daily(store, "MSFT", start="2010-01-01", n=6)
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda **_: [
        {"Code": "AAPL", "StartDate": str(dates[0].date()), "EndDate": str(dates[2].date())},
        {"Code": "MSFT", "StartDate": str(dates[3].date()), "EndDate": str(dates[4].date())},   # first days out
    ])
    df = db.get(
        universe="sp500",
        start=str(dates[0].date()),
        end=str(dates[4].date()),
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert "is_in_universe" in df.columns
    assert df["is_in_universe"].all()
    # Only 2 AAPL days + 1 MSFT day should remain
    assert len(df) == 3


def test_index_constituent_events_offline_requires_cache(tmp_path, monkeypatch):
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda **_: (_ for _ in ()).throw(AssertionError("network call")))
    with pytest.raises(ValueError, match=r"offline=True"):
        _ = db.index_constituent_events("GSPC.INDX", provider="eodhd", refresh=False, cache=True, offline=True)


def test_index_constituent_events_offline_never_fetches_when_cache_disabled(tmp_path, monkeypatch):
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(
        c,
        "get_constituents_history",
        lambda **_: (_ for _ in ()).throw(AssertionError("network call")),
    )

    with pytest.raises(ValueError, match=r"offline=True"):
        db.index_constituent_events(
            "GSPC.INDX",
            provider="eodhd",
            refresh=False,
            cache=False,
            offline=True,
        )


def test_index_constituent_events_offline_uses_cache_if_present(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=3)
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda **_: [
        {"Code": "AAPL", "StartDate": str(dates[0].date()), "EndDate": str(dates[1].date())},
    ])
    _ = db.index_constituent_events("GSPC.INDX", provider="eodhd", refresh=True, cache=True)
    monkeypatch.setattr(c, "get_constituents_history", lambda **_: (_ for _ in ()).throw(AssertionError("network call")))
    df = db.index_constituent_events("GSPC.INDX", provider="eodhd", refresh=False, cache=True, offline=True)
    assert not df.empty
    assert "symbol" in df.columns


def test_active_constituent_remains_open_after_cache_date(tmp_path, monkeypatch):
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda **_: [
        {
            "Code": "AAPL",
            "StartDate": "2010-01-04",
            "EndDate": "0000-00-00",
            "IsActiveNow": 1,
            "IsDelisted": 0,
        },
        {
            "Code": "OLD",
            "StartDate": "2010-01-04",
            "EndDate": "2020-01-02",
            "IsActiveNow": 0,
            "IsDelisted": 1,
        },
    ])

    events = db.index_constituent_events("GSPC.INDX", refresh=True, cache=True)

    by_symbol = events.set_index("symbol")
    assert by_symbol.loc["AAPL", "end_date"] == pd.Timestamp.max.normalize()
    assert by_symbol.loc["OLD", "end_date"] == pd.Timestamp("2020-01-01")   # vendor 2020-01-02 = first day out
    assert db.index_members("GSPC.INDX", as_of="2030-01-02", offline=True) == ["AAPL"]


def test_cached_active_constituent_repairs_legacy_end_date(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    legacy = pd.DataFrame({
        "symbol": ["AAPL", "OLD"],
        "vendor_code": ["AAPL", "OLD"],
        "start_date": pd.to_datetime(["2010-01-04", "2010-01-04"]),
        "end_date": pd.to_datetime(["2026-04-24", "2020-01-02"]),
        "name": ["Apple", "Old Co"],
        "is_active_now": [1.0, 0.0],
        "is_delisted": [0, 1],
    })
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=legacy)

    events = db.index_constituent_events("GSPC.INDX", offline=True)

    by_symbol = events.set_index("symbol")
    assert by_symbol.loc["AAPL", "end_date"] == pd.Timestamp.max.normalize()
    assert by_symbol.loc["OLD", "end_date"] == pd.Timestamp("2020-01-02")


def test_stale_constituent_cache_refreshes(tmp_path, monkeypatch, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    cached = pd.DataFrame({
        "symbol": ["AAPL"],
        "vendor_code": ["AAPL"],
        "start_date": pd.to_datetime(["2010-01-04"]),
        "end_date": pd.to_datetime(["2099-12-31"]),
        "name": ["Apple"],
        "is_active_now": [1],
        "is_delisted": [0],
    })
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=cached)
    _, meta_path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")
    meta = json.loads(meta_path.read_text())
    meta["fetched_at"] = "2026-01-01T00:00:00+00:00"
    meta_path.write_text(json.dumps(meta))
    c = db._get_connector("eodhd")
    calls = []

    def fresh_history(**kwargs):
        calls.append(kwargs)
        return [{
            "Code": "MSFT",
            "StartDate": "2010-01-04",
            "EndDate": "0000-00-00",
            "IsActiveNow": 1,
            "IsDelisted": 0,
        }]

    monkeypatch.setattr(c, "get_constituents_history", fresh_history)
    caplog.set_level(logging.WARNING)

    events = db.index_constituent_events("GSPC.INDX")

    assert calls == [{"index_symbol": "GSPC.INDX"}]
    assert events["symbol"].tolist() == ["MSFT"]
    assert "stale" in caplog.text.lower()


@pytest.mark.parametrize("failure", ["error", "empty"])
@pytest.mark.parametrize("refresh", [False, True])
def test_stale_constituent_cache_falls_back_when_refresh_fails(
    tmp_path,
    monkeypatch,
    caplog,
    failure,
    refresh,
):
    db = FlexData(str(tmp_path), show_progress=False)
    cached = pd.DataFrame({
        "symbol": ["AAPL"],
        "vendor_code": ["AAPL"],
        "start_date": pd.to_datetime(["2010-01-04"]),
        "end_date": pd.to_datetime(["2099-12-31"]),
        "name": ["Apple"],
        "is_active_now": [1],
        "is_delisted": [0],
    })
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=cached)
    _, meta_path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")
    meta_path.write_text(json.dumps({"fetched_at": "2026-01-01T00:00:00+00:00"}))
    c = db._get_connector("eodhd")
    if failure == "error":
        result = lambda **_: (_ for _ in ()).throw(RuntimeError("provider unavailable"))
    else:
        result = lambda **_: []
    monkeypatch.setattr(c, "get_constituents_history", result)
    caplog.set_level(logging.WARNING)

    events = db.index_constituent_events("GSPC.INDX", refresh=refresh)

    assert events["symbol"].tolist() == ["AAPL"]
    assert "using stale cache" in caplog.text.lower()


def test_offline_unknown_age_cache_warns_without_network(tmp_path, monkeypatch, caplog):
    db = FlexData(str(tmp_path), show_progress=False)
    cached = pd.DataFrame({
        "symbol": ["AAPL"],
        "vendor_code": ["AAPL"],
        "start_date": pd.to_datetime(["2010-01-04"]),
        "end_date": pd.to_datetime(["2099-12-31"]),
        "name": ["Apple"],
        "is_active_now": [1],
        "is_delisted": [0],
    })
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=cached)
    _, meta_path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")
    meta_path.unlink()
    c = db._get_connector("eodhd")
    monkeypatch.setattr(
        c,
        "get_constituents_history",
        lambda **_: (_ for _ in ()).throw(AssertionError("network call")),
    )
    caplog.set_level(logging.WARNING)

    events = db.index_constituent_events("GSPC.INDX", offline=True)

    assert events["symbol"].tolist() == ["AAPL"]
    assert "age is unknown" in caplog.text.lower()


def test_index_file_provider_snapshot_schema(tmp_path):
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=6)
    _ = _write_daily(store, "MSFT", start="2010-01-01", n=6)
    # snapshot membership: AAPL only then AAPL+MSFT
    csv_path = tmp_path / "sp500.csv"
    pd.DataFrame({
        "date": [str(dates[0].date()), str(dates[2].date())],
        "tickers": ["AAPL", "AAPL,MSFT"],
    }).to_csv(csv_path, index=False)
    db = FlexData(str(tmp_path), show_progress=False)
    df = db.get(
        universe={"kind": "index", "index": "GSPC.INDX"},
        universe_provider={"kind": "file", "path": str(csv_path), "schema": "snapshot"},
        start=str(dates[0].date()),
        end=str(dates[4].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert bool(df.xs("AAPL", level="symbol")["is_in_universe"].iloc[0]) is True
    # MSFT becomes member from dates[2] onward
    msft = df.xs("MSFT", level="symbol")
    assert bool(msft.loc[dates[1], "is_in_universe"]) is False
    assert bool(msft.loc[dates[3], "is_in_universe"]) is True


def test_index_file_provider_active_event_remains_open(tmp_path):
    csv_path = tmp_path / "sp500_events.csv"
    pd.DataFrame({
        "Symbol": ["AAPL"],
        "StartDate": ["2010-01-04"],
        "EndDate": ["2026-04-24"],
        "IsActiveNow": [1],
    }).to_csv(csv_path, index=False)
    db = FlexData(str(tmp_path), show_progress=False)

    events = db.index_constituent_events(
        "GSPC.INDX",
        provider={"kind": "file", "path": str(csv_path), "schema": "events"},
    )

    assert events.loc[0, "end_date"] == pd.Timestamp.max.normalize()


def test_index_file_provider_snapshot_before_start_is_used(tmp_path):
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=6)
    _ = _write_daily(store, "MSFT", start="2010-01-01", n=6)
    # Snapshot prior to the requested start should still define membership at start.
    csv_path = tmp_path / "sp500.csv"
    pd.DataFrame({
        "date": [str(dates[0].date()), str(dates[4].date())],
        "tickers": ["AAPL,MSFT", "MSFT"],
    }).to_csv(csv_path, index=False)
    db = FlexData(str(tmp_path), show_progress=False)
    df = db.get(
        universe={"kind": "index", "index": "GSPC.INDX"},
        universe_provider={"kind": "file", "path": str(csv_path), "schema": "snapshot"},
        start=str(dates[2].date()),
        end=str(dates[3].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    # both should be true at start due to earlier snapshot
    aapl = df.xs("AAPL", level="symbol")
    msft = df.xs("MSFT", level="symbol")
    assert bool(aapl.loc[dates[2], "is_in_universe"]) is True
    assert bool(msft.loc[dates[2], "is_in_universe"]) is True


def test_index_symbols_reads_a_snapshot_file_sorted_newest_first(tmp_path):
    csv_path = tmp_path / "index.csv"
    pd.DataFrame({
        "date": ["2020-01-02", "2019-01-02", "2018-01-02"],
        "tickers": ["AAPL,NEWC", "AAPL,OLDC", "AAPL,OLDA"],
    }).to_csv(csv_path, index=False)
    provider = {"kind": "file", "path": str(csv_path), "schema": "snapshot"}
    db = FlexData(str(tmp_path), show_progress=False)
    assert db.index_symbols("GSPC.INDX", start="2019-03-01", end="2019-06-28", provider=provider) == ["AAPL", "OLDC"]


def test_index_file_provider_snapshot_union_does_not_include_old_removed_symbols(tmp_path):
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=10)
    _ = _write_daily(store, "OLD", start="2010-01-01", n=10)
    # OLD was only in an early snapshot, removed before the requested start.
    csv_path = tmp_path / "sp500.csv"
    pd.DataFrame({
        "date": [str(dates[0].date()), str(dates[3].date())],
        "tickers": ["AAPL,OLD", "AAPL"],
    }).to_csv(csv_path, index=False)
    db = FlexData(str(tmp_path), show_progress=False)
    out = db.get(
        universe={"kind": "index", "index": "GSPC.INDX"},
        universe_provider={"kind": "file", "path": str(csv_path), "schema": "snapshot"},
        start=str(dates[5].date()),
        end=str(dates[7].date()),
        timeframe="1d",
        membership=None,
        stack=False,
        realtime=False,
        sync=False,
        source="polygon",
        columns="close",
    )
    assert list(out.columns) == ["AAPL"]


def test_ranked_universe_by_volume_union_flag(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2019-01-01", periods=50, freq="B")
    # SYM0 always highest volume, SYM1 alternates high volume for later union check
    for sym, vol in [("SYM0", 10000.0), ("SYM1", 9000.0), ("SYM2", 1000.0)]:
        df = pd.DataFrame({
            "time": dates, "symbol": sym,
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": vol,
        })
        store.write_symbol("polygon", sym, df, "1d", False)
        store.write_symbol("polygon", sym, df, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    df = db.get(
        universe={"kind": "ranked", "top": 1, "window": 5, "method": "mean", "by": "volume", "source": "polygon"},
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert "is_in_universe" in df.columns
    # Only one symbol should be True per date
    per_date = df[df["is_in_universe"]].groupby(level="time").size()
    assert (per_date == 1).all()


def test_ranked_universe_asset_types_can_use_metadata_source(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2019-01-01", periods=30, freq="B")
    for sym, vol in [("AAPL", 1_000.0), ("SPY", 100_000.0), ("MSFT", 900.0)]:
        df = pd.DataFrame({
            "time": dates, "symbol": sym,
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": vol,
        })
        store.write_symbol("alpaca", sym, df, "1d", False)
        store.write_symbol("alpaca", sym, df, "1d", True)
    store.write_tickers("polygon", pd.DataFrame([
        {"ticker": "AAPL", "type": "CS"},
        {"ticker": "SPY", "type": "ETF"},
        {"ticker": "MSFT", "type": "CS"},
    ]), merge=False)
    db = FlexData(str(tmp_path), show_progress=False)
    df = db.get(
        universe={
            "kind": "ranked",
            "selector": {
                "input": {"source": "alpaca", "timeframe": "1d", "adjusted": False},
                "top": 1,
                "rebalance": "1D",
                "eligibility": {
                    "min_price": 1.0,
                    "asset_types": ["CS"],
                    "asset_metadata_source": "polygon",
                },
                "metric": {
                    "kind": "rolling_dollar_volume",
                    "lookback": 5,
                    "agg": "mean",
                    "min_periods": 1,
                },
            },
        },
        start=str(dates[4].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
    )
    assert set(df.index.get_level_values("symbol")) == {"AAPL"}


def test_ranked_universe_flat_asset_types_are_preserved(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2019-01-01", periods=30, freq="B")
    for sym, vol in [("AAPL", 1_000.0), ("SPY", 100_000.0), ("MSFT", 900.0)]:
        df = pd.DataFrame({
            "time": dates, "symbol": sym,
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": vol,
        })
        store.write_symbol("polygon", sym, df, "1d", False)
        store.write_symbol("polygon", sym, df, "1d", True)
    store.write_tickers("polygon", pd.DataFrame([
        {"ticker": "AAPL", "type": "CS"},
        {"ticker": "SPY", "type": "ETF"},
        {"ticker": "MSFT", "type": "CS"},
    ]), merge=False)
    db = FlexData(str(tmp_path), show_progress=False)
    df = db.get(
        universe={
            "kind": "ranked",
            "top": 1,
            "window": 5,
            "method": "mean",
            "by": "nominal",
            "source": "polygon",
            "asset_types": ["CS"],
        },
        start=str(dates[4].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert set(df.index.get_level_values("symbol")) == {"AAPL"}


def test_ranked_universe_flat_etf_asset_types_are_preserved(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2019-01-01", periods=30, freq="B")
    for sym, vol in [("AAPL", 100_000.0), ("SPY", 1_000.0)]:
        df = pd.DataFrame({
            "time": dates, "symbol": sym,
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": vol,
        })
        store.write_symbol("polygon", sym, df, "1d", False)
        store.write_symbol("polygon", sym, df, "1d", True)
    store.write_tickers("polygon", pd.DataFrame([
        {"ticker": "AAPL", "type": "CS"},
        {"ticker": "SPY", "type": "ETF"},
    ]), merge=False)
    db = FlexData(str(tmp_path), show_progress=False)
    df = db.get(
        universe={
            "kind": "ranked",
            "top": 1,
            "window": 5,
            "method": "mean",
            "by": "volume",
            "source": "polygon",
            "asset_types": ["ETF"],
            "asset_metadata_source": "polygon",
        },
        start=str(dates[4].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert set(df.index.get_level_values("symbol")) == {"SPY"}


def test_ranked_universe_flat_extended_eligibility_is_preserved():
    spec = normalize_ranked_universe_spec({
        "kind": "ranked",
        "top": 100,
        "window": 126,
        "method": "median",
        "by": "nominal",
        "min_price": 5.0,
        "min_history_sessions": 252,
        "min_valid_bars_pct": 0.95,
        "exclude_otc": True,
        "active_only": True,
        "tradable_only": True,
        "primary_exchanges": ["xnys", "XNAS"],
        "currency": "usd",
    }, default_output_source="polygon")
    spec = validate_ranked_universe_v1(spec)
    eligibility = spec["selector"]["eligibility"]
    assert eligibility["min_price"] == 5.0
    assert eligibility["min_history_sessions"] == 252
    assert eligibility["min_valid_bars_pct"] == 0.95
    assert eligibility["exclude_otc"] is True
    assert eligibility["active_only"] is True
    assert eligibility["tradable_only"] is True
    assert eligibility["primary_exchanges"] == ["XNYS", "XNAS"]
    assert eligibility["currency"] == ["USD"]


def test_ranked_universe_rich_extended_eligibility_is_preserved():
    spec = normalize_ranked_universe_spec({
        "kind": "ranked",
        "selector": {
            "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
            "top": 100,
            "rebalance": "1D",
            "asof_lag_sessions": 0,
            "eligibility": {
                "min_price": 5.0,
                "min_history_sessions": 252,
                "min_valid_bars_pct": 0.95,
                "exclude_otc": True,
                "active_only": True,
                "tradable_only": True,
                "primary_exchanges": ["XNYS", "XNAS"],
                "currency": ["USD"],
            },
            "metric": {"kind": "rolling_dollar_volume", "lookback": 126, "agg": "median", "min_periods": 120},
        },
    }, default_output_source="polygon")
    spec = validate_ranked_universe_v1(spec)
    eligibility = spec["selector"]["eligibility"]
    assert eligibility["min_history_sessions"] == 252
    assert eligibility["primary_exchanges"] == ["XNYS", "XNAS"]
    assert eligibility["currency"] == ["USD"]


@pytest.mark.parametrize(
    "bad_spec, pattern",
    [
        ({"kind": "ranked", "top": 100, "min_history_sessions": 0}, "min_history_sessions"),
        ({"kind": "ranked", "top": 100, "min_valid_bars_pct": 0}, "min_valid_bars_pct"),
        ({"kind": "ranked", "top": 100, "min_valid_bars_pct": 1.01}, "min_valid_bars_pct"),
        ({"kind": "ranked", "top": 100, "primary_exchanges": []}, "primary_exchanges"),
        ({"kind": "ranked", "top": 100, "currency": []}, "currency"),
    ],
)
def test_ranked_universe_rejects_invalid_extended_eligibility(bad_spec, pattern):
    spec = normalize_ranked_universe_spec(bad_spec, default_output_source="polygon")
    with pytest.raises(ValueError, match=pattern):
        validate_ranked_universe_v1(spec)


def test_ranked_universe_selector_shape_matches_flat_spec(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2019-01-01", periods=40, freq="B")
    for sym, vol in [("SYM0", 10_000.0), ("SYM1", 9_000.0), ("SYM2", 1_000.0)]:
        df = pd.DataFrame({
            "time": dates, "symbol": sym,
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": vol,
        })
        store.write_symbol("polygon", sym, df, "1d", False)
        store.write_symbol("polygon", sym, df, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    flat = db.get(
        universe={"kind": "ranked", "top": 1, "window": 5, "method": "mean", "by": "volume", "source": "polygon"},
        start=str(dates[5].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    richer = db.get(
        universe={
            "kind": "ranked",
            "selector": {
                "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
                "top": 1,
                "rebalance": "1D",
                "asof_lag_sessions": 0,
                "eligibility": {"min_price": 1.0},
                "metric": {"kind": "rolling_share_volume", "lookback": 5, "agg": "mean", "min_periods": 1},
            },
        },
        start=str(dates[5].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    pd.testing.assert_frame_equal(flat, richer)


def test_ranked_universe_asof_lag_sessions_shifts_membership(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=5, freq="B")
    aapl = pd.DataFrame({
        "time": dates,
        "symbol": "AAPL",
        "open": 10.0,
        "high": 10.0,
        "low": 10.0,
        "close": 10.0,
        "volume": [1000.0, 100.0, 100.0, 100.0, 100.0],
    })
    msft = pd.DataFrame({
        "time": dates,
        "symbol": "MSFT",
        "open": 10.0,
        "high": 10.0,
        "low": 10.0,
        "close": 10.0,
        "volume": [100.0, 2000.0, 2000.0, 2000.0, 2000.0],
    })
    for frame in (aapl, msft):
        sym = frame["symbol"].iloc[0]
        store.write_symbol("polygon", sym, frame, "1d", False)
        store.write_symbol("polygon", sym, frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    out = db.get(
        universe={
            "kind": "ranked",
            "selector": {
                "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
                "top": 1,
                "rebalance": "1D",
                "asof_lag_sessions": 1,
                "eligibility": {"min_price": 1.0},
                "metric": {"kind": "rolling_share_volume", "lookback": 1, "agg": "mean", "min_periods": 1},
            },
        },
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    aapl_rows = out.xs("AAPL", level="symbol")
    msft_rows = out.xs("MSFT", level="symbol")
    assert bool(aapl_rows.loc[dates[0], "is_in_universe"]) is False
    assert bool(msft_rows.loc[dates[0], "is_in_universe"]) is False
    assert bool(aapl_rows.loc[dates[1], "is_in_universe"]) is True
    assert bool(msft_rows.loc[dates[1], "is_in_universe"]) is False
    assert bool(aapl_rows.loc[dates[2], "is_in_universe"]) is False
    assert bool(msft_rows.loc[dates[2], "is_in_universe"]) is True


def test_ranked_universe_asof_lag_counts_empty_input_sessions(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=3, freq="B")
    aapl = pd.DataFrame(
        {
            "time": dates,
            "symbol": "AAPL",
            "open": [10.0, 1.0, 10.0],
            "high": [10.0, 1.0, 10.0],
            "low": [10.0, 1.0, 10.0],
            "close": [10.0, 1.0, 10.0],
            "volume": [1000.0, 1000.0, 100.0],
        }
    )
    msft = pd.DataFrame(
        {
            "time": dates,
            "symbol": "MSFT",
            "open": [10.0, 1.0, 10.0],
            "high": [10.0, 1.0, 10.0],
            "low": [10.0, 1.0, 10.0],
            "close": [10.0, 1.0, 10.0],
            "volume": [100.0, 100.0, 1000.0],
        }
    )
    for frame in (aapl, msft):
        sym = frame["symbol"].iloc[0]
        store.write_symbol("polygon", sym, frame, "1d", False)
        store.write_symbol("polygon", sym, frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    out = db.get(
        universe={
            "kind": "ranked",
            "selector": {
                "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
                "top": 1,
                "rebalance": "1D",
                "asof_lag_sessions": 1,
                "eligibility": {"min_price": 5.0},
                "metric": {"kind": "rolling_share_volume", "lookback": 1, "agg": "mean", "min_periods": 1},
            },
        },
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    aapl_rows = out.xs("AAPL", level="symbol")
    assert set(out.index.get_level_values("symbol")) == {"AAPL"}
    assert bool(aapl_rows.loc[dates[1], "is_in_universe"]) is True
    assert bool(aapl_rows.loc[dates[2], "is_in_universe"]) is False


def test_ranked_universe_sync_refreshes_selector_input_before_membership(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=5, freq="B")
    aapl = pd.DataFrame(
        {
            "time": dates,
            "symbol": "AAPL",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [5_000.0] * len(dates),
        }
    )
    msft = pd.DataFrame(
        {
            "time": dates,
            "symbol": "MSFT",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [1_000.0] * len(dates),
        }
    )
    for frame in (aapl, msft):
        sym = frame["symbol"].iloc[0]
        store.write_symbol("polygon", sym, frame, "1d", False)
        store.write_symbol("polygon", sym, frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    seen = []

    def _fake_ensure_data(symbols, *, start, end, timeframe, source, market, force, source_opts=None):
        seen.append(
            {
                "symbols": list(symbols),
                "timeframe": timeframe,
                "source": source,
                "force": force,
            }
        )
        refreshed = msft.copy()
        refreshed["volume"] = 9_000.0
        store.write_symbol("polygon", "MSFT", refreshed, "1d", False)
        store.write_symbol("polygon", "MSFT", refreshed, "1d", True)

    monkeypatch.setattr(db, "_ensure_data", _fake_ensure_data)
    out = db.get(
        universe={
            "kind": "ranked",
            "selector": {
                "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
                "top": 1,
                "rebalance": "1D",
                "asof_lag_sessions": 0,
                "eligibility": {"min_price": 1.0},
                "metric": {"kind": "rolling_share_volume", "lookback": 1, "agg": "mean", "min_periods": 1},
            },
        },
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=True,
        source="polygon",
        columns=["close"],
    )
    assert seen
    assert seen[0]["timeframe"] == "1d"
    assert set(seen[0]["symbols"]) == {"AAPL", "MSFT"}
    assert set(out.index.get_level_values("symbol")) == {"MSFT"}
    assert out["is_in_universe"].all()


def test_ranked_universe_rejects_unsupported_selector_input_timeframe(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="selector.input.timeframe"):
        db.get(
            universe={
                "kind": "ranked",
                "selector": {
                    "input": {"source": "polygon", "timeframe": "5m", "adjusted": False},
                    "top": 1,
                    "rebalance": "1D",
                    "asof_lag_sessions": 0,
                    "eligibility": {"min_price": 1.0},
                    "metric": {"kind": "rolling_share_volume", "lookback": 5, "agg": "mean", "min_periods": 1},
                },
            },
            start="2020-01-01",
            end="2020-01-31",
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
        )


def test_ranked_universe_rejects_adjusted_selector_input(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="selector.input.adjusted"):
        db.get(
            universe={
                "kind": "ranked",
                "selector": {
                    "input": {"source": "polygon", "timeframe": "1d", "adjusted": True},
                    "top": 1,
                    "rebalance": "1D",
                    "asof_lag_sessions": 0,
                    "eligibility": {"min_price": 1.0},
                    "metric": {"kind": "rolling_share_volume", "lookback": 5, "agg": "mean", "min_periods": 1},
                },
            },
            start="2020-01-01",
            end="2020-01-31",
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
        )


def test_ranked_universe_rejects_unsupported_metric_kind(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="metric.kind"):
        db.get(
            universe={
                "kind": "ranked",
                "selector": {
                    "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
                    "top": 1,
                    "rebalance": "1D",
                    "asof_lag_sessions": 0,
                    "eligibility": {"min_price": 1.0},
                    "metric": {"kind": "rolling_turnover", "lookback": 5, "agg": "mean", "min_periods": 1},
                },
            },
            start="2020-01-01",
            end="2020-01-31",
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
        )


def test_ranked_universe_rejects_unsupported_rebalance(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="rebalance"):
        db.get(
            universe={
                "kind": "ranked",
                "selector": {
                    "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
                    "top": 1,
                    "rebalance": "1W",
                    "asof_lag_sessions": 0,
                    "eligibility": {"min_price": 1.0},
                    "metric": {"kind": "rolling_share_volume", "lookback": 5, "agg": "mean", "min_periods": 1},
                },
            },
            start="2020-01-01",
            end="2020-01-31",
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
        )


def test_ranked_universe_rejects_empty_membership_when_local_data_missing(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="empty membership"):
        db.get(
            universe={"kind": "ranked", "top": 1, "window": 5, "method": "mean", "by": "volume", "source": "polygon"},
            start="2020-01-01",
            end="2020-01-31",
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
        )


def test_ranked_universe_respects_max_symbols_universe(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=6, freq="B")
    for symbol, volume in (("AAPL", 5_000.0), ("MSFT", 4_000.0)):
        frame = pd.DataFrame(
            {
                "time": dates,
                "symbol": symbol,
                "open": 10.0,
                "high": 10.0,
                "low": 10.0,
                "close": 10.0,
                "volume": volume,
            }
        )
        store.write_symbol("polygon", symbol, frame, "1d", False)
        store.write_symbol("polygon", symbol, frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="Universe symbol count too large"):
        db.get(
            universe={"kind": "ranked", "top": 2, "window": 5, "method": "mean", "by": "volume", "source": "polygon"},
            start=str(dates[0].date()),
            end=str(dates[-1].date()),
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
            max_symbols_universe=1,
        )


def test_ranked_universe_membership_column_collision_raises(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=6, freq="B")
    frame = pd.DataFrame(
        {
            "time": dates,
            "symbol": "AAPL",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 5_000.0,
            "is_in_universe": False,
        }
    )
    store.write_symbol("polygon", "AAPL", frame, "1d", False)
    store.write_symbol("polygon", "AAPL", frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="membership_column"):
        db.get(
            universe={"kind": "ranked", "top": 1, "window": 5, "method": "mean", "by": "volume", "source": "polygon"},
            start=str(dates[0].date()),
            end=str(dates[-1].date()),
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
        )


def test_ranked_universe_extended_eligibility_filters_symbols(tmp_path):
    store = ParquetStore(tmp_path)
    a_dates = pd.bdate_range("2024-01-02", periods=280, freq="B")
    b_dates = pd.bdate_range("2024-12-02", periods=20, freq="B")
    c_dates = a_dates
    frames = {
        "A": pd.DataFrame({
            "time": a_dates, "symbol": "A",
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000.0,
        }),
        "B": pd.DataFrame({
            "time": b_dates, "symbol": "B",
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 10_000.0,
        }),
        "C": pd.DataFrame({
            "time": c_dates, "symbol": "C",
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100_000.0,
        }),
    }
    for symbol, frame in frames.items():
        store.write_symbol("polygon", symbol, frame, "1d", False)
        store.write_symbol("polygon", symbol, frame, "1d", True)
    store.write_tickers("polygon", pd.DataFrame([
        {"ticker": "A", "type": "CS"},
        {"ticker": "B", "type": "CS"},
        {"ticker": "C", "type": "ETF"},
    ]), merge=False)
    db = FlexData(str(tmp_path), show_progress=False)
    df = db.get(
        universe={
            "kind": "ranked",
            "top": 2,
            "window": 20,
            "method": "median",
            "by": "nominal",
            "source": "polygon",
            "asset_types": ["CS"],
            "asset_metadata_source": "polygon",
            "min_price": 5.0,
            "min_history_sessions": 252,
            "min_valid_bars_pct": 0.9,
        },
        start="2025-01-01",
        end="2025-01-31",
        source="polygon",
        timeframe="1d",
        adjusted=False,
        membership="filter",
        realtime=False,
        sync=False,
    )
    assert set(df.index.get_level_values("symbol").unique()) == {"A"}


def test_ranked_universe_diagnostics_reports_attrition_and_missing_otc(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=10, freq="B")
    for symbol, volume in (("A", 10_000.0), ("B", 1_000.0)):
        frame = pd.DataFrame({
            "time": dates, "symbol": symbol,
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": volume,
        })
        store.write_symbol("polygon", symbol, frame, "1d", False)
        store.write_symbol("polygon", symbol, frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    diag = db.universe_diagnostics(
        universe={
            "kind": "ranked",
            "top": 1,
            "window": 3,
            "method": "mean",
            "by": "volume",
            "source": "polygon",
            "exclude_otc": True,
        },
        start=str(dates[2].date()),
        end=str(dates[-1].date()),
        source="polygon",
        sync=False,
    )
    assert {"time", "decision_time", "eligible_symbols", "selected_symbols", "median_dollar_volume"}.issubset(diag.columns)
    assert diag["selected_symbols"].max() <= 1
    assert diag["otc_filter_requested"].all()
    assert not diag["otc_filter_applied"].any()
    assert (pd.to_datetime(diag["time"]) == pd.to_datetime(diag["decision_time"])).all()


def test_ranked_universe_get_warns_when_otc_filter_column_missing(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=10, freq="B")
    frame = pd.DataFrame({
        "time": dates,
        "symbol": "A",
        "open": 10.0,
        "high": 10.0,
        "low": 10.0,
        "close": 10.0,
        "volume": 10_000.0,
    })
    store.write_symbol("polygon", "A", frame, "1d", False)
    store.write_symbol("polygon", "A", frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    with patch("photondata.core.log") as mock_log:
        out = db.get(
            universe={
                "kind": "ranked",
                "top": 1,
                "window": 3,
                "method": "mean",
                "by": "volume",
                "source": "polygon",
                "exclude_otc": True,
            },
            start=str(dates[2].date()),
            end=str(dates[-1].date()),
            source="polygon",
            membership="filter",
            realtime=False,
            sync=False,
        )
    assert not out.empty
    assert any("exclude_otc=True requested" in str(call.args[0]) for call in mock_log.warning.call_args_list)


def test_ranked_universe_otc_warning_runs_after_selector_sync(tmp_path, monkeypatch):
    db = FlexData(str(tmp_path), show_progress=False)
    calls = []

    def fake_ensure_data(*args, **kwargs):
        calls.append("sync")

    def fake_warn(*args, **kwargs):
        calls.append("warn")

    def fake_ranked_pairs(*args, **kwargs):
        calls.append("query")
        return pd.DataFrame(columns=["time", "symbol"])

    monkeypatch.setattr(db, "_ensure_data", fake_ensure_data)
    monkeypatch.setattr(db, "_warn_if_otc_filter_unavailable", fake_warn)
    monkeypatch.setattr(db, "_ranked_selector_sync_symbols", lambda *args, **kwargs: ["A"])
    monkeypatch.setattr(db._store, "glob_path", lambda *args, **kwargs: str(tmp_path / "*.parquet"))
    monkeypatch.setattr("photondata.query.ranked_pairs", fake_ranked_pairs)

    with pytest.raises(ValueError, match="Ranked universe returned empty membership"):
        db.get(
            universe={
                "kind": "ranked",
                "top": 1,
                "window": 3,
                "method": "mean",
                "by": "volume",
                "source": "polygon",
                "exclude_otc": True,
            },
            start="2024-01-02",
            end="2024-01-12",
            source="polygon",
            membership="filter",
            realtime=False,
        )

    assert calls == ["sync", "warn", "query"]


def test_ranked_universe_explain_columns_are_opt_in_and_preserved_with_projection(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=10, freq="B")
    for symbol, volume in (("A", 10_000.0), ("B", 1_000.0)):
        frame = pd.DataFrame({
            "time": dates, "symbol": symbol,
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": volume,
        })
        store.write_symbol("polygon", symbol, frame, "1d", False)
        store.write_symbol("polygon", symbol, frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    universe = {"kind": "ranked", "top": 1, "window": 3, "method": "mean", "by": "volume", "source": "polygon"}
    explained = db.get(
        universe=universe,
        start=str(dates[2].date()),
        end=str(dates[-1].date()),
        source="polygon",
        columns=["close"],
        membership="column",
        universe_explain=True,
        realtime=False,
        sync=False,
    )
    explain_cols = {"universe_rank", "universe_metric", "universe_total_eligible", "universe_metric_window_count"}
    assert {"close", "is_in_universe"}.issubset(explained.columns)
    assert explain_cols.issubset(explained.columns)
    default = db.get(
        universe=universe,
        start=str(dates[2].date()),
        end=str(dates[-1].date()),
        source="polygon",
        membership="column",
        realtime=False,
        sync=False,
    )
    assert explain_cols.isdisjoint(default.columns)


def test_ranked_universe_explain_rejects_cached_materialization(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=10, freq="B")
    frame = pd.DataFrame({
        "time": dates, "symbol": "A",
        "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 10_000.0,
    })
    store.write_symbol("polygon", "A", frame, "1d", False)
    store.write_symbol("polygon", "A", frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="universe_explain=True"):
        db.get(
            universe={"kind": "ranked", "top": 1, "window": 3, "method": "mean", "by": "volume", "source": "polygon"},
            universe_materialization={"cache": True, "artifact": "final_output_panel", "chunk_freq": "YS", "warmup": "auto"},
            start=str(dates[2].date()),
            end=str(dates[-1].date()),
            source="polygon",
            membership="column",
            universe_explain=True,
            realtime=False,
            sync=False,
        )


def test_ranked_universe_explain_requires_membership_output(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=10, freq="B")
    frame = pd.DataFrame({
        "time": dates, "symbol": "A",
        "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 10_000.0,
    })
    store.write_symbol("polygon", "A", frame, "1d", False)
    store.write_symbol("polygon", "A", frame, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="membership output"):
        db.get(
            universe={"kind": "ranked", "top": 1, "window": 3, "method": "mean", "by": "volume", "source": "polygon"},
            start=str(dates[2].date()),
            end=str(dates[-1].date()),
            source="polygon",
            membership=None,
            universe_explain=True,
            realtime=False,
            sync=False,
        )


@pytest.mark.parametrize("market", ["crypto", "crypto-spot"])
def test_ranked_universe_rejects_crypto_markets(tmp_path, market):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="crypto"):
        db.get(
            universe={"kind": "ranked", "top": 1, "window": 5, "method": "mean", "by": "volume", "source": "polygon"},
            start="2020-01-01",
            end="2020-01-31",
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
            market=market,
        )


def test_ranked_universe_selector_input_source_is_separate_from_output_panel(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=6, freq="B")
    polygon_aapl = pd.DataFrame(
        {
            "time": dates,
            "symbol": "AAPL",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 5_000.0,
        }
    )
    polygon_msft = pd.DataFrame(
        {
            "time": dates,
            "symbol": "MSFT",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1_000.0,
        }
    )
    alpaca_raw_aapl = polygon_aapl.copy()
    alpaca_raw_aapl[["open", "high", "low", "close"]] = 77.0
    alpaca_raw_msft = polygon_msft.copy()
    alpaca_raw_msft[["open", "high", "low", "close"]] = 88.0
    alpaca_adj_aapl = alpaca_raw_aapl.copy()
    alpaca_adj_aapl[["open", "high", "low", "close"]] = 177.0
    alpaca_adj_msft = alpaca_raw_msft.copy()
    alpaca_adj_msft[["open", "high", "low", "close"]] = 188.0
    for source, symbol, raw_df, adj_df in [
        ("polygon", "AAPL", polygon_aapl, polygon_aapl),
        ("polygon", "MSFT", polygon_msft, polygon_msft),
        ("alpaca", "AAPL", alpaca_raw_aapl, alpaca_adj_aapl),
        ("alpaca", "MSFT", alpaca_raw_msft, alpaca_adj_msft),
    ]:
        store.write_symbol(source, symbol, raw_df, "1d", False)
        store.write_symbol(source, symbol, adj_df, "1d", True)
    db = FlexData(str(tmp_path), show_progress=False)
    spec = {
        "kind": "ranked",
        "selector": {
            "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
            "top": 1,
            "rebalance": "1D",
            "asof_lag_sessions": 0,
            "eligibility": {"min_price": 1.0},
            "metric": {"kind": "rolling_share_volume", "lookback": 1, "agg": "mean", "min_periods": 1},
        },
    }
    uncached = db.get(
        universe=spec,
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        adjusted=True,
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        columns=["close"],
    )
    cached = db.get(
        universe=spec,
        universe_materialization={"cache": True, "artifact": "final_output_panel", "chunk_freq": "YS", "warmup": "auto"},
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        adjusted=True,
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        columns=["close"],
    )
    pd.testing.assert_frame_equal(uncached, cached)
    assert set(uncached.index.get_level_values("symbol")) == {"AAPL"}
    assert uncached["close"].eq(177.0).all()


def test_ranked_universe_sync_refreshes_selector_input_before_membership(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=4, freq="B")
    polygon_aapl = pd.DataFrame(
        {
            "time": dates,
            "symbol": "AAPL",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [5_000.0, 5_000.0, 5_000.0, 5_000.0],
        }
    )
    polygon_msft = pd.DataFrame(
        {
            "time": dates,
            "symbol": "MSFT",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [1_000.0, 1_000.0, 1_000.0, 1_000.0],
        }
    )
    alpaca_aapl = polygon_aapl.copy()
    alpaca_aapl[["open", "high", "low", "close"]] = 77.0
    alpaca_msft = polygon_msft.copy()
    alpaca_msft[["open", "high", "low", "close"]] = 88.0
    for source_name, frame in (
        ("polygon", polygon_aapl),
        ("polygon", polygon_msft),
        ("alpaca", alpaca_aapl),
        ("alpaca", alpaca_msft),
    ):
        symbol = frame["symbol"].iloc[0]
        store.write_symbol(source_name, symbol, frame, "1d", False)
        store.write_symbol(source_name, symbol, frame, "1d", True)

    db = FlexData(str(tmp_path), show_progress=False)
    spec = {
        "kind": "ranked",
        "selector": {
            "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
            "top": 1,
            "rebalance": "1D",
            "asof_lag_sessions": 0,
            "eligibility": {"min_price": 1.0},
            "metric": {"kind": "rolling_share_volume", "lookback": 1, "agg": "mean", "min_periods": 1},
        },
    }

    baseline = db.get(
        universe=spec,
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="alpaca",
    )
    assert set(baseline.index.get_level_values("symbol")) == {"AAPL"}
    assert baseline.xs("AAPL", level="symbol")["is_in_universe"].all()
    assert baseline["close"].eq(77.0).all()

    sync_calls = []

    def _fake_ensure_data(symbols, *, start, end, timeframe, source, market, force, source_opts=None):
        sync_calls.append(
            {
                "symbols": list(symbols),
                "start": start,
                "end": end,
                "timeframe": timeframe,
                "source": source,
                "market": market,
                "force": force,
            }
        )
        if source == "polygon":
            refreshed_msft = polygon_msft.copy()
            refreshed_msft["volume"] = [9_000.0, 9_000.0, 9_000.0, 9_000.0]
            store.write_symbol("polygon", "MSFT", refreshed_msft, "1d", False)
            store.write_symbol("polygon", "MSFT", refreshed_msft, "1d", True)

    monkeypatch.setattr(db, "_ensure_data", _fake_ensure_data)
    synced = db.get(
        universe=spec,
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=True,
        source="alpaca",
    )

    assert sync_calls
    assert sync_calls[0]["source"] == "polygon"
    assert set(sync_calls[0]["symbols"]) == {"AAPL", "MSFT"}
    assert sync_calls[0]["timeframe"] == "1d"
    assert sync_calls[0]["market"] is None
    assert sync_calls[0]["force"] is False
    assert set(synced.index.get_level_values("symbol")) == {"MSFT"}
    assert synced.xs("MSFT", level="symbol")["is_in_universe"].all()
    assert synced["close"].eq(88.0).all()


def test_universe_requires_stack_for_membership(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="stack=True"):
        db.get(universe="sp500", membership="column", stack=False, sync=False, realtime=False)


def test_universe_rejects_futures_market(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="futures"):
        db.get(universe="sp500", market="futures", membership="column", sync=False, realtime=False)


def test_universe_accepts_index_symbol_shorthand(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=4)
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda index_symbol: [
        {"Code": "AAPL", "StartDate": str(dates[0].date()), "EndDate": str(dates[-1].date())},
    ])
    df = db.get(universe="GSPC.INDX", start=str(dates[0].date()), end=str(dates[-1].date()),
                timeframe="1d", membership="column", realtime=False, sync=False, source="polygon")
    assert "is_in_universe" in df.columns


def test_universe_membership_none_respects_stack_false(tmp_path, monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test")   # universe="sp500" reads EODHD only with a key
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=4)
    _ = _write_daily(store, "MSFT", start="2010-01-01", n=4)
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda index_symbol: [
        {"Code": "AAPL", "StartDate": str(dates[0].date()), "EndDate": str(dates[-1].date())},
        {"Code": "MSFT", "StartDate": str(dates[0].date()), "EndDate": str(dates[-1].date())},
    ])
    out = db.get(
        universe="sp500",
        start=str(dates[0].date()), end=str(dates[-1].date()),
        timeframe="1d",
        membership=None,
        stack=False,
        realtime=False,
        sync=False,
        source="polygon",
        columns="close",
    )
    assert not isinstance(out.index, pd.MultiIndex)
    assert out.shape[1] == 2  # AAPL, MSFT


def test_universe_realtime_columns_string_is_handled(tmp_path, monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test")   # universe="sp500" reads EODHD only with a key
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=4)
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda index_symbol: [
        {"Code": "AAPL", "StartDate": str(dates[0].date()), "EndDate": str(dates[-1].date())},
    ])
    captured = {}
    def fake_fetch(source, syms, columns):
        captured["columns"] = columns
        return pd.DataFrame()
    monkeypatch.setattr(db, "_fetch_realtime_candle", fake_fetch)
    # The snapshot is fetched only for a read reaching today (end=None) on a trading day.
    monkeypatch.setattr("photondata.sessions.is_us_equity_trading_day", lambda *_: True)
    _ = db.get(
        universe="sp500",
        start=str(dates[0].date()), end=None,
        timeframe="1d",
        membership="column",
        stack=True,
        realtime=True,
        sync=False,
        source="polygon",
        columns="close",
    )
    assert captured["columns"] == ["close"]


def test_universe_columns_projection_keeps_requested_plus_membership(tmp_path, monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test")   # universe="sp500" reads EODHD only with a key
    store = ParquetStore(tmp_path)
    dates = _write_daily(store, "AAPL", start="2010-01-01", n=4)
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda index_symbol: [
        {"Code": "AAPL", "StartDate": str(dates[0].date()), "EndDate": str(dates[-1].date())},
    ])
    df = db.get(
        universe="sp500",
        start=str(dates[0].date()), end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
        columns="close",
    )
    assert set(df.columns) == {"close", "is_in_universe"}
