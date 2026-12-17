"""Tests for the ranked-universe historical final_output_panel cache.

Key invariants covered here:
- cached ranked reads must match uncached reads for the same selector and output contract
- presentation controls (`columns`, `stack`, `membership`, `membership_column`) must not fragment cache identity
- stale chunks must rebuild when local parquet inputs change materially
- realtime overlays and auction-aware ranked reads must preserve current universe-path behavior
"""

import json
import time

import pandas as pd
import pytest

from photondata.connectors.alpaca_auctions import apply_auction_state_updates, write_auction_symbol
from photondata.core import FlexData
from photondata.ranked_universe import ranked_cache_root, stable_hash
from photondata.storage import ParquetStore


def _daily_frame(symbol: str, dates, *, close=10.0, volumes=None) -> pd.DataFrame:
    if volumes is None:
        volumes = [1000.0] * len(dates)
    return pd.DataFrame(
        {
            "time": dates,
            "symbol": symbol,
            "open": float(close),
            "high": float(close),
            "low": float(close),
            "close": float(close),
            "volume": list(volumes),
        }
    )


def _seed_daily(store: ParquetStore, source: str, symbol: str, dates, *, close=10.0, volumes=None):
    df = _daily_frame(symbol, dates, close=close, volumes=volumes)
    store.write_symbol(source, symbol, df, "1d", False)
    store.write_symbol(source, symbol, df, "1d", True)
    return df


def _seed_daily_versions(
    store: ParquetStore,
    source: str,
    symbol: str,
    dates,
    *,
    raw_close: float,
    adjusted_close: float,
    volumes=None,
):
    raw = _daily_frame(symbol, dates, close=raw_close, volumes=volumes)
    adjusted = _daily_frame(symbol, dates, close=adjusted_close, volumes=volumes)
    store.write_symbol(source, symbol, raw, "1d", False)
    store.write_symbol(source, symbol, adjusted, "1d", True)
    return raw, adjusted


def _ranked_volume_spec(source: str = "polygon", *, lag_sessions: int = 0):
    return {
        "kind": "ranked",
        "selector": {
            "input": {"source": source, "timeframe": "1d", "adjusted": False},
            "top": 1,
            "rebalance": "1D",
            "asof_lag_sessions": lag_sessions,
            "eligibility": {"min_price": 1.0},
            "metric": {"kind": "rolling_share_volume", "lookback": 5, "agg": "mean", "min_periods": 1},
        },
    }


def _cache_policy():
    return {"cache": True, "artifact": "final_output_panel", "chunk_freq": "YS", "warmup": "auto"}


def test_ranked_universe_selector_uses_raw_prices_when_output_is_adjusted(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=6, freq="B")
    _seed_daily_versions(store, "polygon", "SPLT", dates, raw_close=10.0, adjusted_close=1.0, volumes=[1_000.0] * len(dates))
    _seed_daily_versions(store, "polygon", "LOWP", dates, raw_close=4.0, adjusted_close=400.0, volumes=[1_000_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)

    spec = _ranked_volume_spec()
    spec["selector"]["eligibility"]["min_price"] = 5.0
    spec["selector"]["metric"] = {"kind": "rolling_dollar_volume", "lookback": 2, "agg": "mean", "min_periods": 1}
    out = db.get(
        universe=spec,
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        adjusted=True,
        membership="filter",
        realtime=False,
        sync=False,
        source="polygon",
        columns=["close"],
    )

    assert set(out.index.get_level_values("symbol")) == {"SPLT"}
    assert out["close"].eq(1.0).all()


def test_ranked_universe_cached_matches_uncached_across_year_chunks(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2019-12-20", periods=20, freq="B")
    _seed_daily(store, "polygon", "SYM0", dates, volumes=[10_000.0] * len(dates))
    _seed_daily(store, "polygon", "SYM1", dates, volumes=[9_000.0] * len(dates))
    _seed_daily(store, "polygon", "SYM2", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    uncached = db.get(
        universe=_ranked_volume_spec(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    cached = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    pd.testing.assert_frame_equal(uncached, cached)


def test_ranked_universe_cache_reuses_chunks_across_presentations(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2019-12-20", periods=20, freq="B")
    _seed_daily(store, "polygon", "SYM0", dates, volumes=[10_000.0] * len(dates))
    _seed_daily(store, "polygon", "SYM1", dates, volumes=[9_000.0] * len(dates))
    _seed_daily(store, "polygon", "SYM2", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    _ = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    cache_root = ranked_cache_root(tmp_path)
    initial_chunks = sorted(cache_root.rglob("manifest.json"))
    assert len(initial_chunks) == 2

    wide = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership=None,
        stack=False,
        columns="close",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert list(wide.columns) == ["SYM0"]
    assert sorted(cache_root.rglob("manifest.json")) == initial_chunks

    filtered = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        membership_column="member_flag",
        columns=["close"],
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert "member_flag" in filtered.columns
    assert filtered["member_flag"].all()
    assert sorted(cache_root.rglob("manifest.json")) == initial_chunks


def test_ranked_universe_cache_manifest_records_dependency_snapshot(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=8, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[5_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    _ = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    manifest_path = next(ranked_cache_root(tmp_path).rglob("manifest.json"))
    with open(manifest_path) as handle:
        manifest = json.load(handle)
    assert "dependency_snapshot" in manifest
    assert set(manifest["dependency_snapshot"]) >= {"selector_input", "output"}
    assert stable_hash(manifest["dependency_snapshot"]) == manifest["dependency_digest"]


def test_ranked_universe_cached_membership_filter_matches_column_projection(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=8, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[5_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    column_view = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
        columns=["close"],
    )
    filtered_view = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="polygon",
        columns=["close"],
    )
    expected = column_view[column_view["is_in_universe"]].copy()
    pd.testing.assert_frame_equal(expected, filtered_view)


def test_ranked_universe_cache_requires_finite_bounds(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=6, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[2_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="explicit start and end"):
        db.get(
            universe=_ranked_volume_spec(),
            universe_materialization=_cache_policy(),
            start=str(dates[0].date()),
            end=None,
            timeframe="1d",
            membership="column",
            realtime=False,
            sync=False,
            source="polygon",
        )


def test_ranked_universe_cache_invalidates_after_local_bar_change(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=6, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[2_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    before = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    time.sleep(0.05)
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[5_000.0] * len(dates))
    after = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert not before.equals(after)
    assert after.xs("MSFT", level="symbol")["is_in_universe"].all()


def test_ranked_universe_cache_invalidates_after_auction_change(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=3, freq="B")
    _seed_daily(store, "alpaca", "AAPL", dates, volumes=[5_000.0, 5_000.0, 5_000.0])
    _seed_daily(store, "alpaca", "MSFT", dates, volumes=[1_000.0, 1_000.0, 1_000.0])
    write_auction_symbol(
        tmp_path,
        "AAPL",
        pd.DataFrame({"time": [dates[1]], "open_auction": [20.0], "close_auction": [21.0], "open_auction_volume": [100.0], "close_auction_volume": [101.0]}),
    )
    write_auction_symbol(
        tmp_path,
        "MSFT",
        pd.DataFrame({"time": [dates[1]], "open_auction": [15.0], "close_auction": [16.0], "open_auction_volume": [90.0], "close_auction_volume": [91.0]}),
    )
    apply_auction_state_updates(tmp_path, {"AAPL": dates[1], "MSFT": dates[1]})
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    before = db.get(
        universe=_ranked_volume_spec(source="alpaca"),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        columns=["open_auction"],
        get_true_open_close_auction_prices=True,
    )
    time.sleep(0.05)
    write_auction_symbol(
        tmp_path,
        "AAPL",
        pd.DataFrame({"time": [dates[1]], "open_auction": [77.0], "close_auction": [21.0], "open_auction_volume": [100.0], "close_auction_volume": [101.0]}),
    )
    after = db.get(
        universe=_ranked_volume_spec(source="alpaca"),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        columns=["open_auction"],
        get_true_open_close_auction_prices=True,
    )
    auction_date = pd.Timestamp("2024-01-03")
    assert before.loc[(auction_date, "AAPL"), "open_auction"] == 20.0
    assert after.loc[(auction_date, "AAPL"), "open_auction"] == 77.0


def test_ranked_universe_cache_key_changes_with_selector_semantics(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=10, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[2_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    _ = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    initial = len(list(ranked_cache_root(tmp_path).rglob("manifest.json")))
    spec = _ranked_volume_spec()
    spec["selector"]["metric"]["lookback"] = 3
    _ = db.get(
        universe=spec,
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert len(list(ranked_cache_root(tmp_path).rglob("manifest.json"))) > initial


def test_ranked_universe_cache_reuses_semantically_equivalent_selector_specs(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=10, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[2_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    _ = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    initial = len(list(ranked_cache_root(tmp_path).rglob("manifest.json")))
    equivalent_spec = {
        "kind": "ranked",
        "selector": {
            "input": {"source": "POLYGON", "timeframe": "1D", "adjusted": "false"},
            "top": "1",
            "rebalance": "1d",
            "asof_lag_sessions": "0",
            "eligibility": {"min_price": "1.0"},
            "metric": {"kind": "ROLLING_SHARE_VOLUME", "lookback": "5", "agg": "MEAN", "min_periods": "1", "ewm_alpha": "0.9"},
        },
    }
    _ = db.get(
        universe=equivalent_spec,
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert len(list(ranked_cache_root(tmp_path).rglob("manifest.json"))) == initial


def test_ranked_universe_cache_key_changes_with_output_contract(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=3, freq="B")
    _seed_daily(store, "alpaca", "AAPL", dates, volumes=[5_000.0, 5_000.0, 5_000.0])
    _seed_daily(store, "alpaca", "MSFT", dates, volumes=[1_000.0, 1_000.0, 1_000.0])
    write_auction_symbol(
        tmp_path,
        "AAPL",
        pd.DataFrame({"time": [dates[1]], "open_auction": [20.0], "close_auction": [21.0], "open_auction_volume": [100.0], "close_auction_volume": [101.0]}),
    )
    write_auction_symbol(
        tmp_path,
        "MSFT",
        pd.DataFrame({"time": [dates[1]], "open_auction": [15.0], "close_auction": [16.0], "open_auction_volume": [90.0], "close_auction_volume": [91.0]}),
    )
    apply_auction_state_updates(tmp_path, {"AAPL": dates[1], "MSFT": dates[1]})
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    _ = db.get(
        universe=_ranked_volume_spec(source="alpaca"),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        get_true_open_close_auction_prices=True,
    )
    initial = len(list(ranked_cache_root(tmp_path).rglob("manifest.json")))
    _ = db.get(
        universe=_ranked_volume_spec(source="alpaca"),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        get_true_open_close_auction_prices=True,
        source_opts={"auction_include_diagnostics": True},
    )
    assert len(list(ranked_cache_root(tmp_path).rglob("manifest.json"))) > initial


def test_ranked_universe_cached_tie_breaking_matches_uncached(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=6, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[2_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[2_000.0] * len(dates))
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    uncached = db.get(
        universe=_ranked_volume_spec(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="polygon",
    )
    cached = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="polygon",
    )
    assert set(uncached.index.get_level_values("symbol")) == {"AAPL"}
    pd.testing.assert_frame_equal(uncached, cached)


def test_ranked_universe_cached_realtime_current_day_uses_last_known_membership(monkeypatch, tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=4, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[5_000.0, 5_000.0, 5_000.0, 5_000.0])
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0, 1_000.0, 1_000.0, 1_000.0])
    fixed_now = pd.Timestamp("2024-01-08 12:00:00", tz="US/Eastern")

    def _fake_now(tz=None):
        if tz is None:
            return fixed_now.tz_localize(None)
        return fixed_now.tz_convert(tz)

    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))
    db = FlexData(str(tmp_path), show_progress=False)

    def _fake_snapshot(source, syms, columns):
        return pd.DataFrame(
            {
                "time": [pd.Timestamp("2024-01-08")],
                "symbol": ["AAPL"],
                "open": [11.0],
                "high": [11.0],
                "low": [11.0],
                "close": [11.0],
                "volume": [123.0],
            }
        )

    monkeypatch.setattr(db, "_fetch_realtime_candle", _fake_snapshot)
    out = db.get(
        universe=_ranked_volume_spec(lag_sessions=1),
        universe_materialization=_cache_policy(),
        start=str(dates[0].date()),
        end="2024-01-08",
        timeframe="1d",
        membership="column",
        realtime=True,
        sync=False,
        source="polygon",
        columns="close",
    )
    assert bool(out.loc[(pd.Timestamp("2024-01-08"), "AAPL"), "is_in_universe"]) is True


def test_ranked_universe_cached_realtime_preserves_membership_limiter_semantics(monkeypatch, tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=4, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[5_000.0, 5_000.0, 1_000.0, 1_000.0])
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0, 1_000.0, 5_000.0, 5_000.0])
    fixed_now = pd.Timestamp("2024-01-08 12:00:00", tz="US/Eastern")

    def _fake_now(tz=None):
        if tz is None:
            return fixed_now.tz_localize(None)
        return fixed_now.tz_convert(tz)

    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))
    db = FlexData(str(tmp_path), show_progress=False)
    seen_calls = []

    def _fake_snapshot(source, syms, columns):
        seen_calls.append(list(syms))
        return pd.DataFrame(
            {
                "time": [pd.Timestamp("2024-01-08")],
                "symbol": [syms[0]],
                "open": [11.0],
                "high": [11.0],
                "low": [11.0],
                "close": [11.0],
                "volume": [123.0],
            }
        ) if syms else pd.DataFrame()

    monkeypatch.setattr(db, "_fetch_realtime_candle", _fake_snapshot)
    spec = _ranked_volume_spec()
    spec["selector"]["metric"]["lookback"] = 1
    common_kwargs = dict(
        universe=spec,
        universe_materialization=_cache_policy(),
        start=str(dates[0].date()),
        end="2024-01-08",
        timeframe="1d",
        realtime=True,
        sync=False,
        source="polygon",
        columns="close",
        realtime_max_symbols=1,
    )
    db.get(membership="column", **common_kwargs)
    assert seen_calls[-1] == ["MSFT"]
    db.get(membership=None, **common_kwargs)
    assert len(seen_calls) == 1


def test_ranked_universe_cached_realtime_respects_max_output_rows(monkeypatch, tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=4, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[5_000.0] * len(dates))
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0] * len(dates))
    fixed_now = pd.Timestamp("2024-01-08 12:00:00", tz="US/Eastern")

    def _fake_now(tz=None):
        if tz is None:
            return fixed_now.tz_localize(None)
        return fixed_now.tz_convert(tz)

    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))
    db = FlexData(str(tmp_path), show_progress=False)

    def _fake_snapshot(source, syms, columns):
        return pd.DataFrame(
            {
                "time": [pd.Timestamp("2024-01-08")],
                "symbol": ["AAPL"],
                "open": [11.0],
                "high": [11.0],
                "low": [11.0],
                "close": [11.0],
                "volume": [123.0],
            }
        )

    monkeypatch.setattr(db, "_fetch_realtime_candle", _fake_snapshot)
    with pytest.raises(ValueError, match="Universe output too large"):
        db.get(
            universe=_ranked_volume_spec(),
            universe_materialization=_cache_policy(),
            start=str(dates[0].date()),
            end="2024-01-08",
            timeframe="1d",
            membership="column",
            realtime=True,
            sync=False,
            source="polygon",
            columns="close",
            max_output_rows=4,
        )


def test_ranked_universe_cached_realtime_matches_uncached(monkeypatch, tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=4, freq="B")
    _seed_daily(store, "polygon", "AAPL", dates, volumes=[5_000.0, 5_000.0, 5_000.0, 5_000.0])
    _seed_daily(store, "polygon", "MSFT", dates, volumes=[1_000.0, 1_000.0, 1_000.0, 1_000.0])
    fixed_now = pd.Timestamp("2024-01-08 12:00:00", tz="US/Eastern")

    def _fake_now(tz=None):
        if tz is None:
            return fixed_now.tz_localize(None)
        return fixed_now.tz_convert(tz)

    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))
    db = FlexData(str(tmp_path), show_progress=False)

    def _fake_snapshot(source, syms, columns):
        return pd.DataFrame(
            {
                "time": [pd.Timestamp("2024-01-08")],
                "symbol": ["AAPL"],
                "open": [11.0],
                "high": [11.0],
                "low": [11.0],
                "close": [11.0],
                "volume": [123.0],
            }
        )

    monkeypatch.setattr(db, "_fetch_realtime_candle", _fake_snapshot)
    start = str(dates[0].date())
    end = "2024-01-08"
    uncached = db.get(
        universe=_ranked_volume_spec(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=True,
        sync=False,
        source="polygon",
        columns="close",
    )
    cached = db.get(
        universe=_ranked_volume_spec(),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="column",
        realtime=True,
        sync=False,
        source="polygon",
        columns="close",
    )
    pd.testing.assert_frame_equal(uncached, cached)


def test_ranked_universe_cached_auction_path_matches_uncached(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=3, freq="B")
    _seed_daily(store, "alpaca", "AAPL", dates, volumes=[5_000.0, 5_000.0, 5_000.0])
    _seed_daily(store, "alpaca", "MSFT", dates, volumes=[1_000.0, 1_000.0, 1_000.0])
    write_auction_symbol(
        tmp_path,
        "AAPL",
        pd.DataFrame({"time": [dates[1]], "open_auction": [20.0], "close_auction": [21.0], "open_auction_volume": [100.0], "close_auction_volume": [101.0]}),
    )
    write_auction_symbol(
        tmp_path,
        "MSFT",
        pd.DataFrame({"time": [dates[1]], "open_auction": [15.0], "close_auction": [16.0], "open_auction_volume": [90.0], "close_auction_volume": [91.0]}),
    )
    apply_auction_state_updates(tmp_path, {"AAPL": dates[1], "MSFT": dates[1]})
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    uncached = db.get(
        universe=_ranked_volume_spec(source="alpaca"),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        columns=["open_auction"],
        get_true_open_close_auction_prices=True,
    )
    cached = db.get(
        universe=_ranked_volume_spec(source="alpaca"),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        columns=["open_auction"],
        get_true_open_close_auction_prices=True,
    )
    pd.testing.assert_frame_equal(uncached, cached)


def test_ranked_universe_cached_auction_strict_is_post_load_validation(tmp_path):
    store = ParquetStore(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=3, freq="B")
    _seed_daily(store, "alpaca", "AAPL", dates, volumes=[5_000.0, 5_000.0, 5_000.0])
    _seed_daily(store, "alpaca", "MSFT", dates, volumes=[1_000.0, 1_000.0, 1_000.0])
    write_auction_symbol(
        tmp_path,
        "AAPL",
        pd.DataFrame({"time": [dates[1]], "open_auction": [20.0], "open_auction_volume": [100.0]}),
    )
    write_auction_symbol(
        tmp_path,
        "MSFT",
        pd.DataFrame({"time": [dates[1]], "open_auction": [15.0], "open_auction_volume": [90.0]}),
    )
    apply_auction_state_updates(tmp_path, {"AAPL": dates[1], "MSFT": dates[1]})
    db = FlexData(str(tmp_path), show_progress=False)
    start = str(dates[0].date())
    end = str(dates[-1].date())
    _ = db.get(
        universe=_ranked_volume_spec(source="alpaca"),
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1d",
        membership="filter",
        realtime=False,
        sync=False,
        source="alpaca",
        columns=["close_auction"],
        get_true_open_close_auction_prices=True,
    )
    chunk_count = len(list(ranked_cache_root(tmp_path).rglob("manifest.json")))
    with pytest.raises(ValueError, match="close_auction"):
        db.get(
            universe=_ranked_volume_spec(source="alpaca"),
            universe_materialization=_cache_policy(),
            start=start,
            end=end,
            timeframe="1d",
            membership="filter",
            realtime=False,
            sync=False,
            source="alpaca",
            columns=["close_auction"],
            get_true_open_close_auction_prices=True,
            source_opts={"auction_strict": True},
        )
    assert len(list(ranked_cache_root(tmp_path).rglob("manifest.json"))) == chunk_count


def test_ranked_universe_cached_intraday_output_inherits_daily_membership(tmp_path):
    store = ParquetStore(tmp_path)
    days = pd.bdate_range("2024-01-02", periods=2, freq="B")
    aapl_daily = pd.DataFrame(
        {
            "time": days,
            "symbol": "AAPL",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [5_000.0, 1_000.0],
        }
    )
    msft_daily = pd.DataFrame(
        {
            "time": days,
            "symbol": "MSFT",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [1_000.0, 5_000.0],
        }
    )
    for frame in (aapl_daily, msft_daily):
        symbol = frame["symbol"].iloc[0]
        store.write_symbol("polygon", symbol, frame, "1d", False)
        store.write_symbol("polygon", symbol, frame, "1d", True)

    def _intraday_frame(symbol: str, close_value: float) -> pd.DataFrame:
        times = pd.to_datetime([
            "2024-01-02 14:30:00",
            "2024-01-02 14:31:00",
            "2024-01-03 14:30:00",
            "2024-01-03 14:31:00",
        ])
        return pd.DataFrame(
            {
                "time": times,
                "symbol": symbol,
                "open": close_value,
                "high": close_value,
                "low": close_value,
                "close": close_value,
                "volume": [10.0, 11.0, 12.0, 13.0],
            }
        )

    store.write_symbol("polygon", "AAPL", _intraday_frame("AAPL", 101.0), "1m", False)
    store.write_symbol("polygon", "MSFT", _intraday_frame("MSFT", 202.0), "1m", False)
    store.set_intraday_time_basis_utc("polygon")

    db = FlexData(str(tmp_path), show_progress=False)
    spec = _ranked_volume_spec()
    spec["selector"]["metric"]["lookback"] = 1
    spec["selector"]["metric"]["min_periods"] = 1
    start = str(days[0].date())
    end = str(days[-1].date())
    uncached = db.get(
        universe=spec,
        start=start,
        end=end,
        timeframe="1m",
        adjusted=False,
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
        columns=["close"],
    )
    cached = db.get(
        universe=spec,
        universe_materialization=_cache_policy(),
        start=start,
        end=end,
        timeframe="1m",
        adjusted=False,
        membership="column",
        realtime=False,
        sync=False,
        source="polygon",
        columns=["close"],
    )
    pd.testing.assert_frame_equal(uncached, cached)
    assert bool(uncached.loc[(pd.Timestamp("2024-01-02 09:30:00"), "AAPL"), "is_in_universe"]) is True
    assert bool(uncached.loc[(pd.Timestamp("2024-01-02 09:30:00"), "MSFT"), "is_in_universe"]) is False
    assert bool(uncached.loc[(pd.Timestamp("2024-01-03 09:30:00"), "AAPL"), "is_in_universe"]) is False
    assert bool(uncached.loc[(pd.Timestamp("2024-01-03 09:30:00"), "MSFT"), "is_in_universe"]) is True