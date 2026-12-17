"""Crypto read-path aggregation: additive kline fields are summed and buckets sit on fixed UTC boundaries.
Equities and futures aggregation is unchanged."""
import numpy as np
import pandas as pd
import pytest

from photondata.core import FlexData, _aggregate_intraday_df


def _bars_5m(start="2024-01-08 00:00", periods=288, drop=()):
    idx = pd.date_range(start, periods=periods, freq="5min")
    idx = idx[~idx.isin(pd.DatetimeIndex(drop))]
    n = len(idx)
    return pd.DataFrame({
        "open": np.arange(n, dtype=float) + 100, "high": np.arange(n, dtype=float) + 101,
        "low": np.arange(n, dtype=float) + 99, "close": np.arange(n, dtype=float) + 100.5,
        "volume": 1.0, "quote_volume": 10.0, "trades": pd.array([3] * n, dtype="Int64"),
        "taker_buy_volume": 0.5, "taker_buy_quote_volume": 5.0,
    }, index=idx)


def _crypto(df, tf):
    return _aggregate_intraday_df(df, tf, tz_groupby="UTC", crypto=True)


def test_complete_5m_to_10m_sums_additive_fields():
    out = _crypto(_bars_5m(), "10m")
    assert len(out) == 144 and out.index[0] == pd.Timestamp("2024-01-08 00:00")
    first = out.iloc[0]
    assert (first["volume"], first["quote_volume"], first["trades"]) == (2.0, 20.0, 6)
    assert (first["taker_buy_volume"], first["taker_buy_quote_volume"]) == (1.0, 10.0)
    assert (first["open"], first["close"], first["high"], first["low"]) == (100.0, 101.5, 102.0, 99.0)


def test_incomplete_bucket_keeps_boundaries():
    out = _crypto(_bars_5m(drop=["2024-01-08 00:15"]), "10m")
    assert out.index[:3].tolist() == [pd.Timestamp("2024-01-08 00:00"), pd.Timestamp("2024-01-08 00:10"),
                                      pd.Timestamp("2024-01-08 00:20")]
    assert out["quote_volume"].iloc[:3].tolist() == [20.0, 10.0, 20.0]


def test_missing_midnight_bar_does_not_shift_buckets():
    out = _crypto(_bars_5m(drop=["2024-01-08 00:00"]), "10m")
    assert out.index[:2].tolist() == [pd.Timestamp("2024-01-08 00:00"), pd.Timestamp("2024-01-08 00:10")]
    assert out["trades"].iloc[:2].tolist() == [3, 6]
    assert out["open"].iloc[1] == 101.0   # the 00:10 bar opens the 00:10 bucket


@pytest.mark.parametrize("tf,n,second", [("10m", 288, "00:10"), ("20m", 144, "00:20"),
                                          ("30m", 96, "00:30"), ("1h", 48, "01:00")])
def test_bucket_sizes_on_utc_boundaries(tf, n, second):
    # Two days starting at 00:05 on day one (midnight bar missing): labels still on the UTC grid.
    out = _crypto(_bars_5m("2024-01-08 00:05", periods=575), tf)
    assert len(out) == n
    assert out.index[1] == pd.Timestamp(f"2024-01-08 {second}")
    assert (out.index.minute % (int(tf[:-1]) if tf.endswith("m") else 60) == 0).all()
    assert out["quote_volume"].sum() == 575 * 10.0


def test_crypto_get_reads_fixed_buckets(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    bars = _bars_5m(drop=["2024-01-08 00:00"])
    db._store.write_symbol("binance/crypto", "BTCUSDT", bars, "5m", False)
    out = db.get("BTCUSDT", timeframe="10m", market="crypto", sync=False)
    assert out.index[0] == pd.Timestamp("2024-01-08 00:00") and out["quote_volume"].iloc[:2].tolist() == [10.0, 20.0]


def test_equities_aggregation_unchanged():
    # Equity/futures path: first observed bar anchors the session, unknown numeric columns keep last.
    idx = pd.date_range("2024-01-08 14:35", periods=6, freq="5min")   # 09:30 ET bar missing
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1.0,
                       "quote_volume": np.arange(6, dtype=float)}, index=idx)
    out = _aggregate_intraday_df(df, "10m")
    assert out.index.tolist() == [pd.Timestamp("2024-01-08 14:35"), pd.Timestamp("2024-01-08 14:45"),
                                  pd.Timestamp("2024-01-08 14:55")]
    assert out["quote_volume"].tolist() == [1.0, 3.0, 5.0] and out["volume"].tolist() == [2.0, 2.0, 2.0]
