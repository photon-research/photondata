"""Optional live smoke/e2e tests for Alpaca connector.

These tests are skipped unless Alpaca credentials are available via env/config.
"""
from __future__ import annotations
from functools import lru_cache
import os
import pandas as pd
import pytest
import requests
from photondata.connectors.alpaca import AlpacaConnector


def _has_alpaca_keys() -> bool:
    key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    sec = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if key and sec:
        return True
    try:
        from photondata.config import get_secret
        return bool(
            get_secret("alpaca_api_key", "ALPACA_API_KEY", "APCA_API_KEY_ID")
            and get_secret("alpaca_secret_key", "ALPACA_SECRET_KEY", "APCA_API_SECRET_KEY")
        )
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _has_alpaca_keys(),
    reason="Alpaca API credentials not available (env or config)",
)


@lru_cache(maxsize=1)
def _require_alpaca_auction_access() -> None:
    c = AlpacaConnector()
    headers = {
        "APCA-API-KEY-ID": c.api_key,
        "APCA-API-SECRET-KEY": c._secret_key,
        "accept": "application/json",
    }
    response = requests.get(
        "https://data.alpaca.markets/v2/stocks/AAPL/auctions",
        headers=headers,
        params={"start": "2024-06-03", "end": "2024-06-05", "limit": 1, "feed": "sip"},
        timeout=30,
    )
    if response.status_code == 403:
        pytest.skip("Alpaca SIP auction entitlement not available")
    response.raise_for_status()


def test_live_download_daily_smoke():
    c = AlpacaConnector()
    df = c.download_bars("AAPL", "1d", "2024-01-02", "2024-01-10", adjusted=True)
    assert not df.empty
    assert {"time", "symbol", "open", "high", "low", "close", "volume"}.issubset(df.columns)
    assert (df["symbol"] == "AAPL").all()


def test_live_download_intraday_smoke():
    c = AlpacaConnector(feed="iex")
    df = c.download_bars("AAPL", "5m", "2024-06-03", "2024-06-03", adjusted=False)
    assert not df.empty
    assert {"time", "symbol", "open", "high", "low", "close", "volume"}.issubset(df.columns)
    assert df["time"].dt.tz is None


def test_live_snapshot_smoke():
    c = AlpacaConnector()
    df = c.snapshot(["AAPL", "MSFT"])
    assert isinstance(df, pd.DataFrame)
    if not df.empty:
        assert {"time", "symbol", "close"}.issubset(df.columns)


def test_live_list_symbols_smoke():
    c = AlpacaConnector()
    out = c.list_symbols(market="stocks", type="CS")
    assert isinstance(out, list)
    if out:
        assert "ticker" in out[0]


def test_live_primary_auction_daily_smoke():
    _require_alpaca_auction_access()
    c = AlpacaConnector()
    out = c.download_primary_auction_daily(["AAPL", "MSFT", "SPY"], "2024-06-03", "2024-06-05")
    assert isinstance(out, dict)
    assert {"daily", "processed_symbols", "coverage_updates"}.issubset(out)
    daily = out["daily"]
    assert isinstance(daily, pd.DataFrame)
    assert not daily.empty
    assert {"time", "symbol", "open_auction", "close_auction"}.issubset(daily.columns)
    assert daily["time"].dt.tz is None
    assert {"AAPL", "MSFT"}.issubset(set(daily["symbol"].unique()))


def test_live_auction_events_multi_smoke():
    _require_alpaca_auction_access()
    c = AlpacaConnector()
    events, processed = c.download_auction_events_multi(["AAPL", "MSFT", "SPY"], "2024-06-03", "2024-06-05")
    assert not events.empty
    assert {"symbol", "event_ts", "price", "size", "exchange", "condition", "side"}.issubset(events.columns)
    assert {"AAPL", "MSFT"}.issubset(set(processed))


def test_live_flexdata_get_true_auction_prices_e2e(tmp_path):
    _require_alpaca_auction_access()
    from photondata.core import FlexData
    db = FlexData(str(tmp_path), show_progress=False)
    result = db.download("AAPL", source="alpaca", timeframe="1d", start="2024-06-03", end="2024-06-05")
    assert result["success"] >= 1
    out = db.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        start="2024-06-03",
        end="2024-06-05",
        adjusted=False,
        realtime=False,
        sync=True,
        get_true_open_close_auction_prices=True,
    )
    assert not out.empty
    assert {"open_auction", "close_auction"}.issubset(out.columns)
    assert out[["open_auction", "close_auction"]].notna().any().any()


def test_live_flexdata_swap_true_auction_prices_e2e(tmp_path):
    _require_alpaca_auction_access()
    from photondata.core import FlexData
    db = FlexData(str(tmp_path), show_progress=False)
    result = db.download("AAPL", source="alpaca", timeframe="1d", start="2024-06-03", end="2024-06-05")
    assert result["success"] >= 1
    base = db.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        start="2024-06-03",
        end="2024-06-05",
        adjusted=False,
        realtime=False,
        sync=False,
    )
    swapped = db.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        start="2024-06-03",
        end="2024-06-05",
        adjusted=False,
        realtime=False,
        sync=True,
        get_true_open_close_auction_prices=True,
        swap_open_close_with_true_auction_prices=True,
    )
    open_mask = swapped["open_auction"].notna()
    close_mask = swapped["close_auction"].notna()
    assert open_mask.any() or close_mask.any()
    if open_mask.any():
        assert (swapped.loc[open_mask, "open"] == swapped.loc[open_mask, "open_auction"]).all()
    if (~open_mask).any():
        assert (swapped.loc[~open_mask, "open"] == base.loc[~open_mask, "open"]).all()
    if close_mask.any():
        assert (swapped.loc[close_mask, "close"] == swapped.loc[close_mask, "close_auction"]).all()
    if (~close_mask).any():
        assert (swapped.loc[~close_mask, "close"] == base.loc[~close_mask, "close"]).all()


def test_live_flexdata_download_get_e2e(tmp_path):
    from photondata.core import FlexData
    db = FlexData(str(tmp_path), show_progress=False)
    result = db.download("AAPL", source="alpaca", timeframe="1d", start="2024-01-02", end="2024-01-10")
    assert result["success"] >= 1
    out = db.get("AAPL", source="alpaca", timeframe="1d", adjusted=True, realtime=False, sync=False)
    assert not out.empty
    assert "close" in out.columns


def test_live_flexdata_download_get_intraday_e2e(tmp_path):
    from photondata.core import FlexData
    db = FlexData(str(tmp_path), show_progress=False)
    result = db.download("AAPL", source="alpaca", timeframe="5m", start="2024-06-03", end="2024-06-03")
    assert result["success"] >= 1
    out = db.get(
        "AAPL",
        source="alpaca",
        timeframe="5m",
        adjusted=False,
        realtime=False,
        sync=False,
        session="rth",
    )
    assert not out.empty
    assert "close" in out.columns


# ── Bulk (multi-symbol) live tests ──

def test_live_multi_daily_connector_smoke():
    """Multi-symbol daily bars via connector.download_bars_multi."""
    c = AlpacaConnector()
    df = c.download_bars_multi(["AAPL", "MSFT", "SPY"], "1d", "2024-01-02", "2024-01-10", adjusted=True)
    assert not df.empty
    assert {"time", "symbol", "open", "high", "low", "close", "volume"}.issubset(df.columns)
    assert set(df["symbol"].unique()) == {"AAPL", "MSFT", "SPY"}


def test_live_bulk_download_e2e(tmp_path):
    """E2E: FlexData.download with enough symbols to trigger bulk path."""
    from photondata.core import FlexData
    syms = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "TSLA", "JPM",
            "V", "UNH", "JNJ", "WMT", "PG", "MA", "HD", "DIS", "BAC",
            "XOM", "PFE", "CSCO", "INTC", "VZ", "CMCSA", "NFLX", "ADBE"]
    db = FlexData(str(tmp_path), show_progress=False)
    result = db.download(syms, source="alpaca", timeframe="1d",
                         start="2024-06-01", end="2024-06-05")
    assert result["success"] >= 20
    for sym in ["AAPL", "MSFT", "GOOG"]:
        out = db.get(sym, source="alpaca", timeframe="1d", adjusted=True,
                     realtime=False, sync=False)
        assert not out.empty, f"No data for {sym}"


def test_live_bulk_vs_single_parity():
    """Sanity: bulk and single-symbol paths return overlapping OHLC for same date range."""
    c = AlpacaConnector()
    single = c.download_bars("AAPL", "1d", "2024-06-03", "2024-06-05", adjusted=True)
    multi = c.download_bars_multi(["AAPL"], "1d", "2024-06-03", "2024-06-05", adjusted=True)
    assert not single.empty and not multi.empty
    merged = single.merge(multi, on="time", suffixes=("_s", "_m"))
    assert len(merged) > 0
    for col in ["open", "high", "low", "close"]:
        assert (merged[f"{col}_s"] == merged[f"{col}_m"]).all(), f"Mismatch in {col}"
