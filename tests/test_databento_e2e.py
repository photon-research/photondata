"""End-to-end tests for Databento connector. Require DATABENTO_API_KEY env var.

Run with:  DATABENTO_API_KEY=<key> python -m pytest tests/test_databento_e2e.py -v
"""
import os
import pytest
import pandas as pd

def _has_databento_key():
    if os.environ.get("DATABENTO_API_KEY"):
        return True
    try:
        from photondata.config import get_secret
        return bool(get_secret("databento_api_key", "DATABENTO_API_KEY"))
    except Exception:
        return False

pytestmark = pytest.mark.skipif(
    not _has_databento_key(),
    reason="DATABENTO_API_KEY not available (env or config)"
)


class TestDatabentoEquitiesE2E:
    """Direct connector calls — no FlexData store."""

    def test_download_equities_1m_small(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector()
        df = conn.download_equities_bars(
            ["AAPL"], "2026-03-27", "2026-03-27",
            schema="ohlcv-1m", dataset="XNAS.ITCH",
        )
        assert not df.empty, "Expected non-empty 1m bars for AAPL"
        assert "time" in df.columns
        assert "close" in df.columns
        assert (df["symbol"] == "AAPL").all()
        assert len(df) > 100

    def test_download_equities_1d(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector()
        df = conn.download_equities_bars(
            ["AAPL", "MSFT"], "2026-03-01", "2026-03-27",
            schema="ohlcv-1d", dataset="XNAS.ITCH",
        )
        assert not df.empty
        assert set(df["symbol"].unique()) == {"AAPL", "MSFT"}
        assert len(df) >= 30

    def test_download_equities_1m_multi(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector()
        df = conn.download_equities_bars(
            ["AAPL", "MSFT"], "2026-03-27", "2026-03-27",
            schema="ohlcv-1m", dataset="XNAS.ITCH",
        )
        assert set(df["symbol"].unique()) == {"AAPL", "MSFT"}

    def test_equities_1m_schema_correct(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector()
        df = conn.download_equities_bars(
            ["AAPL"], "2026-03-27", "2026-03-27",
            schema="ohlcv-1m", dataset="XNAS.ITCH",
        )
        expected_cols = ["time", "symbol", "open", "high", "low", "close", "volume"]
        assert list(df.columns) == expected_cols
        assert df["time"].dt.tz is None  # tz-naive UTC
        assert df["open"].dtype == float
        assert df["volume"].dtype.kind in ("i", "u", "f")  # int, uint, or float


class TestDatabentoFuturesE2E:
    def test_download_futures_1m_still_works(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector()
        # Use a date range (exclusive end) since Databento requires start < end
        df = conn.download_1min(["ES"], "2026-03-27", "2026-03-28")
        assert not df.empty, "Expected non-empty 1m futures bars for ES"
        assert (df["symbol"] == "ES").all()


class TestDatabentoFullFlowE2E:
    """Full flow through FlexData: download → store → read back."""

    def test_download_and_get_equities(self, tmp_path):
        from photondata import FlexData
        db = FlexData(str(tmp_path), show_progress=False)
        result = db.download(
            "AAPL", source="databento", market="equities",
            timeframe="1m", start="2026-03-27", end="2026-03-27",
        )
        assert result["success"] >= 1, f"Download failed: {result}"
        df_raw = db.get(
            "AAPL", timeframe="1m", source="databento",
            market="equities", adjusted=False, realtime=False,
            start="2026-03-27", end="2026-03-27",
        )
        assert not df_raw.empty, "Expected non-empty data from get()"
        assert len(df_raw) > 50

    def test_download_equities_daily_via_polygon(self, tmp_path):
        """download(timeframe='1d') should fetch daily adj+raw from Polygon."""
        from photondata import FlexData
        db = FlexData(str(tmp_path), show_progress=False)
        result = db.download(
            "AAPL", source="databento", market="equities",
            timeframe="1d", start="2026-03-01", end="2026-03-27",
        )
        assert result["success"] >= 1
        # Check we can read back adjusted daily
        df = db.get(
            "AAPL", timeframe="1d", source="databento",
            market="equities", adjusted=True, realtime=False,
            start="2026-03-01", end="2026-03-27",
        )
        assert not df.empty
        assert len(df) >= 15  # ~20 trading days


class TestDatabentoBBOE2E:
    """BBO-1m microstructure e2e tests."""

    def test_download_bbo_1m(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector()
        df = conn.download_bbo(["AAPL"], "2026-03-27", "2026-03-27", dataset="XNAS.ITCH")
        assert not df.empty, "Expected non-empty BBO bars for AAPL"
        assert "bid_px" in df.columns
        assert "spread" in df.columns
        assert "spread_bps" in df.columns
        assert len(df) > 50

    def test_download_enhanced_full_flow(self, tmp_path):
        from photondata import FlexData
        db = FlexData(str(tmp_path), show_progress=False)
        result = db.download(
            "AAPL", source="databento", market="equities",
            timeframe="1m", start="2026-03-27", end="2026-03-27",
            source_opts={"enhanced": True},
        )
        assert result["success"] >= 1
        df = db.get(
            "AAPL", timeframe="1m", source="databento",
            market="equities", adjusted=False, realtime=False,
            start="2026-03-27", end="2026-03-27",
            source_opts={"enhanced": True},
        )
        assert not df.empty
        assert "bid_px" in df.columns
        assert "spread_bps" in df.columns
        assert len(df) > 50
