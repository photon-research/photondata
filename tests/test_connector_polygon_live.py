"""Optional live smoke tests for Polygon connector.
These tests are skipped unless POLYGON_API_KEY is set.
"""
import os
import pytest
from photondata.connectors.polygon import PolygonConnector


pytestmark = pytest.mark.skipif(
    not os.environ.get("POLYGON_API_KEY"),
    reason="POLYGON_API_KEY not set",
)


def test_live_download_daily_smoke():
    c = PolygonConnector()
    df = c.download_bars("AAPL", "1d", "2024-01-02", "2024-01-10", adjusted=True)
    assert not df.empty
    assert {"time", "symbol", "open", "high", "low", "close", "volume"}.issubset(df.columns)
    assert (df["symbol"] == "AAPL").all()


def test_live_list_symbols_smoke():
    c = PolygonConnector()
    out = c.list_symbols(market="stocks", type="CS")
    assert isinstance(out, list)
    if out:
        assert "ticker" in out[0]
