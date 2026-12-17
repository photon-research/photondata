"""Optional live smoke tests for EodhdConnector fundamentals EXTRAS.

These tests hit the real EODHD API (they cost credits) and are skipped unless
an API key is available via env or flexdata local config.
"""
import os
import pandas as pd
import pytest
from photondata.connectors.eodhd import EodhdConnector


def _has_eodhd_key() -> bool:
    if os.environ.get("EODHD_API_KEY"):
        return True
    try:
        from photondata.config import get_secret
        return bool(get_secret("eodhd_api_key", "EODHD_API_KEY"))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _has_eodhd_key(),
    reason="EODHD API key not available (env or config)",
)


def test_live_download_fundamentals_aapl_smoke():
    c = EodhdConnector()
    data = c.download_fundamentals("AAPL")
    assert isinstance(data, dict)
    assert data
    for key in ("General", "Financials", "Highlights"):
        assert key in data
    financials = data["Financials"]
    balance = financials["Balance_Sheet"]["quarterly"]
    assert isinstance(balance, dict)
    assert len(balance) > 0


def test_live_download_splits_aapl_smoke():
    c = EodhdConnector()
    splits = c.download_splits("AAPL")
    assert isinstance(splits, list)
    assert splits
    by_date = {row.get("date"): row.get("split") for row in splits}
    assert "2020-08-31" in by_date
    assert by_date["2020-08-31"].startswith("4")


def test_live_earnings_calendar_smoke():
    c = EodhdConnector()
    df = c.earnings_calendar("2024-01-29", "2024-02-05")
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["symbol", "report_date"]
    if not df.empty:
        assert df["report_date"].dt.tz is None


def test_live_download_fundamentals_delisted_ticker():
    """F11: a delisted ticker with real statements (TWTR) returns a dict with a
    non-empty, parseable Financials section — not merely a bare dict."""
    c = EodhdConnector()
    data = c.download_fundamentals("TWTR")
    assert isinstance(data, dict)
    assert data
    financials = data.get("Financials")
    assert isinstance(financials, dict) and financials
    balance = financials["Balance_Sheet"]["quarterly"]
    assert isinstance(balance, dict)
    assert len(balance) > 0
