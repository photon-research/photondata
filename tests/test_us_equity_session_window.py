"""US-equity intraday connectors keep 04:00-20:00 New York (09:30-16:00 when RTH is asked).

Vendors began sending the overnight session on 2026-12-07. A fetch of only overnight bars must
come back empty, so sync bookkeeping never records coverage the store does not hold (no network).
"""
from unittest.mock import MagicMock

import pandas as pd

from photondata.connectors.alpaca import AlpacaConnector
from photondata.connectors.databento import DatabentoConnector
from photondata.connectors.polygon import PolygonConnector

# UTC instants: 00:00, 03:59 (overnight), 04:00, 09:30, 19:59 (kept), 20:00 New York (overnight).
UTC = ["2026-12-07T05:00:00Z", "2026-12-07T08:59:00Z", "2026-12-07T09:00:00Z",
       "2026-12-07T14:30:00Z", "2026-12-08T00:59:00Z", "2026-12-08T01:00:00Z"]
KEPT = ["2026-12-07 09:00:00", "2026-12-07 14:30:00", "2026-12-08 00:59:00"]


def _alpaca(times, rth=False):
    c = AlpacaConnector(api_key="x", secret_key="y", filter_us_regular_hours=rth)
    df = pd.DataFrame({"timestamp": pd.to_datetime(times, utc=True), "symbol": "QQQ", "open": 1.0,
                       "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    c._data_client = MagicMock()
    c._data_client.get_stock_bars.return_value = MagicMock(df=df.set_index(["symbol", "timestamp"]))
    return c.download_bars("QQQ", "1m", "2026-12-07", "2026-12-07", adjusted=False)


def test_alpaca_keeps_the_extended_session():
    assert list(_alpaca(UTC)["time"].astype(str)) == KEPT


def test_alpaca_overnight_only_fetch_is_empty():
    assert _alpaca(UTC[:2]).empty


def test_alpaca_rth_unchanged():
    assert list(_alpaca(UTC, rth=True)["time"].astype(str)) == ["2026-12-07 14:30:00"]


def test_polygon_keeps_the_extended_session():
    c = PolygonConnector(api_key="x", filter_us_regular_hours=False)
    rows = [{"t": int(pd.Timestamp(t).value // 10**6), "o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "v": 1.0}
            for t in UTC]
    df = c._normalize_aggs(rows, symbol="QQQ", timespan="minute")
    assert list(df["time"].astype(str)) == KEPT


def test_databento_equities_keeps_the_extended_session():
    c = DatabentoConnector.__new__(DatabentoConnector)
    raw = pd.DataFrame({"ts_event": pd.to_datetime(UTC, utc=True), "symbol": "QQQ", "open": 1.0,
                        "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    assert list(c._normalize_equities(raw)["time"].astype(str)) == KEPT


def test_eodhd_us_keeps_the_extended_session_and_other_exchanges_are_untouched():
    from photondata.connectors.eodhd import EodhdConnector as EODHDConnector
    rows = [{"timestamp": int(pd.Timestamp(t).timestamp()), "open": 1.0, "high": 1.0, "low": 1.0,
             "close": 1.0, "volume": 1.0} for t in UTC]
    for exchange, expected in (("US", KEPT), ("LSE", [str(pd.Timestamp(t).tz_localize(None)) for t in UTC])):
        c = EODHDConnector(api_key="x", exchange=exchange, filter_us_regular_hours=False)
        c._request_json = MagicMock(return_value=rows)
        df = c.download_bars("QQQ", "1m", "2026-12-07", "2026-12-08", adjusted=False)
        assert list(df["time"].astype(str)) == expected, exchange
