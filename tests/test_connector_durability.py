"""Connector failure paths found in the 2026-11-27 durability review. No network."""
import time

import pandas as pd
import pytest
import requests

from photondata.connectors import alpaca_auctions
from photondata.connectors.eodhd import EodhdConnector


def _quote(ts):
    return {"timestamp": ts, "open": 100, "high": 105, "low": 99, "close": 103, "volume": 50000}


def test_eodhd_snapshot_drops_a_quote_from_an_earlier_session(monkeypatch):
    c = EodhdConnector(api_key="x")
    yesterday = int(time.time()) - 86400 * 3   # always another New York date
    monkeypatch.setattr(c, "_request_json", lambda endpoint, params=None: _quote(yesterday))
    df = c.snapshot(["AAPL"])
    assert df.empty
    assert "AAPL" in df.attrs["_flexdata_failed_symbols"]


def test_eodhd_snapshot_keeps_a_quote_from_today(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda endpoint, params=None: _quote(int(time.time())))
    df = c.snapshot(["AAPL"])
    assert list(df["symbol"]) == ["AAPL"]
    assert df.iloc[0]["time"] == pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)


def test_constituents_history_ignores_fundamentals_without_components(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        if params and params.get("filter") == "HistoricalTickerComponents":
            return {}
        return {"General": {"Code": "NDX", "Name": "Nasdaq 100"}, "Components": {"0": {"Code": "AAPL"}}}

    monkeypatch.setattr(c, "_request_json", fake_request)
    assert c.get_constituents_history("NDX") == []


class _Response:
    def __init__(self, status):
        self.status_code = status
        self.headers = {}

    def raise_for_status(self):
        raise requests.HTTPError(f"{self.status_code} Client Error", response=self)


@pytest.mark.parametrize("status", [400, 401, 403])
def test_auction_request_refusal_is_not_retried(monkeypatch, status):
    calls, sleeps = [], []

    class Session:
        def get(self, *a, **k):
            calls.append(1)
            return _Response(status)

    monkeypatch.setattr(alpaca_auctions.time, "sleep", sleeps.append)
    with pytest.raises(requests.HTTPError):
        alpaca_auctions._request_json(Session(), "https://x/auctions", headers={}, params={},
                                      retries=5, backoff_max_seconds=16)
    assert len(calls) == 1 and sleeps == []


def test_refused_auction_batch_does_not_fan_out_per_symbol(monkeypatch):
    calls = []

    def fake_get(self, url, **kwargs):
        calls.append(url)
        return _Response(401)

    monkeypatch.setattr(requests.Session, "get", fake_get)
    monkeypatch.setattr(alpaca_auctions.time, "sleep", lambda s: None)
    connector = type("C", (), {"api_key": "k", "_secret_key": "s"})()
    with pytest.raises(requests.HTTPError):
        alpaca_auctions.download_auction_events_multi(connector, ["AAPL", "MSFT", "SPY"], "2024-01-02",
                                                      "2024-01-02", batch_size=10, chunk_days=30)
    assert len(calls) == 1
