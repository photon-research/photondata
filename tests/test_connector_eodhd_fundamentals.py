"""Tests for EodhdConnector fundamentals EXTRAS (no network).

All tests patch _request_json directly, mirroring test_connector_eodhd.py.
The api_token / fmt params are added inside _request_json, so mocking below it
means the recorded endpoint/params are exactly what the EXTRAS methods build.
"""
import pandas as pd
import pytest
from photondata.connectors.eodhd import EodhdConnector


# ── download_fundamentals ────────────────────────────────────────────

def test_download_fundamentals_uses_expected_endpoint(monkeypatch):
    c = EodhdConnector(api_key="x")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        captured["params"] = params
        return {"General": {"Code": "AAPL"}, "Financials": {}}

    monkeypatch.setattr(c, "_request_json", fake_request)
    out = c.download_fundamentals("AAPL")
    assert captured["endpoint"] == "/fundamentals/AAPL.US"
    assert isinstance(out, dict)
    assert out["General"]["Code"] == "AAPL"


def test_download_fundamentals_exchange_namespace(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="LSE")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        return {"General": {"Code": "VOD"}}

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_fundamentals("VOD")
    assert captured["endpoint"] == "/fundamentals/VOD.LSE"


def test_download_fundamentals_empty_dict(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {})
    assert c.download_fundamentals("AAPL") == {}


def test_download_fundamentals_404_returns_empty_dict(monkeypatch):
    """_request_json returns [] on 404; method must coerce that to {}."""
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    assert c.download_fundamentals("INVALID") == {}


def test_download_fundamentals_none_response(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: None)
    assert c.download_fundamentals("AAPL") == {}


def test_download_fundamentals_transport_error_propagates(monkeypatch):
    """F4: transport/HTTP errors must PROPAGATE (only 404/empty return {})."""
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(
        c, "_request_json",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        c.download_fundamentals("AAPL")


def test_download_fundamentals_us_class_share_dash_conversion(monkeypatch):
    """F6: US local dot-form -> vendor dash-form on the fundamentals endpoint."""
    c = EodhdConnector(api_key="x", exchange="US")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        return {"General": {"Code": "BRK-B"}}

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_fundamentals("BRK.B")
    assert captured["endpoint"] == "/fundamentals/BRK-B.US"


# ── download_splits ──────────────────────────────────────────────────

def test_download_splits_uses_expected_endpoint(monkeypatch):
    c = EodhdConnector(api_key="x")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        return [
            {"date": "2020-08-31", "split": "4.000000/1.000000"},
            {"date": "2014-06-09", "split": "7.000000/1.000000"},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    out = c.download_splits("AAPL")
    assert captured["endpoint"] == "/splits/AAPL.US"
    assert isinstance(out, list)
    assert out[0] == {"date": "2020-08-31", "split": "4.000000/1.000000"}


def test_download_splits_exchange_namespace(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="TO")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        return []

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_splits("RY")
    assert captured["endpoint"] == "/splits/RY.TO"


def test_download_splits_empty_list(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    assert c.download_splits("AAPL") == []


def test_download_splits_non_list_response(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {"error": "bad"})
    assert c.download_splits("AAPL") == []


def test_download_splits_transport_error_propagates(monkeypatch):
    """F4: transport/HTTP errors must PROPAGATE (only 404/empty return [])."""
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(
        c, "_request_json",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        c.download_splits("AAPL")


def test_download_splits_us_class_share_dash_conversion(monkeypatch):
    """F6: US local dot-form -> vendor dash-form on the splits endpoint."""
    c = EodhdConnector(api_key="x", exchange="US")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        return []

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_splits("BRK.B")
    assert captured["endpoint"] == "/splits/BRK-B.US"


# ── earnings_calendar ────────────────────────────────────────────────

def test_earnings_calendar_uses_expected_endpoint_and_params(monkeypatch):
    c = EodhdConnector(api_key="x")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        captured["params"] = params
        return {"earnings": [
            {"code": "AAPL.US", "report_date": "2024-02-01"},
            {"code": "MSFT.US", "report_date": "2024-01-30"},
        ]}

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.earnings_calendar("2024-01-29", "2024-02-02")
    assert captured["endpoint"] == "/calendar/earnings"
    assert captured["params"]["from"] == "2024-01-29"
    assert captured["params"]["to"] == "2024-02-02"
    assert list(df.columns) == ["symbol", "report_date"]
    assert set(df["symbol"]) == {"AAPL", "MSFT"}
    assert pd.api.types.is_datetime64_any_dtype(df["report_date"])
    assert df["report_date"].dt.tz is None


def test_earnings_calendar_normalizes_class_shares(monkeypatch):
    """US class-share '.'->'-' comes free via _normalize_bulk_symbol."""
    c = EodhdConnector(api_key="x", exchange="US")

    def fake_request(endpoint, params=None):
        return {"earnings": [
            {"code": "BRK.B.US", "report_date": "2024-02-24"},
            {"code": "AAPL.US", "report_date": "2024-02-01"},
        ]}

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.earnings_calendar("2024-02-01", "2024-02-28")
    assert set(df["symbol"]) == {"BRK-B", "AAPL"}


def test_earnings_calendar_filters_to_exchange_namespace(monkeypatch):
    """Rows belonging to other exchanges are dropped."""
    c = EodhdConnector(api_key="x", exchange="US")

    def fake_request(endpoint, params=None):
        return {"earnings": [
            {"code": "AAPL.US", "report_date": "2024-02-01"},
            {"code": "VOD.LSE", "report_date": "2024-02-05"},
            {"code": "RY.TO", "report_date": "2024-02-06"},
        ]}

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.earnings_calendar("2024-02-01", "2024-02-28")
    assert set(df["symbol"]) == {"AAPL"}


def test_earnings_calendar_bare_code_kept(monkeypatch):
    """A code with no exchange suffix is not filtered out."""
    c = EodhdConnector(api_key="x", exchange="US")

    def fake_request(endpoint, params=None):
        return {"earnings": [{"code": "AAPL", "report_date": "2024-02-01"}]}

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.earnings_calendar("2024-02-01", "2024-02-28")
    assert list(df["symbol"]) == ["AAPL"]


def test_earnings_calendar_empty_earnings_list(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {"earnings": []})
    df = c.earnings_calendar("2024-01-01", "2024-01-07")
    assert df.empty
    assert list(df.columns) == ["symbol", "report_date"]


def test_earnings_calendar_missing_key(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {"other": 1})
    df = c.earnings_calendar("2024-01-01", "2024-01-07")
    assert df.empty
    assert list(df.columns) == ["symbol", "report_date"]


def test_earnings_calendar_404_returns_empty_df(monkeypatch):
    """_request_json returns [] on 404 — not a dict, so empty frame."""
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    df = c.earnings_calendar("2024-01-01", "2024-01-07")
    assert df.empty
    assert list(df.columns) == ["symbol", "report_date"]


def test_earnings_calendar_error_tolerance(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(
        c, "_request_json",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    df = c.earnings_calendar("2024-01-01", "2024-01-07")
    assert df.empty
    assert list(df.columns) == ["symbol", "report_date"]
