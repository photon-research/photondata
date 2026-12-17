"""Tests for EodhdConnector behavior (no network)."""
import time
import pandas as pd
import pytest
from photondata.connectors.eodhd import EodhdConnector


def test_adjustment_policy_defaults_legacy_and_rejects_unknown():
    assert EodhdConnector(api_key="x").adjustment_policy == "legacy"
    with pytest.raises(ValueError, match="adjustment_policy"):
        EodhdConnector(api_key="x", adjustment_policy="repair")


def test_daily_download_error_returns_symbol_diagnostic(monkeypatch):
    connector = EodhdConnector(api_key="x")
    monkeypatch.setattr(
        connector, "_request_json", lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("timeout")
        )
    )
    result = connector.download_bars(
        "AAPL", "1d", "2024-01-01", "2024-01-03", adjusted=True
    )
    assert result.empty
    assert result.attrs["_flexdata_failed_symbols"] == {
        "AAPL": "RuntimeError: timeout"
    }


def test_strict_daily_retains_missing_adjustment_row(monkeypatch):
    connector = EodhdConnector(api_key="x", adjustment_policy="strict")
    monkeypatch.setattr(
        connector,
        "_request_json",
        lambda *args, **kwargs: [
            {
                "date": "2024-01-02",
                "open": 10,
                "high": 11,
                "low": 9,
                "close": 10.5,
                "volume": 100,
            }
        ],
    )
    result = connector.download_bars(
        "AAPL", "1d", "2024-01-02", "2024-01-02", adjusted=True
    )
    assert len(result) == 1
    assert result.iloc[0].close_raw == 10.5
    assert result.iloc[0][["open", "high", "low", "close"]].isna().all()
    assert bool(result.iloc[0].missing_adjustment_ratio)


def test_strict_snapshot_retains_missing_adjustment_row(monkeypatch):
    connector = EodhdConnector(api_key="x", adjustment_policy="strict")
    monkeypatch.setattr(
        connector,
        "_request_json",
        lambda *args, **kwargs: [
            {
                "code": "AAPL",
                "date": "2024-01-02",
                "open": 10,
                "high": 11,
                "low": 9,
                "close": 10.5,
                "volume": 100,
            }
        ],
    )
    result = connector.download_daily_snapshot_multi(
        ["AAPL"], "2024-01-02", adjusted=True
    )
    assert len(result) == 1
    assert result.iloc[0].close_raw == 10.5
    assert result.iloc[0][["open", "high", "low", "close"]].isna().all()
    assert bool(result.iloc[0].missing_adjustment_ratio)


@pytest.mark.parametrize("bulk", [False, True])
def test_strict_retains_row_when_raw_close_is_absent(monkeypatch, bulk):
    connector = EodhdConnector(api_key="x", adjustment_policy="strict")
    row = {
        "date": "2024-01-02",
        "open": 10,
        "high": 11,
        "low": 9,
        "adjusted_close": 10.5,
        "volume": 100,
    }
    if bulk:
        row["code"] = "AAPL"
    monkeypatch.setattr(connector, "_request_json", lambda *args, **kwargs: [row])
    result = (
        connector.download_daily_snapshot_multi(
            ["AAPL"], "2024-01-02", adjusted=True
        )
        if bulk
        else connector.download_bars(
            "AAPL", "1d", "2024-01-02", "2024-01-02", adjusted=True
        )
    )
    assert len(result) == 1
    assert result.iloc[0][["open", "high", "low", "close"]].isna().all()
    assert bool(result.iloc[0].missing_adjustment_ratio)


# ── Symbol translation ────────────────────────────────────────────────

def test_symbol_translation():
    c = EodhdConnector(api_key="x")
    assert c._to_eodhd("AAPL") == "AAPL.US"
    assert c._from_eodhd("AAPL.US") == "AAPL"
    assert c._from_eodhd("BRK.B.US") == "BRK.B"


def test_exchange_param():
    c = EodhdConnector(api_key="x", exchange="LSE")
    assert c._to_eodhd("VOD") == "VOD.LSE"
    assert c._from_eodhd("VOD.LSE") == "VOD"


# ── Timeframe validation ─────────────────────────────────────────────

def test_supported_timeframes_do_not_raise(monkeypatch):
    """All 6 supported timeframes should not raise ValueError."""
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    for tf in ("1d", "1w", "1mo", "1m", "5m", "1h"):
        # Should not raise ValueError — empty response is fine
        df = c.download_bars("AAPL", tf, "2024-01-01", "2024-01-31", adjusted=False)
        assert df.empty or isinstance(df, pd.DataFrame)


def test_unsupported_timeframes_raise():
    c = EodhdConnector(api_key="x")
    for tf in ("2m", "10m", "15m", "30m", "2h", "4h"):
        with pytest.raises(ValueError, match="does not support"):
            c.download_bars("AAPL", tf, "2024-01-01", "2024-01-31", adjusted=True)


def test_timeframe_case_insensitive(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [
        {"date": "2024-01-02", "open": 100, "high": 105, "low": 99,
         "close": 103, "adjusted_close": 104, "volume": 50000},
    ])
    df = c.download_bars("AAPL", "1D", "2024-01-02", "2024-01-02", adjusted=True)
    assert len(df) == 1


# ── Daily downloads ──────────────────────────────────────────────────

def test_daily_download_adjusted(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        assert "AAPL.US" in endpoint
        return [
            {"date": "2024-01-02", "open": 100, "high": 105, "low": 99,
             "close": 103, "adjusted_close": 104, "volume": 50000},
            {"date": "2024-01-03", "open": 104, "high": 108, "low": 103,
             "close": 107, "adjusted_close": 108, "volume": 60000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1d", "2024-01-02", "2024-01-03", adjusted=True)
    assert len(df) == 2
    assert list(df.columns) == ["time", "symbol", "open", "high", "low", "close", "close_raw", "volume"]
    assert df.iloc[0]["symbol"] == "AAPL"
    # adjusted=True should use adjusted_close and preserve close_raw
    assert df.iloc[0]["close"] == 104
    assert df.iloc[0]["close_raw"] == 103
    assert df.iloc[1]["close"] == 108
    assert df.iloc[1]["close_raw"] == 107


def test_daily_download_raw(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return [
            {"date": "2024-01-02", "open": 100, "high": 105, "low": 99,
             "close": 103, "adjusted_close": 104, "volume": 50000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1d", "2024-01-02", "2024-01-02", adjusted=False)
    assert len(df) == 1
    # adjusted=False should use raw close
    assert df.iloc[0]["close"] == 103
    # adjusted_close should not appear in output
    assert "adjusted_close" not in df.columns
    assert "close_raw" not in df.columns


def test_daily_deduplicates_by_time(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return [
            {"date": "2024-01-02", "open": 100, "high": 105, "low": 99,
             "close": 103, "adjusted_close": 104, "volume": 50000},
            {"date": "2024-01-02", "open": 101, "high": 106, "low": 100,
             "close": 104, "adjusted_close": 105, "volume": 55000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1d", "2024-01-02", "2024-01-02", adjusted=False)
    assert len(df) == 1
    # Should keep last occurrence
    assert df.iloc[0]["close"] == 104


def test_daily_sorted_ascending(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return [
            {"date": "2024-01-05", "open": 110, "high": 115, "low": 109,
             "close": 113, "adjusted_close": 114, "volume": 70000},
            {"date": "2024-01-02", "open": 100, "high": 105, "low": 99,
             "close": 103, "adjusted_close": 104, "volume": 50000},
            {"date": "2024-01-03", "open": 104, "high": 108, "low": 103,
             "close": 107, "adjusted_close": 108, "volume": 60000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1d", "2024-01-02", "2024-01-05", adjusted=True)
    assert len(df) == 3
    assert df.iloc[0]["time"] < df.iloc[1]["time"] < df.iloc[2]["time"]


def test_daily_empty_response(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    df = c.download_bars("AAPL", "1d", "2024-01-01", "2024-01-31", adjusted=True)
    assert df.empty


def test_daily_none_response(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: None)
    df = c.download_bars("AAPL", "1d", "2024-01-01", "2024-01-31", adjusted=True)
    assert df.empty


def test_daily_non_list_response(monkeypatch):
    """EODHD sometimes returns error dicts instead of lists."""
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {"error": "Invalid symbol"})
    df = c.download_bars("AAPL", "1d", "2024-01-01", "2024-01-31", adjusted=True)
    assert df.empty


def test_weekly_download(monkeypatch):
    c = EodhdConnector(api_key="x")
    params_captured = {}

    def fake_request(endpoint, params=None):
        params_captured.update(params or {})
        return [
            {"date": "2024-01-05", "open": 100, "high": 110, "low": 95,
             "close": 108, "adjusted_close": 109, "volume": 500000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1w", "2024-01-01", "2024-01-07", adjusted=True)
    assert len(df) == 1
    assert params_captured.get("period") == "w"
    assert df.iloc[0]["close"] == 109  # adjusted
    assert df.iloc[0]["close_raw"] == 108


def test_monthly_download(monkeypatch):
    c = EodhdConnector(api_key="x")
    params_captured = {}

    def fake_request(endpoint, params=None):
        params_captured.update(params or {})
        return [
            {"date": "2024-01-31", "open": 100, "high": 115, "low": 95,
             "close": 112, "adjusted_close": 113, "volume": 2000000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1mo", "2024-01-01", "2024-01-31", adjusted=False)
    assert len(df) == 1
    assert params_captured.get("period") == "m"
    assert df.iloc[0]["close"] == 112  # raw


def test_daily_passes_correct_api_params(monkeypatch):
    """Verify the endpoint and query params match EODHD API spec."""
    c = EodhdConnector(api_key="x")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        captured["params"] = params
        return []

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_bars("AAPL", "1d", "2024-01-15", "2024-02-15", adjusted=True)
    assert "/eod/AAPL.US" in captured["endpoint"]
    assert captured["params"]["period"] == "d"
    assert captured["params"]["from"] == "2024-01-15"
    assert captured["params"]["to"] == "2024-02-15"


def test_daily_timestamp_bounds_use_new_york_session_labels(monkeypatch):
    c = EodhdConnector(api_key="x")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["params"] = params
        return [
            {"date": day, "open": px, "high": px, "low": px,
             "close": px, "adjusted_close": px, "volume": 1}
            for day, px in (("2024-06-02", 1), ("2024-06-03", 2), ("2024-06-04", 3))
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars(
        "AAPL", "1d", pd.Timestamp("2024-06-03 04:00", tz="UTC"),
        pd.Timestamp("2024-06-04 04:00", tz="UTC"), adjusted=False,
    )

    assert captured["params"]["from"] == "2024-06-03"
    assert captured["params"]["to"] == "2024-06-04"
    assert df["time"].tolist() == [pd.Timestamp("2024-06-03")]


# ── Bulk daily download (multi-symbol) ───────────────────────────────

def test_daily_snapshot_adjusted_uses_expected_endpoint_and_params(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="US")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        captured["params"] = params
        return [
            {"code": "AAPL", "date": "2024-01-02", "open": 100, "high": 105, "low": 99, "close": 103, "adjusted_close": 104, "volume": 50000},
            {"code": "BRK.B", "date": "2024-01-02", "open": 300, "high": 305, "low": 295, "close": 301, "adjusted_close": 302, "volume": 40000},
            {"code": "IGNORED", "date": "2024-01-02", "open": 10, "high": 11, "low": 9, "close": 10, "adjusted_close": 10, "volume": 1000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_daily_snapshot_multi(["AAPL", "BRK-B"], "2024-01-02", adjusted=True)
    assert "/eod-bulk-last-day/US" in captured["endpoint"]
    assert captured["params"]["type"] == "eod"
    assert captured["params"]["date"] == "2024-01-02"
    assert captured["params"]["fmt"] == "json"
    assert set(df["symbol"]) == {"AAPL", "BRK-B"}
    assert float(df.loc[df["symbol"] == "AAPL", "close"].iloc[0]) == 104.0
    assert float(df.loc[df["symbol"] == "BRK-B", "close"].iloc[0]) == 302.0


def test_daily_snapshot_raw_uses_unadjusted_close(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return [
            {"code": "AAPL", "date": "2024-01-02", "open": 100, "high": 105, "low": 99, "close": 103, "adjusted_close": 104, "volume": 50000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_daily_snapshot_multi(["AAPL"], "2024-01-02", adjusted=False)
    assert len(df) == 1
    assert float(df.iloc[0]["close"]) == 103.0


def test_daily_snapshot_handles_empty_and_error_payloads(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    assert c.download_daily_snapshot_multi(["AAPL"], "2024-01-02", adjusted=True).empty
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {"error": "bad request"})
    assert c.download_daily_snapshot_multi(["AAPL"], "2024-01-02", adjusted=True).empty


def test_daily_snapshot_dedupes_and_drops_invalid_rows(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="US")

    def fake_request(endpoint, params=None):
        return [
            {"code": "AAPL.US", "date": "2024-01-02", "open": 100, "high": 105, "low": 99, "close": 103, "adjusted_close": None, "volume": 50000},
            {"code": "AAPL", "date": "2024-01-02", "open": 101, "high": 106, "low": 100, "close": 104, "adjusted_close": 105, "volume": 51000},
            {"code": "AAPL", "date": "not-a-date", "open": 102, "high": 107, "low": 101, "close": 105, "adjusted_close": 106, "volume": 52000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_daily_snapshot_multi(["AAPL"], "2024-01-02", adjusted=True)
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "AAPL"
    assert float(df.iloc[0]["close"]) == 105.0


# ── Symbol lists ─────────────────────────────────────────────────────

def test_list_symbols_active_uses_default_exchange_list(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="TO")
    calls = []

    def fake_request(endpoint, params=None):
        calls.append((endpoint, params))
        return [
            {"Code": "RY", "Name": "Royal Bank", "Type": "Common Stock", "Exchange": "TSX", "Currency": "CAD"},
            {"Code": "ZEB", "Name": "ETF", "Type": "ETF", "Exchange": "TSX", "Currency": "CAD"},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    rows = c.list_symbols(type="CS")

    assert calls == [("/exchange-symbol-list/TO", None)]
    assert rows == [{
        "ticker": "RY",
        "name": "Royal Bank",
        "type": "Common Stock",
        "exchange": "TSX",
        "currency": "CAD",
        "is_delisted": False,
    }]


def test_list_symbols_delisted_requests_delisted_payload(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="AU")
    calls = []

    def fake_request(endpoint, params=None):
        calls.append((endpoint, params))
        return [
            {"Code": "OLD", "Name": "Old Co", "Type": "Common Stock", "Exchange": "ASX", "Currency": "AUD"},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    rows = c.list_symbols(type="Common Stock", symbol_status="delisted")

    assert calls == [("/exchange-symbol-list/AU", {"delisted": 1})]
    assert rows[0]["ticker"] == "OLD"
    assert rows[0]["is_delisted"] is True


def test_list_symbols_all_prefers_active_over_delisted_duplicates(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="TO")
    calls = []

    def fake_request(endpoint, params=None):
        calls.append(params)
        if params:
            return [
                {"Code": "RY", "Name": "Old Royal", "Type": "Common Stock", "Exchange": "TSX", "Currency": "CAD"},
                {"Code": "DEL", "Name": "Delisted", "Type": "Common Stock", "Exchange": "TSX", "Currency": "CAD"},
            ]
        return [
            {"Code": "RY", "Name": "Royal Bank", "Type": "Common Stock", "Exchange": "TSX", "Currency": "CAD"},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    rows = c.list_symbols(type="CS", symbol_status="all")

    assert calls == [None, {"delisted": 1}]
    assert [r["ticker"] for r in rows] == ["RY", "DEL"]
    assert rows[0]["name"] == "Royal Bank"
    assert rows[0]["is_delisted"] is False
    assert rows[1]["is_delisted"] is True


# ── Intraday downloads ───────────────────────────────────────────────

def test_intraday_download_filters_rth(monkeypatch):
    c = EodhdConnector(api_key="x", convert_to_tz="US/Eastern", filter_us_regular_hours=True)

    def fake_request(endpoint, params=None):
        return [
            # 14:30 UTC = 09:30 ET (in market) — Jan 2 2024 00:00 UTC = 1704153600
            {"timestamp": 1704205800, "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000},
            # 07:20 UTC = 02:20 ET (pre-market, should be filtered)
            {"timestamp": 1704189600, "open": 99, "high": 100, "low": 98, "close": 99.5, "volume": 500},  # 05:00 ET pre-market
            # 19:30 UTC = 14:30 ET (in market)
            {"timestamp": 1704223800, "open": 101, "high": 102, "low": 100, "close": 101.5, "volume": 2000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "5m", "2024-01-02", "2024-01-02", adjusted=False)
    assert len(df) == 2  # Only RTH bars
    assert set(["time", "symbol", "open", "high", "low", "close", "volume"]).issubset(df.columns)


def test_intraday_extended_hours(monkeypatch):
    """With filter_us_regular_hours=False, pre-market data should be included."""
    c = EodhdConnector(api_key="x", convert_to_tz="US/Eastern", filter_us_regular_hours=False)

    def fake_request(endpoint, params=None):
        return [
            {"timestamp": 1704205800, "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000},
            {"timestamp": 1704189600, "open": 99, "high": 100, "low": 98, "close": 99.5, "volume": 500},  # 05:00 ET pre-market
            {"timestamp": 1704223800, "open": 101, "high": 102, "low": 100, "close": 101.5, "volume": 2000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "5m", "2024-01-02", "2024-01-02", adjusted=False)
    assert len(df) == 3  # All bars kept


def test_intraday_chunks_large_ranges(monkeypatch):
    c = EodhdConnector(api_key="x")
    calls = []

    def fake_request(endpoint, params=None):
        calls.append((endpoint, params))
        return [{"timestamp": 1704203400, "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000}]

    monkeypatch.setattr(c, "_request_json", fake_request)
    # 60+ day range should produce multiple chunks (30-day windows)
    df = c.download_bars("AAPL", "1m", "2024-01-01", "2024-03-15", adjusted=False)
    assert len(calls) >= 2
    # Verify chunk boundaries — each call should have from/to params
    for _, params in calls:
        assert "from" in params
        assert "to" in params


def test_intraday_deduplicates_across_chunks(monkeypatch):
    """If chunks overlap, duplicates should be removed."""
    c = EodhdConnector(api_key="x")
    call_count = [0]

    def fake_request(endpoint, params=None):
        call_count[0] += 1
        # Both chunks return the same timestamp
        return [{"timestamp": 1704205800, "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000}]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1m", "2024-01-01", "2024-03-01", adjusted=False)
    # Should have deduplicated
    assert len(df) == 1


def test_intraday_empty_response(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    df = c.download_bars("AAPL", "1m", "2024-01-01", "2024-01-02", adjusted=False)
    assert df.empty


def test_intraday_uses_datetime_fallback(monkeypatch):
    """If 'timestamp' field is missing, fall back to 'datetime'."""
    c = EodhdConnector(api_key="x", filter_us_regular_hours=False)

    def fake_request(endpoint, params=None):
        return [
            {"datetime": "2024-01-02 14:30:00", "open": 100, "high": 101,
             "low": 99, "close": 100.5, "volume": 1000},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "5m", "2024-01-02", "2024-01-02", adjusted=False)
    assert len(df) == 1
    assert "time" in df.columns


def test_intraday_passes_correct_api_params(monkeypatch):
    """Verify intraday endpoint and params match EODHD API spec."""
    c = EodhdConnector(api_key="x")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        captured["params"] = params
        return []

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_bars("AAPL", "5m", "2024-01-02", "2024-01-02", adjusted=False)
    assert "/intraday/AAPL.US" in captured["endpoint"]
    assert captured["params"]["interval"] == "5m"
    assert "from" in captured["params"]
    assert "to" in captured["params"]


def test_intraday_date_only_bounds_use_eastern_midnight(monkeypatch):
    """Date-only inputs should be interpreted in convert_to_tz (not local machine tz)."""
    c = EodhdConnector(api_key="x", convert_to_tz="US/Eastern", filter_us_regular_hours=False)
    captured = {}

    def fake_request(endpoint, params=None):
        captured["params"] = params
        return []

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_bars("AAPL", "5m", "2024-01-02", "2024-01-02", adjusted=False)
    # 2024-01-02 00:00:00 ET == 2024-01-02 05:00:00 UTC
    assert captured["params"]["from"] == "1704171600"
    # 2024-01-02 23:59:59 ET == 2024-01-03 04:59:59 UTC
    assert captured["params"]["to"] == "1704257999"


def test_intraday_datetime_end_not_extended(monkeypatch):
    """If end includes a time, do not auto-extend to 23:59:59."""
    c = EodhdConnector(api_key="x", convert_to_tz="US/Eastern", filter_us_regular_hours=False)
    captured = {}

    def fake_request(endpoint, params=None):
        captured["params"] = params
        return []

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.download_bars("AAPL", "5m", "2024-01-02 09:30:00", "2024-01-02 16:00:00", adjusted=False)
    # 2024-01-02 09:30:00 ET == 2024-01-02 14:30:00 UTC
    assert captured["params"]["from"] == "1704205800"
    # Public timestamp ends are exclusive; the provider's inclusive-second
    # bound therefore stops one second before 16:00 ET.
    assert captured["params"]["to"] == "1704229199"


def test_intraday_1h_interval(monkeypatch):
    c = EodhdConnector(api_key="x", filter_us_regular_hours=False)
    captured = {}

    def fake_request(endpoint, params=None):
        captured["params"] = params
        return [{"timestamp": 1704205800, "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000}]

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.download_bars("AAPL", "1h", "2024-01-02", "2024-01-02", adjusted=False)
    assert captured["params"]["interval"] == "1h"
    assert len(df) == 1


# ── list_symbols ──────────────────────────────────────────────────────

def test_list_symbols_filters_by_type(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return [
            {"Code": "AAPL", "Name": "Apple Inc", "Type": "Common Stock", "Exchange": "NASDAQ", "Currency": "USD"},
            {"Code": "SPY", "Name": "SPDR S&P 500", "Type": "ETF", "Exchange": "NYSE", "Currency": "USD"},
            {"Code": "MSFT", "Name": "Microsoft", "Type": "Common Stock", "Exchange": "NASDAQ", "Currency": "USD"},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    result = c.list_symbols(type="Common Stock")
    assert len(result) == 2
    assert result[0]["ticker"] == "AAPL"
    assert result[1]["ticker"] == "MSFT"
    assert all("name" in r for r in result)


def test_list_symbols_etf(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return [
            {"Code": "AAPL", "Name": "Apple Inc", "Type": "Common Stock", "Exchange": "NASDAQ", "Currency": "USD"},
            {"Code": "SPY", "Name": "SPDR S&P 500", "Type": "ETF", "Exchange": "NYSE", "Currency": "USD"},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    result = c.list_symbols(type="ETF")
    assert len(result) == 1
    assert result[0]["ticker"] == "SPY"


def test_list_symbols_empty(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: [])
    assert c.list_symbols() == []


def test_list_symbols_error_returns_empty(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fail")))
    assert c.list_symbols() == []


def test_list_symbols_uses_correct_exchange(monkeypatch):
    c = EodhdConnector(api_key="x", exchange="LSE")
    captured = {}

    def fake_request(endpoint, params=None):
        captured["endpoint"] = endpoint
        return []

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.list_symbols()
    assert "/exchange-symbol-list/LSE" in captured["endpoint"]


def test_list_symbols_output_format(monkeypatch):
    """Verify output matches Polygon format expected by download_all."""
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return [
            {"Code": "AAPL", "Name": "Apple Inc", "Type": "Common Stock", "Exchange": "NASDAQ", "Currency": "USD"},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    result = c.list_symbols(type="CS")  # alias for "Common Stock"
    assert len(result) == 1
    entry = result[0]
    # Must have 'ticker' key for download_all compatibility
    assert "ticker" in entry
    assert entry["ticker"] == "AAPL"
    assert "name" in entry


# ── Retry / backoff ──────────────────────────────────────────────────

def test_retry_on_429(monkeypatch):
    c = EodhdConnector(api_key="x", max_retries=3)
    attempt_count = [0]

    def fake_urlopen(req, timeout=None):
        attempt_count[0] += 1
        if attempt_count[0] < 3:
            from urllib.error import HTTPError
            raise HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

        class FakeResp:
            status = 200
            def read(self): return b'[{"date": "2024-01-02"}]'
            def __enter__(self): return self
            def __exit__(self, *a): pass

        return FakeResp()

    monkeypatch.setattr("photondata.connectors.eodhd.time.sleep", lambda s: None)
    monkeypatch.setattr("photondata.connectors.eodhd.urlopen", fake_urlopen)
    result = c._request_json("/eod/AAPL.US")
    assert attempt_count[0] == 3
    assert isinstance(result, list)


def test_retry_on_500(monkeypatch):
    c = EodhdConnector(api_key="x", max_retries=3)
    attempt_count = [0]

    def fake_urlopen(req, timeout=None):
        attempt_count[0] += 1
        if attempt_count[0] < 2:
            from urllib.error import HTTPError
            raise HTTPError(req.full_url, 503, "Service Unavailable", {}, None)

        class FakeResp:
            status = 200
            def read(self): return b'[]'
            def __enter__(self): return self
            def __exit__(self, *a): pass

        return FakeResp()

    monkeypatch.setattr("photondata.connectors.eodhd.time.sleep", lambda s: None)
    monkeypatch.setattr("photondata.connectors.eodhd.urlopen", fake_urlopen)
    result = c._request_json("/eod/AAPL.US")
    assert attempt_count[0] == 2


def test_404_returns_empty_list(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_urlopen(req, timeout=None):
        from urllib.error import HTTPError
        raise HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr("photondata.connectors.eodhd.urlopen", fake_urlopen)
    result = c._request_json("/eod/INVALID.US")
    assert result == []


def test_exhausted_retries_raises(monkeypatch):
    c = EodhdConnector(api_key="x", max_retries=2)

    def fake_urlopen(req, timeout=None):
        from urllib.error import URLError
        raise URLError("connection refused")

    monkeypatch.setattr("photondata.connectors.eodhd.time.sleep", lambda s: None)
    monkeypatch.setattr("photondata.connectors.eodhd.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="EODHD request failed"):
        c._request_json("/eod/AAPL.US")


def test_no_api_key_raises():
    c = EodhdConnector(api_key=None)
    c.api_key = None
    with pytest.raises(RuntimeError, match="EODHD_API_KEY is required"):
        c._request_json("/eod/AAPL.US")


def test_request_json_includes_api_token(monkeypatch):
    """Verify api_token is passed in query params."""
    c = EodhdConnector(api_key="MY_KEY_123")
    captured_url = []

    class FakeResp:
        status = 200
        def read(self): return b'[]'
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake_urlopen(req, timeout=None):
        captured_url.append(req.full_url)
        return FakeResp()

    monkeypatch.setattr("photondata.connectors.eodhd.urlopen", fake_urlopen)
    c._request_json("/eod/AAPL.US")
    assert "api_token=MY_KEY_123" in captured_url[0]
    assert "fmt=json" in captured_url[0]


# ── Credential loading ───────────────────────────────────────────────

def test_connector_reads_key_from_local_config(monkeypatch):
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    from photondata.connectors import eodhd as mod
    monkeypatch.setattr(mod, "get_secret", lambda *args, **kwargs: "LOCAL_KEY_123")
    c = mod.EodhdConnector(api_key=None)
    assert c.api_key == "LOCAL_KEY_123"


def test_env_var_takes_precedence(monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "ENV_KEY_456")
    c = EodhdConnector(api_key=None)
    assert c.api_key == "ENV_KEY_456"


def test_explicit_key_takes_precedence(monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "ENV_KEY")
    c = EodhdConnector(api_key="EXPLICIT_KEY")
    assert c.api_key == "EXPLICIT_KEY"


# ── Snapshot ─────────────────────────────────────────────────────────

def test_snapshot_empty():
    c = EodhdConnector(api_key="x")
    assert c.snapshot([]).empty


def test_snapshot_returns_data(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return {"timestamp": int(time.time()), "open": 100, "high": 105, "low": 99, "close": 103, "volume": 50000}

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.snapshot(["AAPL"])
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "AAPL"
    assert df.iloc[0]["close"] == 103
    assert "time" in df.columns


def test_snapshot_multiple_symbols(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        return {"timestamp": int(time.time()), "open": 100, "high": 105, "low": 99, "close": 103, "volume": 50000}

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.snapshot(["AAPL", "MSFT", "GOOG"])
    assert len(df) == 3
    assert set(df["symbol"]) == {"AAPL", "MSFT", "GOOG"}


def test_snapshot_handles_api_error(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        raise RuntimeError("API error")

    monkeypatch.setattr(c, "_request_json", fake_request)
    df = c.snapshot(["AAPL"])
    assert df.empty


def test_snapshot_uses_correct_endpoint(monkeypatch):
    c = EodhdConnector(api_key="x")
    captured = []

    def fake_request(endpoint, params=None):
        captured.append(endpoint)
        return {"timestamp": int(time.time()), "open": 100, "high": 105, "low": 99, "close": 103, "volume": 50000}

    monkeypatch.setattr(c, "_request_json", fake_request)
    c.snapshot(["AAPL"])
    assert "/real-time/AAPL.US" in captured[0]


# ── get_constituents ─────────────────────────────────────────────────

def test_get_constituents(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        assert "GSPC.INDX" in endpoint
        return {
            "AAPL.US": {"Code": "AAPL.US", "Name": "Apple Inc", "Sector": "Technology", "Industry": "Consumer Electronics"},
            "MSFT.US": {"Code": "MSFT.US", "Name": "Microsoft", "Sector": "Technology", "Industry": "Software"},
        }

    monkeypatch.setattr(c, "_request_json", fake_request)
    result = c.get_constituents("GSPC")
    assert len(result) == 2
    tickers = {r["ticker"] for r in result}
    assert tickers == {"AAPL", "MSFT"}
    assert all("name" in r and "sector" in r for r in result)


def test_get_constituents_empty(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {})
    assert c.get_constituents() == []


def test_get_constituents_error(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fail")))
    assert c.get_constituents() == []


def test_get_constituents_history(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        assert "GSPC.INDX" in endpoint
        assert params and params.get("historical") == 1
        return {
            "0": {"Code": "AAPL", "Name": "Apple", "StartDate": "2010-01-04", "EndDate": "0000-00-00", "IsActiveNow": 1, "IsDelisted": 0},
            "1": {"Code": "FOO", "Name": "Foo", "StartDate": "2015-01-02", "EndDate": "2016-02-03", "IsActiveNow": 0, "IsDelisted": 1},
        }

    monkeypatch.setattr(c, "_request_json", fake_request)
    out = c.get_constituents_history("GSPC.INDX")
    assert isinstance(out, list)
    assert {r["Code"] for r in out} == {"AAPL", "FOO"}
    one = {r["Code"]: r for r in out}
    assert one["AAPL"]["StartDate"] == "2010-01-04"
    assert one["FOO"]["EndDate"] == "2016-02-03"

def test_get_constituents_history_accepts_list_payload(monkeypatch):
    c = EodhdConnector(api_key="x")

    def fake_request(endpoint, params=None):
        assert "GSPC.INDX" in endpoint
        return [
            {"Code": "AAPL", "Name": "Apple", "StartDate": "2010-01-04", "EndDate": "0000-00-00", "IsActiveNow": 1, "IsDelisted": 0},
            {"Code": "FOO", "Name": "Foo", "StartDate": "2015-01-02", "EndDate": "2016-02-03", "IsActiveNow": 0, "IsDelisted": 1},
        ]

    monkeypatch.setattr(c, "_request_json", fake_request)
    out = c.get_constituents_history("GSPC.INDX")
    assert isinstance(out, list)
    assert {r["Code"] for r in out} == {"AAPL", "FOO"}


def test_get_constituents_history_empty(monkeypatch):
    c = EodhdConnector(api_key="x")
    monkeypatch.setattr(c, "_request_json", lambda *a, **kw: {})
    assert c.get_constituents_history("GSPC") == []


# ── Registry integration ────────────────────────────────────────────

def test_registry_has_eodhd():
    """EODHD must be registered in the connector registry."""
    from photondata.connectors import _ensure_registered, _REGISTRY
    _ensure_registered()
    assert "eodhd" in _REGISTRY
    from photondata.connectors.eodhd import EodhdConnector
    assert _REGISTRY["eodhd"] is EodhdConnector


def test_get_connector_returns_eodhd(monkeypatch):
    """get_connector('eodhd') should return an EodhdConnector instance."""
    # Clear singleton cache to ensure fresh creation
    from photondata.connectors import _INSTANCES, get_connector
    _INSTANCES.pop("eodhd", None)
    monkeypatch.setenv("EODHD_API_KEY", "test_key")
    c = get_connector("eodhd")
    from photondata.connectors.eodhd import EodhdConnector
    assert isinstance(c, EodhdConnector)


def test_get_connector_with_config_passes_kwargs(monkeypatch):
    """get_connector_with_config should pass kwargs to constructor."""
    from photondata.connectors import get_connector_with_config
    c = get_connector_with_config("eodhd", cache={}, api_key="custom_key", exchange="LSE")
    assert c.api_key == "custom_key"
    assert c.exchange == "LSE"


# ── FlexData integration ─────────────────────────────────────────────

class TestFlexDataIntegration:
    """Test that EODHD connector works correctly through FlexData orchestrator."""

    def test_download_daily_via_flexdata(self, tmp_path, monkeypatch):
        """db.download('AAPL', source='eodhd') should work end-to-end."""
        from photondata.core import FlexData
        db = FlexData(str(tmp_path))

        def fake_download_bars(sym, tf, start, end, adjusted):
            return pd.DataFrame({
                "time": [pd.Timestamp("2024-01-02")],
                "symbol": [sym],
                "open": [100.0], "high": [105.0], "low": [99.0],
                "close": [104.0 if adjusted else 103.0],
                "volume": [50000.0],
            })

        c = db._get_connector("eodhd")
        monkeypatch.setattr(c, "download_bars", fake_download_bars)

        result = db.download("AAPL", source="eodhd", start="2024-01-02", end="2024-01-02")
        assert result["success"] == 1
        assert result["failed"] == 0

        # Verify data stored in eodhd source directory
        adj_df = db.get("AAPL", source="eodhd", adjusted=True, realtime=False, sync=False)
        assert len(adj_df) == 1
        assert adj_df.iloc[0]["close"] == 104.0

        raw_df = db.get("AAPL", source="eodhd", adjusted=False, realtime=False, sync=False)
        assert len(raw_df) == 1
        assert raw_df.iloc[0]["close"] == 103.0

    def test_download_all_via_flexdata(self, tmp_path, monkeypatch):
        """db.download_all(source='eodhd') should list symbols then download."""
        from photondata.core import FlexData
        from unittest.mock import MagicMock
        db = FlexData(str(tmp_path))

        mock_connector = MagicMock()
        mock_connector.list_symbols.return_value = [
            {"ticker": "AAPL", "name": "Apple"},
            {"ticker": "MSFT", "name": "Microsoft"},
        ]
        mock_connector.download_bars.side_effect = lambda sym, tf, start, end, adj: pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02")],
            "symbol": [sym],
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [103.0], "volume": [50000.0],
        })
        mock_connector.api_key = "test"
        monkeypatch.setattr(db, "_get_connector", lambda source: mock_connector)

        result = db.download_all(source="eodhd")
        assert result["success"] == 2
        assert result["failed"] == 0
        assert mock_connector.list_symbols.called
        assert mock_connector.download_bars.called

    def test_realtime_snapshot_via_flexdata(self, tmp_path, monkeypatch):
        """FlexData._fetch_realtime_candle should call EODHD snapshot."""
        from photondata.core import FlexData
        db = FlexData(str(tmp_path))

        c = db._get_connector("eodhd")
        monkeypatch.setattr(c, "snapshot", lambda syms: pd.DataFrame({
            "symbol": ["AAPL"],
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [103.0], "volume": [50000.0],
            "time": [pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)],
        }))

        rt = db._fetch_realtime_candle("eodhd", ["AAPL"], None)
        assert len(rt) == 1
        assert rt.iloc[0]["symbol"] == "AAPL"

    def test_eodhd_data_isolated_from_polygon(self, tmp_path, monkeypatch):
        """EODHD data should be stored in separate directory from Polygon."""
        from photondata.core import FlexData
        db = FlexData(str(tmp_path))
        # Disable auto-sync so get() doesn't download real data
        monkeypatch.setattr(db, "_ensure_data", lambda *a, **kw: None)

        df_eodhd = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02")],
            "symbol": ["AAPL"], "open": [100.0], "high": [105.0],
            "low": [99.0], "close": [103.0], "volume": [50000.0],
        })
        df_polygon = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02")],
            "symbol": ["AAPL"], "open": [200.0], "high": [205.0],
            "low": [199.0], "close": [203.0], "volume": [90000.0],
        })

        db._store.write_symbol("eodhd", "AAPL", df_eodhd, "1d", True)
        db._store.write_symbol("polygon", "AAPL", df_polygon, "1d", True)

        eodhd_data = db.get("AAPL", source="eodhd", adjusted=True)
        polygon_data = db.get("AAPL", source="polygon", adjusted=True)

        assert eodhd_data.iloc[0]["close"] == 103.0
        assert polygon_data.iloc[0]["close"] == 203.0

    def test_symbols_lists_eodhd_source(self, tmp_path):
        """db.symbols(source='eodhd') should list locally stored symbols."""
        from photondata.core import FlexData
        db = FlexData(str(tmp_path))

        df = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02")],
            "symbol": ["AAPL"], "open": [100.0], "high": [105.0],
            "low": [99.0], "close": [103.0], "volume": [50000.0],
        })
        db._store.write_symbol("eodhd", "AAPL", df, "1d", True)

        syms = db.symbols(source="eodhd")
        assert "AAPL" in syms
