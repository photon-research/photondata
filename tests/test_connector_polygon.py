"""Tests for standalone PolygonConnector behavior (no network)."""
import pandas as pd
import pytest
from unittest.mock import patch
from photondata.connectors.polygon import PolygonConnector


def test_download_error_returns_symbol_diagnostic():
    c = PolygonConnector(api_key="x")
    with patch.object(c, "_download_chunk", side_effect=RuntimeError("timeout")):
        result = c.download_bars(
            "AAPL", "1d", "2024-01-01", "2024-01-03", adjusted=True
        )
    assert result.empty
    assert result.attrs["_flexdata_failed_symbols"] == {
        "AAPL": "RuntimeError: timeout"
    }


def test_timeframe_mapping():
    c = PolygonConnector(api_key="x")
    assert c._timeframe_to_params("1d") == ("day", 1)
    assert c._timeframe_to_params("5m") == ("minute", 5)
    assert c._timeframe_to_params("2h") == ("hour", 2)
    assert c._timeframe_to_params("3d") == ("day", 3)
    assert c._timeframe_to_params("2mo") == ("month", 2)
    with pytest.raises(ValueError):
        c._timeframe_to_params("bad")


def test_normalize_intraday_filters_regular_hours():
    c = PolygonConnector(api_key="x", convert_to_tz="US/Eastern", filter_us_regular_hours=True)
    rows = [
        {"t": 1704209400000, "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 1000, "vw": 10.3, "n": 10},  # 12:30 ET
        {"t": 1704195000000, "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 1000, "vw": 10.3, "n": 10},  # 08:30 ET
    ]
    df = c._normalize_aggs(rows, symbol="AAPL", timespan="minute")
    assert len(df) == 1
    assert set(["time", "symbol", "open", "high", "low", "close", "volume"]).issubset(df.columns)
    assert df.iloc[0]["symbol"] == "AAPL"


def test_normalize_weekly_not_filtered_like_intraday():
    c = PolygonConnector(api_key="x", convert_to_tz="US/Eastern", filter_us_regular_hours=True)
    rows = [{"t": 1704195000000, "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 1000}]  # 08:30 ET
    df = c._normalize_aggs(rows, symbol="AAPL", timespan="week")
    assert len(df) == 1


def test_normalize_preserves_extra_fields():
    c = PolygonConnector(api_key="x")
    rows = [{
        "t": 1704195000000,
        "o": 10,
        "h": 11,
        "l": 9,
        "c": 10.5,
        "v": 1000,
        "vw": 10.2,
        "n": 25,
        "otc": False,
    }]
    df = c._normalize_aggs(rows, symbol="AAPL", timespan="day")
    assert "vwap" in df.columns
    assert "cnt" in df.columns
    assert "otc" in df.columns


def test_download_bars_uses_chunk_fetch(monkeypatch):
    c = PolygonConnector(api_key="x")

    def fake_chunk(symbol, timespan, multiplier, start_date, end_date, adjusted):
        return [{"t": 1704209400000, "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 1000}]

    monkeypatch.setattr(c, "_download_chunk", fake_chunk)
    df = c.download_bars("AAPL", "1d", "2024-01-02", "2024-01-02", adjusted=True)
    assert not df.empty
    assert "time" in df.columns
    assert "symbol" in df.columns
    assert df.iloc[0]["symbol"] == "AAPL"


def test_download_bars_timestamp_end_is_exclusive(monkeypatch):
    c = PolygonConnector(api_key="x", filter_us_regular_hours=False)

    def fake_chunk(*_args, **_kwargs):
        return [
            {"t": int(pd.Timestamp("2024-01-02 14:59", tz="UTC").timestamp() * 1000),
             "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 1000},
            {"t": int(pd.Timestamp("2024-01-02 15:00", tz="UTC").timestamp() * 1000),
             "o": 20, "h": 21, "l": 19, "c": 20.5, "v": 2000},
        ]

    monkeypatch.setattr(c, "_download_chunk", fake_chunk)
    df = c.download_bars(
        "AAPL", "1m", "2024-01-02T14:59:00+00:00",
        "2024-01-02T15:00:00+00:00", adjusted=False,
    )

    assert df["time"].tolist() == [pd.Timestamp("2024-01-02 14:59")]


def test_download_bars_naive_timestamp_bounds_are_new_york_half_open(monkeypatch):
    c = PolygonConnector(api_key="x", filter_us_regular_hours=False)

    def fake_chunk(*_args, **_kwargs):
        return [
            {"t": int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000),
             "o": px, "h": px, "l": px, "c": px, "v": 1}
            for ts, px in (
                ("2024-06-03 18:59", 1),
                ("2024-06-03 19:00", 2),
                ("2024-06-03 19:29", 3),
                ("2024-06-03 19:30", 4),
            )
        ]

    monkeypatch.setattr(c, "_download_chunk", fake_chunk)
    df = c.download_bars(
        "AAPL", "1m", "2024-06-03 15:00:00",
        "2024-06-03 15:30:00", adjusted=False,
    )

    assert df["close"].tolist() == [2, 3]


def test_daily_timestamp_bounds_filter_session_date_labels(monkeypatch):
    c = PolygonConnector(api_key="x", filter_us_regular_hours=False)

    def fake_chunk(*_args, **_kwargs):
        return [
            {"t": int(pd.Timestamp(day, tz="UTC").timestamp() * 1000),
             "o": px, "h": px, "l": px, "c": px, "v": 1}
            for day, px in (("2024-06-03", 1), ("2024-06-04", 2))
        ]

    monkeypatch.setattr(c, "_download_chunk", fake_chunk)
    df = c.download_bars(
        "AAPL", "1d", pd.Timestamp("2024-06-03 00:00"),
        pd.Timestamp("2024-06-04 00:00"), adjusted=False,
    )

    assert df["time"].tolist() == [pd.Timestamp("2024-06-03")]


def test_download_chunk_handles_next_url(monkeypatch):
    c = PolygonConnector(api_key="x")
    calls = []

    def fake_request(url_or_path, params=None):
        calls.append(url_or_path)
        if len(calls) == 1:
            return {"results": [{"t": 1, "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}], "next_url": "https://api.polygon.io/next"}
        return {"results": [{"t": 2, "o": 2, "h": 2, "l": 2, "c": 2, "v": 2}]}

    monkeypatch.setattr(c, "_request_json", fake_request)
    rows = c._download_chunk("AAPL", "minute", 1, pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-01-01").date(), True)
    assert len(rows) == 2


def test_today_candle_from_minutes_filters_rth_independent_of_connector_flag(monkeypatch):
    c = PolygonConnector(api_key="x", filter_us_regular_hours=False)
    fixed_now = pd.Timestamp("2024-01-02 12:00", tz="US/Eastern")
    def _fake_now(tz=None):
        if tz is None:
            return fixed_now.tz_localize(None)
        return fixed_now.tz_convert(tz)
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))

    def _t_ms(et_ts: str) -> int:
        return int(pd.Timestamp(et_ts, tz="America/New_York").tz_convert("UTC").value // 10**6)

    rows = [
        {"t": _t_ms("2024-01-02 09:29"), "o": 1, "h": 1, "l": 1, "c": 1, "v": 10, "vw": 1.0, "n": 1},  # pre
        {"t": _t_ms("2024-01-02 09:30"), "o": 2, "h": 2, "l": 2, "c": 2, "v": 20, "vw": 2.0, "n": 1},  # open
        {"t": _t_ms("2024-01-02 15:59"), "o": 3, "h": 5, "l": 3, "c": 4, "v": 30, "vw": 4.0, "n": 1},  # rth
        {"t": _t_ms("2024-01-02 16:00"), "o": 99, "h": 99, "l": 99, "c": 99, "v": 999, "vw": 99.0, "n": 1},  # excluded
    ]
    monkeypatch.setattr(c, "_download_chunk", lambda *args, **kwargs: rows)
    out = c.today_candle_from_minutes(["AAPL"])
    assert len(out) == 1
    assert out.iloc[0]["open"] == 2.0
    assert out.iloc[0]["high"] == 5.0
    assert out.iloc[0]["low"] == 2.0
    assert out.iloc[0]["close"] == 4.0
    assert out.iloc[0]["volume"] == 50.0


def test_list_symbols_paginates_and_dedupes(monkeypatch):
    c = PolygonConnector(api_key="x")
    calls = []

    def fake_request(url_or_path, params=None):
        calls.append((url_or_path, params))
        if isinstance(url_or_path, str) and "/v3/reference/tickers" in url_or_path and params and params.get("active") == "true":
            return {"results": [{"ticker": "AAPL"}, {"ticker": "MSFT"}], "next_url": "https://api.polygon.io/v3/reference/tickers?page=2"}
        if isinstance(url_or_path, str) and "page=2" in url_or_path:
            return {"results": [{"ticker": "QQQ"}]}
        if isinstance(url_or_path, str) and "/v3/reference/tickers" in url_or_path and params and params.get("active") == "false":
            return {"results": [{"ticker": "AAPL"}, {"ticker": "OLD1"}]}
        return {"results": []}

    monkeypatch.setattr(c, "_request_json", fake_request)
    out = c.list_symbols()
    assert [x["ticker"] for x in out] == ["AAPL", "MSFT", "QQQ", "OLD1"]
    assert len(calls) >= 3


def test_connector_reads_key_from_local_config(monkeypatch):
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    monkeypatch.delenv("POLYGON_KEY", raising=False)
    from photondata.connectors import polygon as mod
    monkeypatch.setattr(mod, "get_secret", lambda *args, **kwargs: "LOCAL_KEY_123")
    c = mod.PolygonConnector(api_key=None)
    assert c.api_key == "LOCAL_KEY_123"


class TestSnapshot:
    """Tests for snapshot() staleness and zero-close filtering."""

    def test_snapshot_filters_stale_data(self, monkeypatch):
        """Weekend/holiday: updated_ns from yesterday → returns empty."""
        c = PolygonConnector(api_key="x")
        yesterday_ns = int((pd.Timestamp.now("UTC") - pd.Timedelta("1d")).value)

        def fake_request(url, params=None):
            return {"tickers": [{
                "ticker": "AAPL", "updated": yesterday_ns,
                "day": {"o": 100, "h": 105, "l": 99, "c": 103, "v": 1000, "vw": 102, "n": 50},
            }]}

        monkeypatch.setattr(c, "_request_json", fake_request)
        df = c.snapshot(["AAPL"])
        assert df.empty

    def test_snapshot_passes_fresh_data(self, monkeypatch):
        """During market hours: updated_ns from today → returns data."""
        c = PolygonConnector(api_key="x")
        now_ns = int(pd.Timestamp.now("UTC").value)

        def fake_request(url, params=None):
            return {"tickers": [{
                "ticker": "AAPL", "updated": now_ns,
                "day": {"o": 100, "h": 105, "l": 99, "c": 103, "v": 1000, "vw": 102, "n": 50},
            }]}

        monkeypatch.setattr(c, "_request_json", fake_request)
        df = c.snapshot(["AAPL"])
        assert len(df) == 1
        assert df.iloc[0]["close"] == 103
        assert df.iloc[0]["symbol"] == "AAPL"
        today_naive = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None)
        assert df.iloc[0]["time"] == today_naive

    def test_snapshot_filters_zero_close(self, monkeypatch):
        """Before market open: close=0 → filtered out."""
        c = PolygonConnector(api_key="x")
        now_ns = int(pd.Timestamp.now("UTC").value)

        def fake_request(url, params=None):
            return {"tickers": [{
                "ticker": "AAPL", "updated": now_ns,
                "day": {"o": 0, "h": 0, "l": 0, "c": 0, "v": 0, "vw": 0, "n": 0},
            }]}

        monkeypatch.setattr(c, "_request_json", fake_request)
        df = c.snapshot(["AAPL"])
        assert df.empty

    def test_snapshot_empty_symbols(self):
        c = PolygonConnector(api_key="x")
        assert c.snapshot([]).empty

    def test_snapshot_batches_large_requests(self, monkeypatch):
        """More than 50 symbols should produce multiple API calls."""
        c = PolygonConnector(api_key="x")
        calls = []
        now_ns = int(pd.Timestamp.now("UTC").value)

        def fake_request(url, params=None):
            calls.append(params)
            tickers = params.get("tickers", "").split(",") if params else []
            return {"tickers": [{
                "ticker": t, "updated": now_ns,
                "day": {"o": 100, "h": 105, "l": 99, "c": 103, "v": 1000},
            } for t in tickers]}

        monkeypatch.setattr(c, "_request_json", fake_request)
        syms = [f"SYM{i}" for i in range(75)]
        df = c.snapshot(syms)
        assert len(calls) == 2  # 50 + 25
        assert len(df) == 75
