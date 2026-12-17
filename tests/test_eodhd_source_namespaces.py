import pandas as pd
import pytest

import photondata.connectors as connector_registry
from photondata.core import FlexData


class NamespaceFakeConnector:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.api_key = kwargs.get("api_key", "x")
        self.snapshot_calls = []
        self.list_symbol_calls = []

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        return pd.DataFrame({
            "time": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "symbol": [symbol, symbol],
            "open": [10.0, 11.0],
            "high": [11.0, 12.0],
            "low": [9.0, 10.0],
            "close": [10.5 if adjusted else 10.0, 11.5 if adjusted else 11.0],
            "volume": [1000.0, 1100.0],
        })

    def list_symbols(self, market="stocks", type="CS", symbol_status="active"):
        self.list_symbol_calls.append({
            "market": market,
            "type": type,
            "symbol_status": symbol_status,
        })
        return [{"ticker": "RY"}, {"ticker": "CBA"}]

    def snapshot(self, symbols):
        self.snapshot_calls.append(list(symbols))
        raise AssertionError("non-US EODHD realtime should not be fetched")


class ExchangeRecordingConnector:
    def __init__(self, exchange="US", **kwargs):
        self.exchange = exchange
        self.kwargs = kwargs
        self.api_key = "x"


class ConfigRecordingConnector:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.api_key = "x"


def test_get_connector_uses_eodhd_provider_with_exchange_namespace(tmp_path, monkeypatch):
    calls = []

    def fake_get_connector(source, **kwargs):
        calls.append((source, kwargs))
        return NamespaceFakeConnector(**kwargs)

    monkeypatch.setattr("photondata.core.get_connector", fake_get_connector)
    db = FlexData(str(tmp_path), show_progress=False)

    conn = db._get_connector("eodhd/to")

    assert isinstance(conn, NamespaceFakeConnector)
    assert calls[0][0] == "eodhd"
    assert calls[0][1]["exchange"] == "TO"
    assert "cache" in calls[0][1]


def test_namespaced_eodhd_connectors_are_cached_by_exchange(tmp_path, monkeypatch):
    monkeypatch.setitem(connector_registry._REGISTRY, "eodhd", ExchangeRecordingConnector)
    db = FlexData(str(tmp_path), show_progress=False)

    to_conn = db._get_connector("eodhd/to")
    au_conn = db._get_connector("eodhd/au")
    to_conn_again = db._get_connector("eodhd/to")

    assert to_conn.exchange == "TO"
    assert au_conn.exchange == "AU"
    assert to_conn is not au_conn
    assert to_conn_again is to_conn


def test_legacy_eodhd_connector_does_not_reuse_namespaced_exchange(tmp_path, monkeypatch):
    monkeypatch.setitem(connector_registry._REGISTRY, "eodhd", ExchangeRecordingConnector)
    db = FlexData(str(tmp_path), show_progress=False)

    to_conn = db._get_connector("eodhd/to")
    legacy_conn = db._get_connector("eodhd")
    legacy_conn_again = db._get_connector("eodhd")

    assert to_conn.exchange == "TO"
    assert legacy_conn.exchange == "US"
    assert legacy_conn is not to_conn
    assert legacy_conn_again is legacy_conn


def test_configured_connector_cache_key_includes_constructor_kwargs(monkeypatch):
    monkeypatch.setitem(connector_registry._REGISTRY, "cachetest", ConfigRecordingConnector)
    cache = {}

    first_a = connector_registry.get_connector_with_config("cachetest", cache=cache, region="A")
    second_a = connector_registry.get_connector_with_config("cachetest", cache=cache, region="A")
    first_b = connector_registry.get_connector_with_config("cachetest", cache=cache, region="B")
    plain_one = connector_registry.get_connector_with_config("cachetest", cache=cache)
    plain_two = connector_registry.get_connector_with_config("cachetest", cache=cache)

    assert second_a is first_a
    assert first_b is not first_a
    assert first_a.kwargs == {"region": "A"}
    assert first_b.kwargs == {"region": "B"}
    assert plain_two is plain_one
    assert plain_one.kwargs == {}


def test_configured_connector_cache_key_handles_nested_kwargs(monkeypatch):
    monkeypatch.setitem(connector_registry._REGISTRY, "cachetest", ConfigRecordingConnector)
    cache = {}

    first = connector_registry.get_connector_with_config(
        "cachetest",
        cache=cache,
        options={"feeds": ["sip", "iex"], "retries": 2},
    )
    second = connector_registry.get_connector_with_config(
        "cachetest",
        cache=cache,
        options={"retries": 2, "feeds": ["sip", "iex"]},
    )

    assert second is first


def test_download_namespaced_eodhd_writes_isolated_store(tmp_path, monkeypatch):
    calls = []

    def fake_get_connector(source, **kwargs):
        calls.append((source, kwargs))
        return NamespaceFakeConnector(**kwargs)

    monkeypatch.setattr("photondata.core.get_connector", fake_get_connector)
    db = FlexData(str(tmp_path), show_progress=False)

    result = db.download("RY", source="eodhd/to", start="2024-01-01", end="2024-01-03")

    assert result["success"] == 1
    assert (tmp_path / "eodhd" / "to" / "bars" / "1d" / "adjusted" / "RY.parquet").exists()
    assert (tmp_path / "eodhd" / "to" / "bars" / "1d" / "raw" / "RY.parquet").exists()
    assert not (tmp_path / "eodhd" / "bars" / "1d" / "raw" / "RY.parquet").exists()
    assert calls[0][0] == "eodhd"
    assert calls[0][1]["exchange"] == "TO"


def test_non_us_eodhd_intraday_download_fails_clearly(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)

    with pytest.raises(ValueError, match="Intraday downloads are not supported"):
        db.download("RY", source="eodhd/to", timeframe="5m")


def test_non_us_eodhd_realtime_merge_is_skipped(tmp_path, monkeypatch):
    fake = NamespaceFakeConnector()
    monkeypatch.setattr("photondata.core.get_connector", lambda *a, **kw: fake)
    db = FlexData(str(tmp_path), show_progress=False)
    db.download("RY", source="eodhd/to", start="2024-01-01", end="2024-01-03")

    out = db.get("RY", source="eodhd/to", sync=False, realtime=True)

    assert not out.empty
    assert fake.snapshot_calls == []


def test_update_namespaced_eodhd_uses_namespaced_connector_and_state(tmp_path, monkeypatch):
    calls = []

    def fake_get_connector(source, **kwargs):
        calls.append((source, kwargs))
        return NamespaceFakeConnector(**kwargs)

    monkeypatch.setattr("photondata.core.get_connector", fake_get_connector)
    db = FlexData(str(tmp_path), show_progress=False)
    db.download("RY", source="eodhd/to", start="2024-01-01", end="2024-01-02")
    calls.clear()

    result = db.update("RY", source="eodhd/to", use_grouped=False)

    assert result["success"] == 1
    assert db._store.read_state("eodhd/to")["RY"]["1d"]["adjusted"]
    assert calls[0][0] == "eodhd"
    assert calls[0][1]["exchange"] == "TO"


def test_list_symbols_namespaced_eodhd_accepts_symbol_status(tmp_path, monkeypatch):
    fake = NamespaceFakeConnector()
    calls = []

    def fake_get_connector(source, **kwargs):
        calls.append((source, kwargs))
        return fake

    monkeypatch.setattr("photondata.core.get_connector", fake_get_connector)
    db = FlexData(str(tmp_path), show_progress=False)

    rows = db.list_symbols(source="eodhd/to", market="stocks", symbol_status="all")

    assert [r["ticker"] for r in rows] == ["RY", "CBA"]
    assert calls[0][0] == "eodhd"
    assert calls[0][1]["exchange"] == "TO"
    assert fake.list_symbol_calls == [{
        "market": "stocks",
        "type": "CS",
        "symbol_status": "all",
    }]


def test_list_symbols_rejects_symbol_status_for_non_eodhd_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "photondata.core.get_connector",
        lambda source, **kwargs: NamespaceFakeConnector(**kwargs),
    )
    db = FlexData(str(tmp_path), show_progress=False)

    with pytest.raises(ValueError, match="symbol_status is supported only for source='eodhd"):
        db.list_symbols(source="polygon", symbol_status="all")


def test_download_all_namespaced_eodhd_stores_tickers_in_namespace(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "photondata.core.get_connector",
        lambda source, **kwargs: NamespaceFakeConnector(**kwargs),
    )
    db = FlexData(str(tmp_path), show_progress=False)

    result = db.download_all(source="eodhd/au", start="2024-01-01", end="2024-01-03")

    assert result["success"] == 2
    tickers = db._store.read_tickers("eodhd/au")
    assert set(tickers["ticker"]) == {"RY", "CBA"}


def test_ranked_volume_helpers_use_namespaced_store(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    dates = pd.bdate_range("2024-01-01", periods=5)
    for symbol, volume in [("RY", 1000.0), ("CBA", 100.0)]:
        bars = pd.DataFrame({
            "time": dates,
            "symbol": symbol,
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.0,
            "volume": volume,
        })
        db._store.write_symbol("eodhd/to", symbol, bars, "1d", False)
    db._store.write_symbol("eodhd", "AAPL", bars.assign(symbol="AAPL", volume=999999.0), "1d", False)

    selected = db.top_symbols_by_volume(
        top=1,
        window=2,
        as_of="2024-01-05",
        source="eodhd/to",
        adjusted=False,
    )

    assert selected == ["RY"]
