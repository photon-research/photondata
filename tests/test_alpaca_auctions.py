from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from photondata.connectors import alpaca_auctions as auctions


# Hand-written payload in the grouped shape the raw REST auctions endpoints return
# (made-up prices, sizes and times).
LIVE_SINGLE_PAYLOAD = {
    "symbol": "AAPL",
    "auctions": [
        {
            "d": "2024-06-03",
            "o": [
                {"c": "Q", "p": 99.90, "s": 3, "t": "2024-06-03T13:30:00.100000000Z", "x": "P"},
                {"c": "O", "p": 100.00, "s": 1000, "t": "2024-06-03T13:30:00.600000000Z", "x": "Q"},
            ],
            "c": [
                {"c": "6", "p": 101.03, "s": 5000, "t": "2024-06-03T20:00:00.070000000Z", "x": "Q"},
                {"c": "M", "p": 101.09, "s": 199, "t": "2024-06-03T20:00:00.073000000Z", "x": "P"},
            ],
        }
    ],
    "next_page_token": None,
}

LIVE_MULTI_PAYLOAD = {
    "auctions": {
        "AAPL": LIVE_SINGLE_PAYLOAD["auctions"],
        "MSFT": [
            {
                "d": "2024-06-03",
                "o": [
                    {"c": "Q", "p": 200.30, "s": 2, "t": "2024-06-03T13:30:00.030000000Z", "x": "P"},
                    {"c": "O", "p": 200.50, "s": 3000, "t": "2024-06-03T13:30:01.100000000Z", "x": "Q"},
                ],
                "c": [
                    {"c": "M", "p": 199.60, "s": 146, "t": "2024-06-03T20:00:00.030000000Z", "x": "P"},
                    {"c": "6", "p": 199.50, "s": 2000, "t": "2024-06-03T20:00:00.240000000Z", "x": "Q"},
                ],
            }
        ],
    },
    "next_page_token": None,
}


def _make_event(symbol: str, timestamp: str, *, price: float, size: float, exchange: str, condition: str) -> dict:
    return {
        "symbol": symbol,
        "t": timestamp,
        "p": price,
        "s": size,
        "x": exchange,
        "c": condition,
    }


@pytest.mark.parametrize("failed_day,expected", [("2024-01-04", "2024-01-03"),
                                                ("2024-01-03", "2024-01-02")])
def test_auction_coverage_stops_at_first_failed_chunk(monkeypatch, failed_day, expected):
    connector = MagicMock()
    connector.api_key = "test"
    connector.secret_key = "test"
    def paginate(*args, **kwargs):
        if kwargs["params"]["start"] == failed_day:
            raise RuntimeError("outage")
        return []
    monkeypatch.setattr(auctions, "_paginate_auction_endpoint", paginate)
    monkeypatch.setattr(auctions, "resolve_listing_exchange_map", lambda *a: {})
    monkeypatch.setattr(auctions, "resolve_session_boundaries", lambda *a: {})
    result = auctions.download_primary_auction_daily(
        connector, ["AAPL"], "2024-01-02", "2024-01-04",
        source_opts={"auction_chunk_days": 1})
    assert result["coverage_updates"]["AAPL"] == pd.Timestamp(expected)


def test_apply_auction_state_updates_tracks_complete_through(tmp_path):
    auctions.apply_auction_state_updates(tmp_path, {"AAPL": pd.Timestamp("2024-01-05")})
    state = auctions.read_auction_state(tmp_path)
    assert state["AAPL"]["complete_through"] == "2024-01-05"
    auctions.apply_auction_state_updates(tmp_path, {"AAPL": None, "MSFT": pd.Timestamp("2024-01-08")})
    state = auctions.read_auction_state(tmp_path)
    assert state["AAPL"]["complete_through"] == "2024-01-05"
    assert state["MSFT"]["complete_through"] == "2024-01-08"


def test_write_upsert_and_read_auction_symbol(tmp_path):
    first = pd.DataFrame(
        {
            "time": [pd.Timestamp("2024-01-02")],
            "open_auction": [100.0],
            "close_auction": [101.0],
            "open_auction_volume": [10.0],
            "close_auction_volume": [20.0],
        }
    )
    second = pd.DataFrame(
        {
            "time": [pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-02")],
            "open_auction": [102.0, 103.0],
            "close_auction": [104.0, 105.0],
            "open_auction_volume": [11.0, 12.0],
            "close_auction_volume": [21.0, 22.0],
        }
    )
    auctions.write_auction_symbol(tmp_path, "AAPL", first)
    auctions.upsert_auction_symbol(tmp_path, "AAPL", second)
    out = auctions.read_auction_symbol(tmp_path, "AAPL")
    assert list(out.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert out.loc[pd.Timestamp("2024-01-02"), "open_auction"] == 103.0
    assert out.loc[pd.Timestamp("2024-01-03"), "close_auction"] == 104.0


def test_normalize_primary_auction_daily_prefers_primary_exchange_and_official_codes():
    payload = [
        _make_event("AAPL", "2024-01-02T14:30:00Z", price=100.0, size=10.0, exchange="Q", condition="O"),
        _make_event("AAPL", "2024-01-02T14:30:30Z", price=101.0, size=15.0, exchange="Q", condition="Q"),
        _make_event("AAPL", "2024-01-02T21:00:00Z", price=102.0, size=12.0, exchange="Q", condition="6"),
        _make_event("AAPL", "2024-01-02T21:00:20Z", price=103.0, size=11.0, exchange="Q", condition="M"),
        _make_event("AAPL", "2024-01-02T14:30:10Z", price=999.0, size=99.0, exchange="N", condition="Q"),
    ]
    normalized = auctions.normalize_primary_auction_daily(payload, {"AAPL": "Q"})
    assert len(normalized) == 1
    row = normalized.iloc[0]
    assert row["open_auction"] == 101.0
    assert row["close_auction"] == 103.0
    assert row["open_auction_condition"] == "Q"
    assert row["close_auction_condition"] == "M"
    assert row["open_auction_exchange"] == "Q"
    assert row["close_auction_exchange"] == "Q"


def test_extract_events_from_live_grouped_single_payload_shape():
    events = auctions._extract_events_from_payload(LIVE_SINGLE_PAYLOAD, symbol_hint="AAPL")
    assert len(events) == 4
    assert {event["side"] for event in events} == {"open", "close"}
    assert {event["symbol"] for event in events} == {"AAPL"}
    normalized = auctions.normalize_primary_auction_daily(events, {"AAPL": "Q"})
    row = normalized.iloc[0]
    assert row["open_auction"] == 100.0
    assert row["close_auction"] == 101.03


def test_extract_events_from_live_grouped_multi_payload_shape():
    events = auctions._extract_events_from_payload(LIVE_MULTI_PAYLOAD)
    assert len(events) == 8
    assert {event["symbol"] for event in events} == {"AAPL", "MSFT"}
    grouped = pd.DataFrame(events).groupby(["symbol", "side"]).size().to_dict()
    assert grouped[("AAPL", "open")] == 2
    assert grouped[("MSFT", "close")] == 2


def test_normalize_primary_auction_daily_allow_unmapped_primary_sets_flags():
    payload = [
        _make_event("XYZ", "2024-01-02T14:30:00Z", price=50.0, size=5.0, exchange="A", condition="Q"),
        _make_event("XYZ", "2024-01-02T21:00:00Z", price=51.0, size=7.0, exchange="A", condition="M"),
    ]
    normalized = auctions.normalize_primary_auction_daily(payload, {"XYZ": None}, allow_unmapped_primary=True)
    row = normalized.iloc[0]
    assert row["open_auction"] == 50.0
    assert row["close_auction"] == 51.0
    assert "missing_primary_exchange" in str(row["open_auction_flags"])
    assert "primary_exchange_inferred" in str(row["close_auction_flags"])


def test_normalize_primary_auction_daily_excludes_invalid_values_and_flags():
    payload = [
        _make_event("AAPL", "2024-01-02T14:30:00Z", price=-1.0, size=5.0, exchange="Q", condition="Q"),
        _make_event("AAPL", "2024-01-02T14:30:10Z", price=100.0, size=6.0, exchange="Q", condition="O"),
    ]
    normalized = auctions.normalize_primary_auction_daily(payload, {"AAPL": "Q"})
    row = normalized.iloc[0]
    assert row["open_auction"] == 100.0
    assert "invalid_event_values" in str(row["open_auction_flags"])


def test_build_adjustment_ratio_and_apply_adjustment():
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "AAPL"), (pd.Timestamp("2024-01-03"), "AAPL")],
        names=["time", "symbol"],
    )
    auction_df = pd.DataFrame(
        {
            "open_auction": [100.0, 110.0],
            "close_auction": [101.0, 111.0],
        },
        index=index,
    )
    ratio = auctions.build_adjustment_ratio(
        pd.Series([200.0, 220.0], index=index),
        pd.Series([100.0, 0.0], index=index),
    )
    adjusted = auctions.apply_auction_adjustment(auction_df, ratio, disabled_index=pd.Index([index[1]]))
    assert adjusted.loc[index[0], "open_auction"] == 200.0
    assert pd.isna(adjusted.loc[index[1], "open_auction"])
    assert bool(adjusted.loc[index[1], "missing_adjustment_ratio"]) is True


def test_join_auction_daily_is_left_join_and_swap_only():
    base = pd.DataFrame(
        {"open": [10.0], "close": [12.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2024-01-02")], name="time"),
    )
    auction = pd.DataFrame(
        {
            "open_auction": [11.0, 99.0],
            "close_auction": [13.0, 199.0],
            "symbol": ["AAPL", "AAPL"],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")], name="time"),
    )
    joined = auctions.join_auction_daily(base, auction, swap_enabled=True)
    assert list(joined.index) == [pd.Timestamp("2024-01-02")]
    assert joined.loc[pd.Timestamp("2024-01-02"), "open"] == 11.0
    assert joined.loc[pd.Timestamp("2024-01-02"), "close"] == 13.0


def test_join_auction_daily_strict_is_side_aware():
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "AAPL")],
        names=["time", "symbol"],
    )
    base = pd.DataFrame({"open": [10.0], "close": [12.0]}, index=index)
    auction = pd.DataFrame({"open_auction": [11.0]}, index=index)
    out = auctions.join_auction_daily(
        base,
        auction,
        requested_columns=["open_auction"],
        strict=True,
    )
    assert out.loc[index[0], "open_auction"] == 11.0
    with pytest.raises(ValueError, match="close_auction"):
        auctions.join_auction_daily(
            base,
            auction,
            requested_columns=["close_auction"],
            strict=True,
        )


def test_download_auction_events_multi_falls_back_to_single(monkeypatch):
    connector = MagicMock()
    connector.api_key = "key"
    connector._secret_key = "secret"

    class _Response:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code
            self.headers = {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"status={self.status_code}")

        def json(self):
            return self._payload

    calls = []

    def _fake_get(self, url, headers=None, params=None, timeout=None):
        calls.append((url, dict(params or {})))
        if url.endswith("/v2/stocks/auctions"):
            raise requests.HTTPError("schema mismatch")
        symbol = url.split("/")[-2]
        return _Response({"auctions": [_make_event(symbol, "2024-01-02T14:30:00Z", price=100.0, size=10.0, exchange="Q", condition="Q")]})

    monkeypatch.setattr(requests.Session, "get", _fake_get)
    events, processed = auctions.download_auction_events_multi(connector, ["AAPL", "MSFT"], "2024-01-02", "2024-01-02", batch_size=10, chunk_days=30)
    assert set(processed) == {"AAPL", "MSFT"}
    assert set(events["symbol"]) == {"AAPL", "MSFT"}
    assert any(url.endswith("/v2/stocks/auctions") for url, _ in calls)
    assert any(url.endswith("/v2/stocks/AAPL/auctions") for url, _ in calls)


def test_compute_final_auction_coverage_date_keeps_same_day_provisional():
    now_et = pd.Timestamp("2024-01-02 15:00:00", tz="America/New_York")
    assert auctions.compute_final_auction_coverage_date("2024-01-02", now_et=now_et) == pd.Timestamp("2024-01-01")
    final_now = pd.Timestamp("2024-01-02 16:20:00", tz="America/New_York")
    assert auctions.compute_final_auction_coverage_date("2024-01-02", now_et=final_now) == pd.Timestamp("2024-01-02")
