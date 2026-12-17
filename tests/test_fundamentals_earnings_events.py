"""Earnings events with announcement timing (parsed from cached raw payloads)."""
import gzip
import json

import pandas as pd

import photondata
from photondata._fundamentals import api
from photondata._fundamentals.fields import parse_eodhd_earnings_events, parse_eodhd_payload
from photondata._fundamentals.store import FundamentalsStore

PAYLOAD = {"Earnings": {"History": {
    "2025-12-31": {"reportDate": "2026-01-29", "date": "2025-12-31",
                   "beforeAfterMarket": "AfterMarket", "epsActual": 2.84, "epsEstimate": 2.67},
    "2025-09-30": {"reportDate": "2025-10-30", "date": "2025-09-30",
                   "beforeAfterMarket": "BeforeMarket", "epsActual": 1.5, "epsEstimate": None},
    "2025-06-30": {"reportDate": "2025-07-31", "date": "2025-06-30",
                   "beforeAfterMarket": None, "epsActual": None, "epsEstimate": 1.4},
    "2025-03-31": {"reportDate": None, "date": "2025-03-31", "epsActual": 1.1},
    "bad": "not a dict",
}}}


def test_parse_timing_and_values():
    df = parse_eodhd_earnings_events(PAYLOAD, symbol="AAPL")
    assert list(df.columns) == ["symbol", "period_end", "report_date", "timing",
                                "eps_actual", "eps_estimate"]
    assert len(df) == 3  # row without reportDate and non-dict row dropped
    assert list(df["report_date"]) == [pd.Timestamp("2025-07-31"), pd.Timestamp("2025-10-30"),
                                       pd.Timestamp("2026-01-29")]
    assert pd.isna(df["timing"].iloc[0])
    assert list(df["timing"].iloc[1:]) == ["before_open", "after_close"]
    assert df["eps_actual"].isna().tolist() == [True, False, False]


def test_parse_missing_sections():
    for payload in ({}, {"Earnings": None}, {"Earnings": {"History": []}}, None):
        df = parse_eodhd_earnings_events(payload, symbol="X")
        assert df.empty and "timing" in df.columns


def test_existing_statements_parser_unchanged():
    df = parse_eodhd_payload(PAYLOAD, symbol="AAPL")
    assert set(df["field"]) == {"eps_actual"}
    assert "timing" not in df.columns


def test_api_reads_cached_raw(tmp_path):
    store = FundamentalsStore(tmp_path, source="eodhd")
    raw = store._raw_path("AAPL")
    raw.parent.mkdir(parents=True)
    with gzip.open(raw, "wt", encoding="utf-8") as f:
        json.dump(PAYLOAD, f)

    class FD:
        path = tmp_path

    out = api.earnings_events(FD(), ["AAPL", "MSFT"])
    assert len(out) == 3 and set(out["symbol"]) == {"AAPL"}


def test_public_function_and_instance_method(tmp_path):
    assert callable(photondata.earnings_events)
    store = FundamentalsStore(tmp_path, source="eodhd")
    raw = store._raw_path("AAPL")
    raw.parent.mkdir(parents=True)
    with gzip.open(raw, "wt", encoding="utf-8") as f:
        json.dump(PAYLOAD, f)
    db = photondata.open(str(tmp_path))
    out = db.earnings_events(["AAPL"])
    assert len(out) == 3 and pd.isna(out["timing"].iloc[0])
    assert list(out["timing"].iloc[1:]) == ["before_open", "after_close"]
