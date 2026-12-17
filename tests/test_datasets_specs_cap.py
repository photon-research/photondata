"""Catalog rows added in P2b: specs (exchangeInfo change log), market_cap_1d (CMC), the metrics_1h view,
and the funding read-time fields mark and rate_x_mark. Offline: exchangeInfo and CMC are mocked."""
import threading
import time
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from photondata import datasets as ds
from photondata.connectors import binance_ban
from photondata.connectors import binance_vision as bvmod
from photondata.connectors.binance_vision import BinanceVisionConnector
from photondata.coverage import dataset_coverage
from tests.test_datasets import _funding_zip, _kline_zip, _metrics_zip

_REAL_FETCH = BinanceVisionConnector._fetch_um_exchange_info   # conftest stubs it for every test
FAR = 4133404800000   # 2100-12-25, Binance's placeholder delivery for perpetuals


def _contract(symbol, tick="0.1", step="0.001", status="TRADING", delivery=FAR, ctype="PERPETUAL"):
    return {
        "symbol": symbol, "status": status, "contractType": ctype,
        "onboardDate": 1569398400000, "deliveryDate": delivery,
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": tick, "minPrice": "1", "maxPrice": "1000000"},
            {"filterType": "LOT_SIZE", "stepSize": step, "minQty": step, "maxQty": "1000"},
            {"filterType": "MARKET_LOT_SIZE", "stepSize": step, "minQty": step, "maxQty": "120"},
            {"filterType": "MIN_NOTIONAL", "notional": "100"},
        ],
    }


SERVER_TIME = 1577836800000   # 2020-01-01: the payload's serverTime must not stamp the snapshot


def _info(receipt, *contracts):
    """A payload plus the UTC time its response is received (the fixture sets the clock to it)."""
    return {"serverTime": SERVER_TIME, "symbols": list(contracts), "_receipt": pd.Timestamp(receipt)}


@pytest.fixture
def exchange_info(monkeypatch):
    """Serve exchangeInfo payloads in turn (fresh requests only); counts calls; the clock reads the receipt."""
    calls, payloads, clock = [], [], [pd.Timestamp("2026-11-25 12:00")]

    def fetch(self, fresh=False):
        assert fresh, "specs must not use the cached exchangeInfo"
        calls.append(1)
        item = payloads.pop(0)
        if isinstance(item, Exception):
            raise item
        item = dict(item)
        clock[0] = item.pop("_receipt")
        return item

    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info", fetch)
    monkeypatch.setattr(ds, "_now", lambda: clock[0])
    return payloads, calls


def _specs(root, symbol):
    return pd.read_parquet(ds._path(root, "specs", symbol))


# ── specs ────────────────────────────────────────────────────────────

def test_specs_snapshot_fields_and_far_future_delivery(tmp_path, exchange_info):
    payloads, calls = exchange_info
    payloads.append(_info("2026-11-25 00:10", _contract("BTCUSDT")))
    res = ds.update_dataset(tmp_path, "specs")
    assert res["success"] == 1 and res["written"] == 1 and calls == [1]
    out = ds.get_dataset(tmp_path, "specs")
    rec = out.iloc[0]
    assert rec["time_end"] == pd.Timestamp("2026-11-25 00:10") and rec["available_at"] == rec["time_end"]
    assert (rec["tick_size"], rec["lot_step"], rec["min_qty"], rec["max_qty"]) == (0.1, 0.001, 0.001, 1000.0)
    assert (rec["market_lot_step"], rec["market_min_qty"], rec["market_max_qty"]) == (0.001, 0.001, 120.0)
    assert rec["min_notional"] == 100.0 and rec["onboard_date"] == 1569398400.0
    assert pd.isna(rec["delivery_date"])                       # far-future placeholder
    assert (rec["contract_type"], rec["status"], rec["seed"]) == ("PERPETUAL", "TRADING", 0)


def test_specs_change_log_writes_only_changes(tmp_path, exchange_info):
    payloads, calls = exchange_info
    payloads += [_info("2026-11-23 00:10", _contract("BTCUSDT"), _contract("ETHUSDT", tick="0.01")),
                 _info("2026-11-24 00:10", _contract("BTCUSDT"), _contract("ETHUSDT", tick="0.01")),
                 _info("2026-11-25 00:10", _contract("BTCUSDT"), _contract("ETHUSDT", tick="0.05"))]
    assert ds.update_dataset(tmp_path, "specs")["written"] == 2
    folder = ds._folder(tmp_path, "specs")
    mtimes = {p.name: p.stat().st_mtime_ns for p in folder.glob("*.parquet")}
    res = ds.update_dataset(tmp_path, "specs")                 # unchanged snapshot
    assert res["written"] == 0 and res["success"] == 2
    assert {p.name: p.stat().st_mtime_ns for p in folder.glob("*.parquet")} == mtimes
    res = ds.update_dataset(tmp_path, "specs")                 # one field of one symbol changed
    assert res["written"] == 1 and calls == [1, 1, 1]
    assert len(_specs(tmp_path, "BTCUSDT")) == 1
    eth = _specs(tmp_path, "ETHUSDT")
    assert eth["tick_size"].tolist() == [0.01, 0.05]
    assert eth["time"].tolist() == [pd.Timestamp("2026-11-23 00:10"), pd.Timestamp("2026-11-25 00:10")]
    state = ds._read_state(tmp_path, "specs")
    assert state["BTCUSDT"]["end"] == "2026-11-23 00:10:00" and state["ETHUSDT"]["end"] == "2026-11-25 00:10:00"


def test_specs_failure_writes_nothing_and_makes_one_call(tmp_path, exchange_info):
    payloads, calls = exchange_info
    payloads.append(ConnectionError("HTTP 503"))
    res = ds.update_dataset(tmp_path, "specs")
    assert res["failed"] == 1 and "503" in res["error"] and res["written"] == 0
    assert calls == [1] and not ds._folder(tmp_path, "specs").exists()


def test_specs_ban_writes_nothing_and_no_second_call(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXBT4_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(bvmod, "_UM_INFO_CACHE", None)
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info", _REAL_FETCH)
    resp = MagicMock(status_code=418, text="IP banned until 4102444800000", headers={})
    get = MagicMock(return_value=resp)
    with patch("requests.Session.get", get):
        first = ds.update_dataset(tmp_path, "specs")      # the call answers 418: ban recorded
        second = ds.update_dataset(tmp_path, "specs")     # the ban file stops the request
    assert get.call_count == 1
    assert first["failed"] == 1 and "418" in first["error"]
    assert second["failed"] == 1 and "banned until" in second["error"]
    assert binance_ban.banned_until() is not None
    assert not ds._folder(tmp_path, "specs").exists()


def test_specs_never_uses_the_cached_response(tmp_path, monkeypatch):
    # Review 1: a cached exchangeInfo during a ban must not be written; without a ban a fresh request is made.
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info", _REAL_FETCH)
    monkeypatch.setattr(bvmod, "_UM_INFO_CACHE", (time.monotonic(), _info("2026-11-24", _contract("BTCUSDT"))))
    binance_ban.record_ban(pd.Timestamp("2100-01-01", tz="UTC").to_pydatetime())
    get = MagicMock()
    with patch("requests.Session.get", get):
        res = ds.update_dataset(tmp_path, "specs")
    assert res["failed"] == 1 and "banned" in res["error"] and get.call_count == 0
    assert not ds._folder(tmp_path, "specs").exists()
    binance_ban.ban_file().unlink()
    resp = MagicMock(status_code=200, headers={})
    resp.json.return_value = {"serverTime": SERVER_TIME, "symbols": [_contract("ETHUSDT")]}
    monkeypatch.setattr(ds, "_now", lambda: pd.Timestamp("2026-11-25 00:10:05"))
    with patch("requests.Session.get", MagicMock(return_value=resp)) as get:
        res = ds.update_dataset(tmp_path, "specs")
    assert get.call_count == 1 and res["written"] == 1 and ds.stored_symbols(tmp_path, "specs") == ["ETHUSDT"]
    assert _specs(tmp_path, "ETHUSDT")["time"].tolist() == [pd.Timestamp("2026-11-25 00:10:05")]   # receipt


def test_concurrent_specs_runs_write_one_change(tmp_path, monkeypatch):
    # Review 5: two runs with the same new values; the second waits for the first and then sees no change.
    payload = {"serverTime": SERVER_TIME, "symbols": [_contract("BTCUSDT", tick="0.2")]}
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info", lambda self, fresh=False: payload)
    ds._merge(tmp_path, ds.get_row("specs"), "BTCUSDT", ds._normalize(
        ds.specs_from_exchange_info({"symbols": [_contract("BTCUSDT")]}, "2026-11-24").drop(columns="symbol"),
        ds.get_row("specs")), None)
    stamps = iter([pd.Timestamp("2026-11-25 00:10"), pd.Timestamp("2026-11-25 00:11")])
    monkeypatch.setattr(ds, "_now", lambda: next(stamps))
    inside, release = threading.Event(), threading.Event()
    plain_merge = ds._merge

    def slow_merge(*args, **kwargs):
        if threading.current_thread().name == "A" and not inside.is_set():
            inside.set()
            release.wait(10)
        return plain_merge(*args, **kwargs)

    monkeypatch.setattr(ds, "_merge", slow_merge)
    a = threading.Thread(target=ds.update_dataset, args=(tmp_path, "specs"), name="A")
    a.start()
    assert inside.wait(10)
    b = threading.Thread(target=ds.update_dataset, args=(tmp_path, "specs"), name="B")
    b.start()
    b.join(0.5)
    release.set()
    a.join(10)
    b.join(10)
    assert _specs(tmp_path, "BTCUSDT")["tick_size"].tolist() == [0.1, 0.2]


def test_unchanged_specs_run_never_overwrites_newer_state(tmp_path, exchange_info, monkeypatch):
    # Fix check: while an unchanged run is still going, another run records a newer BTC entry; the
    # unchanged run must not write back its older copy, and must not move last_updated backwards.
    payloads, _ = exchange_info
    payloads += [_info("2026-11-24 00:10", _contract("BTCUSDT"), _contract("ETHUSDT")),
                 _info("2026-11-25 00:10", _contract("BTCUSDT"), _contract("ETHUSDT"))]
    ds.update_dataset(tmp_path, "specs")
    newer = {"start": "2026-11-24 00:10:00", "end": "2026-11-26 00:10:00", "last_updated": "2026-11-26"}
    plain_same, compared = ds._same_values, []

    def same(row, a, b):   # BTC is compared first, ETH second: the other run lands in between
        compared.append(1)
        if len(compared) == 2:
            ds._write_state_entry(tmp_path, "specs", "BTCUSDT", newer)
        return plain_same(row, a, b)

    monkeypatch.setattr(ds, "_same_values", same)
    assert ds.update_dataset(tmp_path, "specs")["written"] == 0
    state = ds._read_state(tmp_path, "specs")
    assert state["BTCUSDT"] == newer
    assert state["ETHUSDT"]["last_updated"] == "2026-11-25" and state["ETHUSDT"]["end"] == "2026-11-24 00:10:00"


def test_seed_specs_stamps_listing_date(tmp_path, exchange_info):
    csv = tmp_path / "specs.csv"
    csv.write_text("Date,Symbol,binance_tick_size,binance_lot_step,binance_min_qty,binance_max_qty,"
                   "binance_market_lot_step,binance_market_min_qty,binance_market_max_qty,binance_min_notional\n"
                   "2019-09-25,BTCUSDT,0.1,0.001,0.001,1000,0.001,0.001,120,100\n"
                   "2025-09-17,0GUSDT,0.0001,1,1,4000000,1,1,400000,5\n")
    root = tmp_path / "store"
    assert ds.seed_specs(root, csv) == {"symbols": 2, "written": 2}
    seed = _specs(root, "0GUSDT").iloc[0]
    assert seed["time"] == pd.Timestamp("2025-09-17") and seed["available_at"] == pd.Timestamp("2025-09-17")
    assert seed["seed"] == 1 and seed["tick_size"] == 0.0001 and seed["max_qty"] == 4e6
    assert pd.isna(seed["onboard_date"]) and pd.isna(seed["delivery_date"]) and seed["status"] is None
    assert "last_updated" not in ds._read_state(root, "specs")["0GUSDT"]   # a seed is not a snapshot check
    assert ds.seed_specs(root, csv)["written"] == 0                      # idempotent
    payloads, _ = exchange_info
    payloads.append(_info("2026-11-25 00:10", _contract("BTCUSDT")))     # same filters, adds dates and text
    assert ds.update_dataset(root, "specs")["written"] == 1
    btc = _specs(root, "BTCUSDT")
    assert btc["seed"].tolist() == [1, 0] and btc["time"].iloc[0] == pd.Timestamp("2019-09-25")


def test_deliveries_from_specs(tmp_path, exchange_info):
    payloads, _ = exchange_info
    settled = int(pd.Timestamp("2024-12-09 09:00").value // 10**6)
    quarter = int(pd.Timestamp("2026-12-25 08:00").value // 10**6)
    later = int(pd.Timestamp("2026-12-01 08:00").value // 10**6)
    payloads.append(_info("2026-11-25 00:10", _contract("BTCUSDT"),
                          _contract("ORBSUSDT", status="SETTLING", delivery=settled),
                          _contract("XUSDT", status="PENDING_TRADING", delivery=later),
                          _contract("BTCUSDT_261225", delivery=quarter, ctype="CURRENT_QUARTER")))
    ds.update_dataset(tmp_path, "specs")
    # Review 6: a non-TRADING contract whose delivery is still ahead is not a verified end yet.
    assert ds.deliveries_from_specs(tmp_path) == {"ORBSUSDT": pd.Timestamp("2024-12-09 09:00")}
    assert ds.deliveries_from_specs(tmp_path, now="2026-12-02")["XUSDT"] == pd.Timestamp("2026-12-01 08:00")


# ── market cap ───────────────────────────────────────────────────────

def _seed_cap(tmp_path, root):
    csv = tmp_path / "cap.csv"
    csv.write_text("date,symbol,market_cap\n"
                   "2026-11-20,BTCUSDT,1.8e12\n2026-11-21,BTCUSDT,1.9e12\n"
                   "2026-11-21,0GUSDT,65275327.04\n2026-11-20,0GUSDT,0\n2026-11-19,0GUSDT,\n")
    return ds.seed_market_cap(root, csv)


def test_seed_market_cap_time_end_and_available_at(tmp_path):
    root = tmp_path / "store"
    assert _seed_cap(tmp_path, root) == {"symbols": 2, "rows": 3, "written": 2, "dropped_invalid": 2,
                                         "dropped_duplicates": 0, "dropped_carried": 0}
    out = ds.get_dataset(root, "market_cap_1d", symbols=["BTCUSDT"])
    assert out["time_end"].tolist() == [pd.Timestamp("2026-11-21"), pd.Timestamp("2026-11-22")]
    assert out["available_at"].tolist() == [pd.Timestamp("2026-11-21 01:00"), pd.Timestamp("2026-11-22 01:00")]
    assert out["market_cap"].tolist() == [1.8e12, 1.9e12]
    assert ds.get_dataset(root, "market_cap_1d", symbols=["0GUSDT"])["market_cap"].tolist() == [65275327.04]
    cov = dataset_coverage(root).set_index("dataset").loc["market_cap_1d"]
    assert cov["rows"] == 3 and cov["last"] == "2026-11-22 00:00:00"


def test_seed_market_cap_drops_carried_copies(tmp_path):
    # Review 2: a weekly value repeated on the following days is a carried copy, not an observation.
    csv = tmp_path / "cap.csv"
    csv.write_text("date,symbol,market_cap\n2025-09-20,BTCUSDT,1.0e12\n2025-09-21,BTCUSDT,2.0e12\n"
                   "2025-09-22,BTCUSDT,2.0e12\n2025-09-23,BTCUSDT,2.0e12\n2025-09-23,BTCUSDT,2.0e12\n"
                   "2025-09-24,BTCUSDT,2.1e12\n2025-09-26,BTCUSDT,2.1e12\n")
    res = ds.seed_market_cap(tmp_path, csv)
    assert res["dropped_carried"] == 2 and res["dropped_duplicates"] == 1 and res["rows"] == 4
    out = ds.get_dataset(tmp_path, "market_cap_1d")
    assert out["time_end"].dt.strftime("%m-%d").tolist() == ["09-21", "09-22", "09-25", "09-27"]   # date + 1
    assert ds.get_row("market_cap_1d").max_age == "8d"




# ── metrics_1h view ──────────────────────────────────────────────────

def _store(root, name, content):
    row = ds.get_row(name)
    frame = ds.parse_file(row, content)
    ds._merge(root, row, "BTCUSDT", frame, None)


def test_metrics_1h_keeps_whole_hours_and_missing_stays_missing(tmp_path, monkeypatch):
    _store(tmp_path, "metrics_5m", _metrics_zip("2024-01-01", skip=("2024-01-01 11:00:00",)))
    out = ds.get_dataset(tmp_path, "metrics_1h", start="2024-01-01 09:00", end="2024-01-01 13:00")
    assert out["time_end"].dt.strftime("%H:%M").tolist() == ["09:00", "10:00", "12:00", "13:00"]
    assert len(ds.get_dataset(tmp_path, "metrics_1h")) == 23
    assert ds.stored_symbols(tmp_path, "metrics_1h") == ["BTCUSDT"]
    assert not ds._folder(tmp_path, "metrics_1h").exists()                 # no copy on disk
    monkeypatch.setattr(ds, "_connector", MagicMock(side_effect=AssertionError("network")))
    res = ds.update_dataset(tmp_path, "metrics_1h")
    assert res["view_of"] == "metrics_5m" and "view" in res["message"] and res["written"] == 0
    cov = dataset_coverage(tmp_path).set_index("dataset")
    assert cov.loc["metrics_1h", "rows"] == 23 and cov.loc["metrics_5m", "rows"] == 287


# ── funding derived fields ───────────────────────────────────────────

def test_funding_mark_and_rate_x_mark(tmp_path):
    _store(tmp_path, "funding", _funding_zip("2024-01"))
    # mark_1h opens 2024-01-01 00:00 .. 2024-01-01 06:00 and 08:00 .. 23:00: the interval opening 07:00 is missing.
    _store(tmp_path, "mark_1h", _kline_zip("2024-01-01 00:00", "2024-01-01 06:00"))
    _store(tmp_path, "mark_1h", _kline_zip("2024-01-01 08:00", "2024-01-01 23:00", price=200.0))
    out = ds.get_dataset(tmp_path, "funding", start="2024-01-01", end="2024-01-02 00:00",
                         fields=["rate", "mark", "rate_x_mark"])
    assert list(out.columns) == ["time_end", "available_at", "symbol", "rate", "mark", "rate_x_mark"]
    by = out.set_index(out["time_end"].dt.strftime("%m-%d %H"))
    # mark is the open of the interval starting at the settlement (fixture opens are close - 0.005)
    assert by.loc["01-01 00", "mark"] == pytest.approx(100.0 - 0.005)       # the interval opening 00:00
    assert by.loc["01-01 08", "mark"] == pytest.approx(200.0 - 0.005)       # opening 08:00, though 07:00 is missing
    assert by.loc["01-01 16", "mark"] == pytest.approx(200.0 + 8 * 0.01 - 0.005)   # the 9th bar from 08:00
    assert by.loc["01-01 16", "rate_x_mark"] == pytest.approx(0.0001 * (200.0 + 8 * 0.01 - 0.005))
    assert pd.isna(by.loc["01-02 00", "mark"])                 # no interval opens at 2024-01-02 00:00
    only = ds.get_dataset(tmp_path, "funding", fields=["rate_x_mark"])
    assert list(only.columns) == ["time_end", "available_at", "symbol", "rate_x_mark"] and len(only) == 93
    assert only["rate_x_mark"].notna().sum() == 3
    assert not ds._folder(tmp_path, "funding").joinpath("state.json").exists()
    assert "mark" not in pd.read_parquet(ds._path(tmp_path, "funding", "BTCUSDT")).columns   # nothing stored


def test_coverage_lines_for_new_rows(tmp_path, exchange_info):
    payloads, _ = exchange_info
    payloads.append(_info(pd.Timestamp.now(tz="UTC").tz_localize(None).floor("min"), _contract("BTCUSDT")))
    ds.update_dataset(tmp_path, "specs")
    _seed_cap(tmp_path, tmp_path)
    cov = dataset_coverage(tmp_path).set_index("dataset")
    assert cov.loc["specs", "freshness"] == "today" and cov.loc["specs", "lag_days"] == 0
    assert cov.loc["market_cap_1d", "symbols"] == 2
