"""Catalog datasets (flexdata/datasets.py): layouts, Binance Vision discovery and download, storage,
state, delisting cut, reads and coverage. Offline: a fake Binance Vision serves S3 listings and zips."""
import io
import json
import zipfile
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from photondata import datasets as ds
from photondata.connectors.binance_vision import _BASE_URL, _S3_URL, BinanceVisionConnector
from photondata.core import FlexData


# ── fixture builders ─────────────────────────────────────────────────

def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def _kline_zip(first, last, *, unit="ms", header=True, price=100.0, skip_days=()) -> bytes:
    """1h kline layout rows with open times from first to last (inclusive), without ``skip_days``."""
    times = pd.date_range(first, last, freq="1h")
    times = times[~times.normalize().isin(pd.to_datetime(list(skip_days)))]
    scale = 10**6 if unit == "ms" else 10**3
    opens = times.as_unit("ns").asi8 // scale
    n = len(times)
    close = price + np.arange(n) * 0.01
    frame = pd.DataFrame({
        "open_time": opens, "open": close - 0.005, "high": close + 0.02, "low": close - 0.02, "close": close,
        "volume": 0, "close_time": opens + 3_599_999 * (1 if unit == "ms" else 1000), "quote_volume": 0,
        "count": 3600, "taker_buy_volume": 0, "taker_buy_quote_volume": 0, "ignore": 0,
    })
    return _zip("x.csv", frame.to_csv(index=False, header=header))


def _metrics_zip(day: str, symbol="BTCUSDT", skip=()) -> bytes:
    times = [t for t in pd.date_range(day, periods=288, freq="5min") if str(t) not in skip]
    frame = pd.DataFrame({
        "create_time": [t.strftime("%Y-%m-%d %H:%M:%S") for t in times], "symbol": symbol,
        "sum_open_interest": 1000.0, "sum_open_interest_value": 5e7,
        "count_toptrader_long_short_ratio": 1.1, "sum_toptrader_long_short_ratio": 1.2,
        "count_long_short_ratio": 1.3, "sum_taker_long_short_vol_ratio": 0.9,
    })
    return _zip("m.csv", frame.to_csv(index=False))


def _funding_zip(month: str, jitter_ms=(3, 1, 5), skip_days=()) -> bytes:
    start = pd.Timestamp(f"{month}-01")
    times = pd.date_range(start, start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=16), freq="8h")
    times = times[~times.normalize().isin(pd.to_datetime(list(skip_days)))]
    ms = times.as_unit("ns").asi8 // 10**6 + np.resize(np.array(jitter_ms), len(times))
    frame = pd.DataFrame({"calc_time": ms, "funding_interval_hours": 8, "last_funding_rate": 0.0001})
    return _zip("f.csv", frame.to_csv(index=False))


class FakeBV:
    """Keys like data/futures/um/monthly/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.fail: set[str] = set()       # keys answering a server error
        self.gone: set[str] = set()       # listed keys answering 404
        self.requests: list[str] = []

    def add(self, row, symbol, freq, label, content):
        key = (BinanceVisionConnector._dataset_prefix(row.bv_type, freq, symbol, row.interval)
               + f"{symbol}-{row.interval or row.bv_type}-{label}.zip")
        self.files[key] = content
        self.files[key + ".CHECKSUM"] = b"x"
        return key

    def file_requests(self):
        return [u for u in self.requests if not u.startswith(_S3_URL)]

    def get(self, url, retries=3):
        self.requests.append(url)
        if url.startswith(_S3_URL):
            q = parse_qs(urlparse(url).query)
            prefix, after = q["prefix"][0], q.get("start-after", [""])[0]
            keys = sorted(k for k in self.files if k.startswith(prefix) and k > after)
            parts = [f"<Prefix>{prefix}</Prefix>", "<IsTruncated>false</IsTruncated>"]
            if q.get("delimiter"):
                subs = sorted({prefix + k[len(prefix):].split("/")[0] + "/" for k in keys if "/" in k[len(prefix):]})
                parts += [f"<CommonPrefixes><Prefix>{s}</Prefix></CommonPrefixes>" for s in subs]
            else:
                parts += [f"<Contents><Key>{k}</Key></Contents>" for k in keys]
            body = "".join(parts)
            return f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{body}</ListBucketResult>'.encode()
        key = "data/" + url[len(_BASE_URL) + 1:]
        if key in self.fail:
            raise ConnectionError(f"HTTP 503 for {url}")
        if key in self.gone or key not in self.files:
            raise FileNotFoundError(url)
        return self.files[key]


@pytest.fixture
def bv():
    fake = FakeBV()
    with patch.object(BinanceVisionConnector, "_get", side_effect=fake.get):
        yield fake


MARK = ds.get_row("mark_1h")
METRICS = ds.get_row("metrics_5m")
FUNDING = ds.get_row("funding")


def _add_mark_month(bv, sym, month, **kw):
    start = pd.Timestamp(f"{month}-01")
    bv.add(MARK, sym, "monthly", month, _kline_zip(start, start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23), **kw))


def _add_mark_day(bv, sym, day, **kw):
    bv.add(MARK, sym, "daily", day, _kline_zip(pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(hours=23), **kw))


def _state(root, name):
    return json.loads((ds._folder(root, name) / "state.json").read_text())


# ── layouts ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("unit,header", [("ms", True), ("us", True), ("ms", False)])
def test_kline_layout_time_end_is_open_plus_interval(unit, header):
    frame = ds.parse_file(MARK, _kline_zip("2024-01-01 00:00", "2024-01-01 02:00", unit=unit, header=header))
    assert frame["time"].tolist() == [pd.Timestamp("2024-01-01 01:00"), pd.Timestamp("2024-01-01 02:00"),
                                      pd.Timestamp("2024-01-01 03:00")]
    assert (frame["available_at"] == frame["time"]).all()
    assert list(frame.columns) == ["time", "available_at", "open", "high", "low", "close"]
    assert frame["close"].iloc[0] == 100.0 and frame["time"].dtype == "datetime64[ns]"


def test_metrics_layout_time_end_is_create_time():
    frame = ds.parse_file(METRICS, _metrics_zip("2024-01-01"))
    assert frame["time"].iloc[0] == pd.Timestamp("2024-01-01 00:00") and len(frame) == 288
    assert list(frame.columns) == ["time", "available_at", "oi", "oi_value", "top_account_ratio",
                                   "top_position_ratio", "account_ratio", "taker_ratio"]
    assert frame[["oi", "top_account_ratio", "top_position_ratio", "account_ratio", "taker_ratio"]].iloc[0].tolist() \
        == [1000.0, 1.1, 1.2, 1.3, 0.9]


def test_funding_calc_time_floors_to_second_and_keeps_raw():
    frame = ds.parse_file(FUNDING, _funding_zip("2024-01"))
    assert frame["time"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert frame["time_raw"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00.003")
    assert frame["time"].iloc[1] == pd.Timestamp("2024-01-01 08:00:00")
    assert frame["rate"].iloc[0] == 0.0001 and frame["interval_hours"].iloc[0] == 8.0
    assert len(frame) == 93


# ── update ───────────────────────────────────────────────────────────

def test_monthly_first_then_daily_and_monthly_404_falls_back_to_daily(tmp_path, bv):
    _add_mark_month(bv, "BTCUSDT", "2024-01")
    gone = bv.add(MARK, "BTCUSDT", "monthly", "2024-02", b"")   # listed, answers 404
    bv.gone.add(gone)
    for day in pd.date_range("2024-02-01", "2024-03-03"):
        _add_mark_day(bv, "BTCUSDT", str(day.date()))
    res = ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-03-03")
    assert res["success"] == 1 and res["missing_chunks"] == 0
    out = ds.get_dataset(tmp_path, "mark_1h")
    assert len(out) == (31 + 29 + 3) * 24
    assert out["time_end"].min() == pd.Timestamp("2024-01-01 01:00")
    assert out["time_end"].max() == pd.Timestamp("2024-03-04 00:00")
    files = bv.file_requests()
    assert any("monthly" in u and "2024-01.zip" in u for u in files)
    assert any("daily" in u and "2024-02-10.zip" in u for u in files)
    assert not any("daily" in u and "2024-01-" in u for u in files)
    entry = _state(tmp_path, "mark_1h")["BTCUSDT"]
    assert entry["start"] == "2024-01-01 01:00:00" and entry["end"] == "2024-03-04 00:00:00"
    assert entry["missing_chunks"] == [] and entry["cut"] == "unverified"


def test_daily_only_listing_discovers_symbols_and_records_holes(tmp_path, bv):
    for day in ("2024-01-01", "2024-01-02", "2024-01-04"):   # 01-03 is a hole inside the listed range
        bv.add(METRICS, "BTCUSDT", "daily", day, _metrics_zip(day))
    bv.add(METRICS, "ETHUSDT", "daily", "2024-01-04", _metrics_zip("2024-01-04", "ETHUSDT"))
    res = ds.update_dataset(tmp_path, "metrics_5m", start="2024-01-01", end="2024-01-05")
    assert res["success"] == 2
    assert ds.stored_symbols(tmp_path, "metrics_5m") == ["BTCUSDT", "ETHUSDT"]
    state = _state(tmp_path, "metrics_5m")
    assert state["BTCUSDT"]["missing_chunks"] == ["2024-01-03"]
    assert state["ETHUSDT"]["missing_chunks"] == []      # days before ETH's first file are not holes
    assert not any("2024-01-03" in u for u in bv.file_requests())   # the listing said absent; no request
    assert not any("monthly" in u for u in bv.requests)


def test_missing_slot_stays_missing(tmp_path, bv):
    bv.add(METRICS, "BTCUSDT", "daily", "2024-01-01", _metrics_zip("2024-01-01", skip=("2024-01-01 02:10:00",)))
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-01", end="2024-01-01")
    out = ds.get_dataset(tmp_path, "metrics_5m", start="2024-01-01 02:00", end="2024-01-01 02:20")
    assert out["time_end"].dt.strftime("%H:%M").tolist() == ["02:00", "02:05", "02:15", "02:20"]


def test_backfill_older_than_stored_start(tmp_path, bv):
    for month in ("2024-01", "2024-02", "2024-03"):
        _add_mark_month(bv, "BTCUSDT", month)
    ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], start="2024-03-01", end="2024-03-31")
    bv.requests.clear()
    ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-03-31")
    out = ds.get_dataset(tmp_path, "mark_1h")
    assert out["time_end"].min() == pd.Timestamp("2024-01-01 01:00") and len(out) == (31 + 29 + 31) * 24
    assert not any("2024-03.zip" in u for u in bv.file_requests())   # stored span not fetched again
    assert _state(tmp_path, "mark_1h")["BTCUSDT"]["start"] == "2024-01-01 01:00:00"


def test_failed_middle_chunk_is_recorded_and_retried(tmp_path, bv):
    for day in ("2024-01-01", "2024-01-02", "2024-01-03"):
        key = bv.add(METRICS, "BTCUSDT", "daily", day, _metrics_zip(day))
        if day == "2024-01-02":
            bv.fail.add(key)
    res = ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-01", end="2024-01-03")
    assert res["failed"] == 1 and "2024-01-02" in res["failure_reasons"]["BTCUSDT"]
    entry = _state(tmp_path, "metrics_5m")["BTCUSDT"]
    assert entry["missing_chunks"] == ["2024-01-02"] and entry["end"] == "2024-01-03 23:55:00"
    bv.fail.clear()
    res = ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], end="2024-01-03")
    assert res["success"] == 1
    assert _state(tmp_path, "metrics_5m")["BTCUSDT"]["missing_chunks"] == []
    assert len(ds.get_dataset(tmp_path, "metrics_5m")) == 3 * 288


def test_idempotent_rerun_writes_nothing(tmp_path, bv):
    _add_mark_month(bv, "BTCUSDT", "2024-01")
    ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-01-31")
    folder = ds._folder(tmp_path, "mark_1h")
    before = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    bv.requests.clear()
    res = ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], end="2024-01-31")
    assert res["written"] == 0 and res["success"] == 1
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == before
    assert bv.file_requests() == []


def test_new_listing_found_from_listing_not_state(tmp_path, bv):
    _add_mark_month(bv, "BTCUSDT", "2024-01")
    ds.update_dataset(tmp_path, "mark_1h", start="2024-01-01", end="2024-01-31")
    _add_mark_day(bv, "NEWUSDT", "2024-01-31")    # listed only in the daily folder so far
    ds.update_dataset(tmp_path, "mark_1h", start="2024-01-01", end="2024-01-31")
    assert ds.stored_symbols(tmp_path, "mark_1h") == ["BTCUSDT", "NEWUSDT"]


def test_funding_current_month_is_not_a_hole(tmp_path, bv):
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-01", _funding_zip("2024-01"))
    ds.update_dataset(tmp_path, "funding", ["BTCUSDT"], start="2024-01-01", end="2024-02-20")
    entry = _state(tmp_path, "funding")["BTCUSDT"]
    assert entry["missing_chunks"] == [] and entry["end"] == "2024-01-31 16:00:00"
    assert not any("daily" in u for u in bv.requests)


# ── delisting cut ────────────────────────────────────────────────────

def test_cut_at_passed_delivery(tmp_path, bv):
    _add_mark_month(bv, "ORBSUSDT", "2024-12")
    ds.update_dataset(tmp_path, "mark_1h", ["ORBSUSDT"], start="2024-12-01", end="2024-12-31",
                      deliveries={"ORBSUSDT": pd.Timestamp("2024-12-09 09:00")})
    out = ds.get_dataset(tmp_path, "mark_1h")
    assert out["time_end"].max() == pd.Timestamp("2024-12-09 10:00")   # the bar opening at delivery is kept
    assert _state(tmp_path, "mark_1h")["ORBSUSDT"]["cut"] == "delivery"


def _write_klines(root, symbol, last_traded, last_bar):
    times = pd.date_range("2024-12-01", last_bar, freq="1h")
    bars = pd.DataFrame({"time": times, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                         "volume": np.where(times <= pd.Timestamp(last_traded), 5.0, 0.0), "symbol": symbol})
    path = root / "binance/crypto/bars/1h/raw" / f"{symbol}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(path, index=False)


def test_klines_store_never_cuts_without_deliveries(tmp_path, bv, monkeypatch):
    # Only a delivery passed in cuts; a current klines store with a zero-volume tail trims nothing.
    monkeypatch.setattr(ds, "_yesterday", lambda: pd.Timestamp("2024-12-31").date())
    _add_mark_month(bv, "ORBSUSDT", "2024-12")
    _write_klines(tmp_path, "ORBSUSDT", "2024-12-09 09:00", "2024-12-31 23:00")
    ds.update_dataset(tmp_path, "mark_1h", ["ORBSUSDT"], start="2024-12-01", end="2024-12-31")
    assert _state(tmp_path, "mark_1h")["ORBSUSDT"]["cut"] == "unverified"
    assert ds.get_dataset(tmp_path, "mark_1h")["time_end"].max() == pd.Timestamp("2025-01-01 00:00")


# ── deliveries= on the klines path ───────────────────────────────────

@pytest.mark.parametrize("call", ["download", "update"])
def test_deliveries_argument_skips_exchange_info(tmp_path, monkeypatch, call):
    calls = []
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info",
                        lambda self: calls.append(1) or {"symbols": []})
    monkeypatch.setattr(BinanceVisionConnector, "_get_available_range", lambda self, *a, **k: ("2024-11", "2024-12"))

    def get(url, retries=3):
        if url.endswith("2024-12.zip") or url.endswith("2024-11.zip"):
            content = _kline_zip(f"{url[-11:-4]}-01", pd.Timestamp(f"{url[-11:-4]}-01") + pd.offsets.MonthEnd(0)
                                 + pd.Timedelta(hours=23))
            frame = pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(content)).read("x.csv")))
            frame["volume"] = 5.0
            pad = frame["open_time"] > pd.Timestamp("2024-12-09 09:00").value // 10**6   # Binance Vision padding
            frame.loc[pad, ["open", "high", "low", "close"]] = 1.0
            frame.loc[pad, "volume"] = 0.0
            return _zip("k.csv", frame.to_csv(index=False))
        raise FileNotFoundError(url)

    db = FlexData(str(tmp_path), show_progress=False)
    deliveries = {"ORBSUSDT": pd.Timestamp("2024-12-09 09:00")}
    with patch.object(BinanceVisionConnector, "_get", side_effect=get):
        if call == "download":
            res = db.download_crypto(["ORBSUSDT"], start="2024-12-01", end="2024-12-31", timeframe="1h",
                                     deliveries=deliveries)
        else:
            db.download_crypto(["ORBSUSDT"], start="2024-11-01", end="2024-11-30", timeframe="1h", deliveries={})
            res = db.update_crypto(["ORBSUSDT"], timeframe="1h", ccxt=False, deliveries=deliveries)
    assert res["success"] == 1 and calls == []
    stored = pd.read_parquet(db._store._symbol_path("binance/crypto", "1h", False, "ORBSUSDT"))
    assert stored["time"].max() == pd.Timestamp("2024-12-09 09:00")


# ── read, catalog, coverage ──────────────────────────────────────────

def test_client_api_read_catalog_and_coverage(tmp_path, bv, capsys):
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-01", _funding_zip("2024-01"))
    db = FlexData(str(tmp_path), show_progress=False)
    db.update_dataset("funding", ["BTCUSDT"], start="2024-01-01", end="2024-01-31")
    out = db.get_dataset("funding", start="2024-01-02", end="2024-01-02", fields=["rate"])
    assert list(out.columns) == ["time_end", "available_at", "symbol", "rate"]
    assert out["time_end"].dt.strftime("%H").tolist() == ["00", "08", "16"]
    with pytest.raises(ValueError, match="Unknown field"):
        db.get_dataset("funding", fields=["close"])
    rows = {r["name"]: r for r in db.datasets()}
    assert set(rows) == {"mark_1h", "premium_1h", "funding", "metrics_5m", "specs", "market_cap_1d", "metrics_1h"}
    assert rows["metrics_1h"]["view_of"] == "metrics_5m" and rows["specs"]["source"] == "binance_exchangeinfo"
    assert rows["funding"]["symbols"] == 1 and rows["funding"]["missing_chunks"] == 0
    assert rows["funding"]["first"] == "2024-01-01 00:00:00" and rows["funding"]["listing"] == "monthly"

    from photondata.__main__ import main
    assert main(["coverage", "--path", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "datasets: 1" in text and "end_of_last_month" in text
    from photondata.coverage import dataset_coverage
    cov = dataset_coverage(tmp_path).iloc[0]
    assert cov["rows"] == 93 and cov["last"] == "2024-01-31 16:00:00" and cov["behind"] == 1


def test_without_deliveries_exchange_info_is_still_called(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info",
                        lambda self: calls.append(1) or {"symbols": []})
    monkeypatch.setattr(BinanceVisionConnector, "_get_available_range", lambda self, *a, **k: None)
    FlexData(str(tmp_path), show_progress=False).download_crypto(["ORBSUSDT"], start="2024-12-01", timeframe="1h")
    assert calls == [1]


# ── review fixes (codex_p1_review.md) ────────────────────────────────

def test_retried_daily_gaps_clear_only_their_own_day(tmp_path, bv):
    # Review 1: a month whose monthly ZIP is listed but 404 falls back to daily for new AND retried days;
    # one retried day recovers, the other still fails and stays a gap.
    keys = {}
    for day in ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"):
        keys[day] = bv.add(MARK, "BTCUSDT", "daily", day,
                           _kline_zip(pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(hours=23)))
    bv.fail |= {keys["2024-01-02"], keys["2024-01-03"]}
    ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-01-04")
    assert _state(tmp_path, "mark_1h")["BTCUSDT"]["missing_chunks"] == ["2024-01-02", "2024-01-03"]
    bv.fail.discard(keys["2024-01-02"])
    bv.gone.add(bv.add(MARK, "BTCUSDT", "monthly", "2024-01", b""))   # listed, answers 404
    _add_mark_day(bv, "BTCUSDT", "2024-01-05")
    ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], end="2024-01-05")
    entry = _state(tmp_path, "mark_1h")["BTCUSDT"]
    assert entry["missing_chunks"] == ["2024-01-03"] and entry["end"] == "2024-01-06 00:00:00"
    days = set(ds.get_dataset(tmp_path, "mark_1h")["time_end"].sub(pd.Timedelta("1h")).dt.date.astype(str))
    assert days == {"2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"}


def test_overlapping_updates_keep_the_retry_state(tmp_path, bv):
    # Review 2: B (Jan 1 only) starts first and stalls in its download; A (Jan 1-3, Jan 2 failing) runs
    # meanwhile. The symbol lock makes A wait and reload B's state, so Jan 2 stays a gap.
    import threading
    for day in ("2024-01-01", "2024-01-02", "2024-01-03"):
        key = bv.add(METRICS, "BTCUSDT", "daily", day, _metrics_zip(day))
        if day == "2024-01-02":
            bv.fail.add(key)
    stall, inside, served = threading.Event(), threading.Event(), []
    plain_get = bv.get

    def get(url, retries=3):
        if url.endswith("BTCUSDT-metrics-2024-01-01.zip") and not served:
            served.append(url)
            inside.set()
            stall.wait(10)
        return plain_get(url, retries)

    with patch.object(BinanceVisionConnector, "_get", side_effect=get):
        b = threading.Thread(target=ds.update_dataset,
                             args=(tmp_path, "metrics_5m", ["BTCUSDT"]), kwargs={"start": "2024-01-01", "end": "2024-01-01"})
        b.start()
        assert inside.wait(10)
        a = threading.Thread(target=ds.update_dataset,
                             args=(tmp_path, "metrics_5m", ["BTCUSDT"]), kwargs={"start": "2024-01-01", "end": "2024-01-03"})
        a.start()
        a.join(1.0)   # with the lock A cannot finish while B holds the symbol
        stall.set()
        b.join(10)
        a.join(10)
    entry = _state(tmp_path, "metrics_5m")["BTCUSDT"]
    assert entry["missing_chunks"] == ["2024-01-02"] and entry["end"] == "2024-01-03 23:55:00"


def test_crypto_aggregate_has_no_bucket_before_start(tmp_path):
    # Review 3: a 10m read starting at 00:05 must not return the 00:00 bucket (single and multi symbol).
    idx = pd.date_range("2024-01-08", periods=48, freq="5min")
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)
    db = FlexData(str(tmp_path), show_progress=False)
    for sym in ("BTCUSDT", "ETHUSDT"):
        db._store.write_symbol("binance/crypto", sym, bars, "5m", False)
    one = db.get("BTCUSDT", timeframe="10m", market="crypto", sync=False, start="2024-01-08 00:05")
    assert one.index[0] == pd.Timestamp("2024-01-08 00:10")
    many = db.get(["BTCUSDT", "ETHUSDT"], timeframe="10m", market="crypto", sync=False, start="2024-01-08 00:05")
    times = many.index.get_level_values("time")
    assert times.min() == pd.Timestamp("2024-01-08 00:10") and len(many) == 2 * 23


def test_midnight_delivery_keeps_its_settlement(tmp_path, bv):
    # Review 4: the final file day comes from the bound per kind; a 00:00 settlement on delivery day stays.
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-01", _funding_zip("2024-01"))
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-02", _funding_zip("2024-02"))
    ds.update_dataset(tmp_path, "funding", ["BTCUSDT"], start="2024-01-01", end="2024-02-29",
                      deliveries={"BTCUSDT": "2024-02-01 00:00"})
    assert _state(tmp_path, "funding")["BTCUSDT"]["end"] == "2024-02-01 00:00:00"


def test_backward_backfill_stops_at_end_and_leaves_the_rest_fillable(tmp_path, bv):
    # Review 6: stored from Jan 15; a Jan 1-5 backfill fetches only Jan 1-5; a later Jan 1-31 call fills Jan 6-14.
    for day in pd.date_range("2024-01-01", "2024-01-31"):
        bv.add(METRICS, "BTCUSDT", "daily", str(day.date()), _metrics_zip(str(day.date())))
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-15", end="2024-01-31")
    bv.requests.clear()
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-01", end="2024-01-05")
    assert not any(f"2024-01-{d:02d}" in u for u in bv.file_requests() for d in range(6, 15))
    stored = set(ds.get_dataset(tmp_path, "metrics_5m")["time_end"].dt.day)
    assert stored == set(range(1, 6)) | set(range(15, 32))
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-01", end="2024-01-31")
    assert len(ds.get_dataset(tmp_path, "metrics_5m")) == 31 * 288


def test_empty_selection_does_nothing(tmp_path, bv):
    # Review 7: only None means every symbol or every dataset.
    _add_mark_month(bv, "BTCUSDT", "2024-01")
    res = ds.update_dataset(tmp_path, "mark_1h", [], start="2024-01-01", end="2024-01-31")
    assert res["success"] == 0 and bv.requests == []
    assert ds.update_datasets(tmp_path, names=[]) == {}
    ds.update_dataset(tmp_path, "mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-01-31")
    assert ds.get_dataset(tmp_path, "mark_1h", symbols=[]).empty


def test_empty_or_misdated_zip_is_not_recovered(tmp_path, bv):
    # Review 8: a label counts only if it gave records for its own days.
    bv.add(METRICS, "BTCUSDT", "daily", "2024-01-01", _metrics_zip("2024-01-01"))
    retried = bv.add(METRICS, "BTCUSDT", "daily", "2024-01-02", _metrics_zip("2024-01-02"))
    bv.fail.add(retried)
    bv.add(METRICS, "BTCUSDT", "daily", "2024-01-03", _metrics_zip("2024-01-05"))           # misdated
    bv.add(METRICS, "BTCUSDT", "daily", "2024-01-04", _zip("m.csv", ",".join(ds._METRICS_COLS) + "\n"))  # header only
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-01", end="2024-01-04")
    assert _state(tmp_path, "metrics_5m")["BTCUSDT"]["missing_chunks"] == ["2024-01-02", "2024-01-03", "2024-01-04"]
    bv.fail.clear()
    bv.files[retried] = _zip("m.csv", ",".join(ds._METRICS_COLS) + "\n")                       # retry: header only
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], end="2024-01-04")
    assert "2024-01-02" in _state(tmp_path, "metrics_5m")["BTCUSDT"]["missing_chunks"]
    assert set(ds.get_dataset(tmp_path, "metrics_5m")["time_end"].dt.day) == {1}


def test_coverage_shows_dataset_with_only_failures(tmp_path, bv):
    # Review 9: every first download failed, so there is state but no parquet; coverage still shows it.
    for day in ("2024-01-01", "2024-01-02"):
        bv.fail.add(bv.add(METRICS, "BTCUSDT", "daily", day, _metrics_zip(day)))
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-01", end="2024-01-02")
    from photondata.coverage import dataset_coverage
    cov = dataset_coverage(tmp_path).set_index("dataset").loc["metrics_5m"]
    assert cov["rows"] == 0 and cov["missing_chunks"] == 2


# ── fix check (codex_p1_fixcheck.md) ─────────────────────────────────

def test_monthly_retry_stops_at_end_and_stays_pending(tmp_path, bv):
    # B: the January ZIP fails in a Jan 1-5 backfill; after it recovers, the same request writes only
    # Jan 1-5 and keeps the month pending for the deferred days.
    key = bv.add(FUNDING, "BTCUSDT", "monthly", "2024-01", _funding_zip("2024-01"))
    bv.add(FUNDING, "BTCUSDT", "monthly", "2023-12", _funding_zip("2023-12"))
    bv.fail.add(key)
    ds.update_dataset(tmp_path, "funding", ["BTCUSDT"], start="2024-01-01", end="2024-01-05")
    assert _state(tmp_path, "funding")["BTCUSDT"]["missing_chunks"] == ["2024-01"]
    bv.fail.clear()
    ds.update_dataset(tmp_path, "funding", ["BTCUSDT"], start="2024-01-01", end="2024-01-05")
    entry = _state(tmp_path, "funding")["BTCUSDT"]
    assert entry["end"] == "2024-01-05 16:00:00" and entry["missing_chunks"] == ["2024-01"]
    ds.update_dataset(tmp_path, "funding", ["BTCUSDT"], end="2024-01-31")
    entry = _state(tmp_path, "funding")["BTCUSDT"]
    assert entry["end"] == "2024-01-31 16:00:00" and entry["missing_chunks"] == []


def test_recovery_counts_only_records_that_survive_the_cut(tmp_path, bv):
    # C: the retried Jan 2 file has readings only after the 00:00 delivery, so all are cut: still a gap.
    bv.add(METRICS, "BTCUSDT", "daily", "2024-01-01", _metrics_zip("2024-01-01"))
    key = bv.add(METRICS, "BTCUSDT", "daily", "2024-01-02",
                 _metrics_zip("2024-01-02", skip=("2024-01-02 00:00:00",)))
    bv.fail.add(key)
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], start="2024-01-01", end="2024-01-02")
    bv.fail.clear()
    ds.update_dataset(tmp_path, "metrics_5m", ["BTCUSDT"], end="2024-01-02",
                      deliveries={"BTCUSDT": "2024-01-02 00:00"})
    entry = _state(tmp_path, "metrics_5m")["BTCUSDT"]
    assert entry["missing_chunks"] == ["2024-01-02"] and entry["cut"] == "delivery"
    assert entry["end"] == "2024-01-01 23:55:00"


def test_coverage_reports_bounds_and_missing_days(tmp_path, bv):
    from datetime import date
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-01", _funding_zip("2024-01"))
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-03", _funding_zip("2024-03"))
    db = FlexData(str(tmp_path), show_progress=False)
    db.update_dataset("funding", ["BTCUSDT"], start="2024-01-01", end="2024-03-31")
    cov = db.dataset_coverage("funding")
    start, end, missing = cov["BTCUSDT"]
    assert start == pd.Timestamp("2024-01-01") and end == pd.Timestamp("2024-03-31 16:00")
    assert missing[0] == date(2024, 2, 1) and missing[-1] == date(2024, 2, 29) and len(missing) == 29
    assert db.dataset_coverage("funding", symbols=["ETHUSDT"]) == {}


def test_coverage_reports_days_without_records_inside_a_file(tmp_path, bv):
    """A monthly file that lacks days (BV has such files) leaves no failed chunk; coverage still names those days,
    so a reader never treats them as a real zero."""
    from datetime import date
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-01", _funding_zip("2024-01", skip_days=("2024-01-06", "2024-01-07")))
    db = FlexData(str(tmp_path), show_progress=False)
    db.update_dataset("funding", ["BTCUSDT"], start="2024-01-01", end="2024-01-31")
    start, end, missing = db.dataset_coverage("funding")["BTCUSDT"]
    assert missing == [date(2024, 1, 6), date(2024, 1, 7)]


def test_days_a_monthly_file_lacks_come_from_the_daily_files(tmp_path, bv):
    """BV's June 2026 mark files miss 06-29 while its daily file has the day: the daily file fills it; a lacking day
    without a daily file stays a missing day, retried later."""
    from datetime import date
    _add_mark_month(bv, "BTCUSDT", "2024-01", skip_days=("2024-01-15", "2024-01-20"))
    _add_mark_day(bv, "BTCUSDT", "2024-01-15")
    db = FlexData(str(tmp_path), show_progress=False)
    db.update_dataset("mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-01-31")
    rec = db.get_dataset("mark_1h", ["BTCUSDT"], start="2024-01-15", end="2024-01-15")
    assert len(rec) == 24
    assert _state(tmp_path, "mark_1h")["BTCUSDT"]["missing_chunks"] == ["2024-01-20"]
    assert db.dataset_coverage("mark_1h")["BTCUSDT"][2] == [date(2024, 1, 20)]


def test_a_rerun_over_a_lacking_day_fetches_the_daily_file_not_the_month_as_missing(tmp_path, bv):
    """A backfill rerun plans only the day a stored month lacks; the monthly file lacks it too. The day comes from its
    daily file, and the month is never marked missing."""
    _add_mark_month(bv, "BTCUSDT", "2024-01", skip_days=("2024-01-15",))
    _add_mark_month(bv, "BTCUSDT", "2024-02")
    db = FlexData(str(tmp_path), show_progress=False)
    db.update_dataset("mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-02-29")
    assert _state(tmp_path, "mark_1h")["BTCUSDT"]["missing_chunks"] == ["2024-01-15"]
    _add_mark_day(bv, "BTCUSDT", "2024-01-15")          # now published as a daily file
    db.update_dataset("mark_1h", ["BTCUSDT"], start="2024-01-01", end="2024-02-29")
    assert _state(tmp_path, "mark_1h")["BTCUSDT"]["missing_chunks"] == []
    assert len(db.get_dataset("mark_1h", ["BTCUSDT"], start="2024-01-15", end="2024-01-15")) == 24
    assert db.dataset_coverage("mark_1h")["BTCUSDT"][2] == []


def test_coverage_ignores_absent_chunks_before_the_first_record(tmp_path, bv):
    """Absent days of the listing month before the first record are outside start..end, not holes."""
    from datetime import date
    bv.add(FUNDING, "BTCUSDT", "monthly", "2024-01", _funding_zip("2024-01", skip_days=("2024-01-06",)))
    db = FlexData(str(tmp_path), show_progress=False)
    db.update_dataset("funding", ["BTCUSDT"], start="2024-01-01", end="2024-01-31")
    state_path = ds._folder(tmp_path, "funding") / "state.json"
    state = json.loads(state_path.read_text())
    state["BTCUSDT"]["missing_chunks"] = ["2023-12-30", "2023-12-31"] + state["BTCUSDT"]["missing_chunks"]
    state_path.write_text(json.dumps(state))
    start, end, missing = db.dataset_coverage("funding")["BTCUSDT"]
    assert missing == [date(2024, 1, 6)]
