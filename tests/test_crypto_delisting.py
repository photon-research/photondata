"""Delisted USD-M perps: no padding bar after the contract's deliveryDate is stored.

Binance Vision keeps publishing flat zero-volume klines for SETTLING perps (ORBSUSDT: delivery
2024-12-09 09:00 UTC, flat bars at 0.035157 still archived in 2026). The fixture is a trimmed copy
of the real fapi exchangeInfo; the zips are built here. No network.
"""
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from photondata.connectors import binance_ban
from photondata.connectors.binance_vision import BinanceVisionConnector, delisted_from_exchange_info
from photondata.core import FlexData

_REAL_FETCH = BinanceVisionConnector._fetch_um_exchange_info  # captured before conftest stubs it
EXCHANGE_INFO = json.loads((Path(__file__).parent / "fixtures/binance_um_exchange_info.json").read_text())
DELIVERY = pd.Timestamp("2024-12-09 09:00")
FLAT = 0.035157


def _orbs_hourly_zip(month: str) -> bytes:
    """ORBSUSDT 1h klines for one month: live bars before DELIVERY, flat zero-volume bars after."""
    start = pd.Timestamp(f"{month}-01")
    times = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="1h", inclusive="left")
    live = times <= DELIVERY  # the 09:00 bar holds the last real (settlement) trades
    rng = np.random.default_rng(0)
    price = np.where(live, 0.0377 + rng.normal(0, 1e-4, len(times)), FLAT)
    vol = np.where(live, rng.uniform(1e5, 1e6, len(times)), 0.0)
    ms = times.astype("int64") // 10**6
    frame = pd.DataFrame({
        "open_time": ms, "open": price, "high": price * np.where(live, 1.001, 1.0),
        "low": price * np.where(live, 0.999, 1.0), "close": price, "volume": vol,
        "close_time": ms + 3_599_999, "quote_volume": vol * price, "count": np.where(live, 100, 0),
        "taker_buy_volume": vol / 2, "taker_buy_quote_volume": vol * price / 2, "ignore": 0,
    })
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"ORBSUSDT-1h-{month}.csv", frame.to_csv(index=False))
    return buf.getvalue()


def _bv_get(requested):
    def get(url, retries=3):
        requested.append(url)
        for month in ("2024-11", "2024-12", "2025-01", "2025-02"):
            if url.endswith(f"ORBSUSDT-1h-{month}.zip"):
                return _orbs_hourly_zip(month)
        raise FileNotFoundError(url)
    return get


def test_exchange_info_maps_only_stopped_contracts():
    out = delisted_from_exchange_info(EXCHANGE_INFO, now="2026-11-20")
    assert out == {"ORBSUSDT": DELIVERY}  # TRADING and PENDING_TRADING (2100 delivery) skipped


def test_connector_stops_at_delivery():
    conn = BinanceVisionConnector()
    conn._range_cache[("ORBSUSDT", "1h", "um")] = ("2023-10", "2026-10")
    requested = []
    with patch.object(conn, "_get", side_effect=_bv_get(requested)):
        frames = [df for _, df in conn.download_klines_chunked(
            "ORBSUSDT", "1h", "2024-12-01", "2025-02-28", delivery=DELIVERY)]
    bars = pd.concat(frames)
    assert bars["time"].max() == DELIVERY  # real settlement bar kept, padding dropped
    assert not any("2025-" in url for url in requested)


def test_daily_failure_still_reported_with_delivery():
    conn = BinanceVisionConnector()
    conn._range_cache[("ORBSUSDT", "1h", "um")] = ("2023-10", "2024-11")
    monkey_error = ConnectionError("HTTP 503")
    with patch.object(conn, "_split_months_days", return_value=([], ["2024-12-09"])), \
            patch.object(conn, "_get", side_effect=monkey_error):
        chunks = list(conn.download_klines_chunked(
            "ORBSUSDT", "1h", "2024-12-09", "2024-12-09", delivery=DELIVERY))
    assert chunks and "ORBSUSDT" in chunks[0][1].attrs["_flexdata_failed_symbols"]


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info", lambda self: EXCHANGE_INFO)
    monkeypatch.setattr(BinanceVisionConnector, "_get_available_range",
                        lambda self, *a, **k: ("2023-10", "2026-10"))
    return FlexData(str(tmp_path), show_progress=False)


def _stored(db):
    return pd.read_parquet(db._store._symbol_path("binance/crypto", "1h", False, "ORBSUSDT"))


def test_download_crypto_stores_no_bar_after_delivery(db):
    with patch.object(BinanceVisionConnector, "_get", side_effect=_bv_get([])):
        res = db.download_crypto(["ORBSUSDT"], start="2024-12-01", end="2025-02-28", timeframe="1h")
    assert res["success"] == 1
    assert _stored(db)["time"].max() == DELIVERY


def test_update_crypto_appends_no_bar_after_delivery(db):
    with patch.object(BinanceVisionConnector, "_get", side_effect=_bv_get([])):
        db.download_crypto(["ORBSUSDT"], start="2024-11-01", end="2024-11-30", timeframe="1h")
        res = db.update_crypto(["ORBSUSDT"], timeframe="1h", ccxt=False)
    assert res["success"] == 1
    stored = _stored(db)
    assert stored["time"].max() == DELIVERY
    assert not ((stored["volume"] == 0) & (stored["close"] == FLAT)).any()


def test_exchange_info_failure_continues_uncut(db, monkeypatch, caplog):
    # Recoverable: without exchangeInfo the download still runs (and logs that it is uncut).
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info",
                        lambda self: (_ for _ in ()).throw(ConnectionError("down")))
    with patch.object(BinanceVisionConnector, "_get", side_effect=_bv_get([])):
        res = db.download_crypto(["ORBSUSDT"], start="2024-12-01", end="2024-12-31", timeframe="1h")
    assert res["success"] == 1
    assert "not cut at delivery" in caplog.text


def test_exchange_info_call_obeys_ban_file():
    conn = BinanceVisionConnector()
    conn._session = MagicMock()
    binance_ban.record_ban(pd.Timestamp.now(tz="UTC").to_pydatetime() + pd.Timedelta(hours=1))
    with pytest.raises(ConnectionError, match="request not sent"):
        _REAL_FETCH(conn)
    conn._session.get.assert_not_called()


def test_exchange_info_418_records_ban():
    conn = BinanceVisionConnector()
    conn._session = MagicMock()
    conn._session.get.return_value = MagicMock(status_code=418, text="banned until 1999999999999", headers={})
    with pytest.raises(ConnectionError):
        _REAL_FETCH(conn)
    assert binance_ban.banned_until() is not None


def _polluted_store(tmp_path):
    root = tmp_path / "store"
    path = root / "binance/crypto/bars/1h/raw/ORBSUSDT.parquet"
    path.parent.mkdir(parents=True)
    bars = BinanceVisionConnector._parse_zip(_orbs_hourly_zip("2024-12"))
    bars.to_parquet(path, index=False)
    return root, path, bars


def test_scan_and_repair_dry_run_then_write(tmp_path):
    from photondata.scripts.repair_post_delisting_bars import repair
    from photondata.scripts.scan_post_delisting_bars import scan
    root, path, bars = _polluted_store(tmp_path)
    found = scan(root, EXCHANGE_INFO, now="2026-11-20")
    assert found[["symbol", "timeframe", "padding_bars"]].values.tolist() == [["ORBSUSDT", "1h", len(bars) - 202]]
    before = path.read_bytes()
    plan, backups = repair(root, EXCHANGE_INFO)
    assert plan["rows_removed"].tolist() == [len(bars) - 202] and path.read_bytes() == before
    plan, backups = repair(root, EXCHANGE_INFO, write=True)
    assert (backups / path.relative_to(root)).read_bytes() == before
    assert pd.read_parquet(path)["time"].max() == DELIVERY
    state = json.loads((root / "binance/crypto/state.json").read_text())
    assert state["ORBSUSDT"]["1h"]["raw"]["end"] == str(DELIVERY)


def test_exchange_info_is_fetched_once_per_process_window(monkeypatch):
    from photondata.connectors import binance_vision as bv
    monkeypatch.setattr(bv, "_UM_INFO_CACHE", None)
    conn = BinanceVisionConnector()
    conn._session = MagicMock()
    conn._session.get.return_value = MagicMock(status_code=200, json=lambda: EXCHANGE_INFO)
    assert _REAL_FETCH(conn) == EXCHANGE_INFO
    assert _REAL_FETCH(BinanceVisionConnector()) == EXCHANGE_INFO  # auto-sync on get() adds no further call
    assert conn._session.get.call_count == 1
