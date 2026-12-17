"""A failed day in a crypto download is fetched again by the next run (no silent interior hole).

Run 1 covers three new days and the middle one fails (timeout). The next run resumes from the stored data,
so it must start at or before the failed day. No network: the connector's chunk generator is stubbed.
"""
from unittest.mock import patch

import pandas as pd
import pytest

from photondata.connectors.binance_vision import BinanceVisionConnector, _failure_frame
from photondata.core import FlexData, _bv_failure_leaves_hole

DAYS = [pd.Timestamp("2026-11-20") + pd.Timedelta(days=i) for i in range(6)]


def _bar(day):
    return pd.DataFrame({"time": [day], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0],
                         "volume": [10.0]})


def _chunks(fail_day, requested, error=TimeoutError("read timed out")):
    def gen(self, symbol, timeframe, start, end, **kwargs):
        requested.append(pd.Timestamp(start))
        for day in DAYS:
            if pd.Timestamp(start) <= day <= pd.Timestamp(end):
                label = f"{symbol} {timeframe} {day.date()}"
                if day == fail_day:
                    yield label, _failure_frame(symbol, error)
                else:
                    yield label, _bar(day)
    return gen


def test_failed_middle_day_is_fetched_again(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    requested = []
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(None, requested)):
        db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-21", deliveries={})
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(DAYS[3], requested)):
        first = db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-25", deliveries={})
    assert first["failed_symbols"] == ["BTCUSDT"]
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(None, requested)):
        second = db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-25", deliveries={})
    assert second["success"] == 1
    stored = pd.read_parquet(db._store._symbol_path("binance/crypto", "1d", False, "BTCUSDT"))
    assert list(pd.to_datetime(stored["time"])) == DAYS


def test_day_binance_never_published_does_not_freeze_the_symbol(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    requested = []
    missing = FileNotFoundError(f"Binance Vision daily archive missing: {DAYS[3].date()}")
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(DAYS[3], requested, missing)):
        first = db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-25", deliveries={})
        second = db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-25", deliveries={})
    assert first["failed_symbols"] == ["BTCUSDT"]
    assert second["success"] == 1   # the history moved past the vendor's hole
    stored = pd.read_parquet(db._store._symbol_path("binance/crypto", "1d", False, "BTCUSDT"))
    assert pd.to_datetime(stored["time"]).max() == DAYS[-1]


def test_failed_refetch_of_a_stored_day_does_not_block_newer_days(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    requested = []
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(None, requested)):
        db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-22", deliveries={})
    # the resume re-asks for 11-21 (stored); its 503 must not hold back 11-23..11-25
    busy = ConnectionError("503 Server Error")
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(DAYS[1], requested, busy)):
        db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-25", deliveries={})
    stored = pd.read_parquet(db._store._symbol_path("binance/crypto", "1d", False, "BTCUSDT"))
    assert list(pd.to_datetime(stored["time"])) == DAYS


def test_update_crypto_timeout_leaves_the_hole_for_the_next_download(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    requested = []
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(None, requested)):
        db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-22", deliveries={})
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(DAYS[3], requested)):
        failed = db.update_crypto(["BTCUSDT"], timeframe="1d", ccxt=False, deliveries={})
    assert failed["failed_symbols"] == ["BTCUSDT"]
    with patch.object(BinanceVisionConnector, "download_klines_chunked", _chunks(None, requested)):
        db.download_crypto(["BTCUSDT"], start="2026-11-20", end="2026-11-25", deliveries={})
    stored = pd.read_parquet(db._store._symbol_path("binance/crypto", "1d", False, "BTCUSDT"))
    assert list(pd.to_datetime(stored["time"])) == DAYS


@pytest.mark.parametrize("label, reason, covered, timeframe, hole", [
    ("B 1h 2026-11-21", "ConnectionError: 503", "2026-11-21 01:00", "1h", True),   # only a CCXT part-day stored
    ("B 1h 2026-11-21", "ConnectionError: 503", "2026-11-21 23:00", "1h", False),  # the whole day stored
    ("B 1d 2026-11-21", "ConnectionError: 503", "2026-11-22", "1d", False),
    ("B 1d 2026-11-23", "ConnectionError: 503", "2026-11-22", "1d", True),
    ("B 1mo 2026-09", "ConnectionError: 503", "2026-09-01", "1mo", False),         # the month's one bar stored
    ("B 1d 2026-10", "BadZipFile: bad", "2026-10-15", "1d", True),                  # monthly file, half stored
    ("B 1d 2026-11-23", "FileNotFoundError: missing", "2026-11-22", "1d", False),  # never published: not held
    ("B 1d listing", "ConnectionError: 503", "2026-11-22", "1d", True),
])
def test_failure_leaves_hole_only_when_its_last_bar_is_not_stored(label, reason, covered, timeframe, hole):
    assert _bv_failure_leaves_hole(label, reason, pd.Timestamp(covered), timeframe) is hole
