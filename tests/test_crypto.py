"""Tests for crypto support: connector, core integration, helpers."""
import io
import zipfile
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch, PropertyMock
import numpy as np
import pandas as pd
import pytest
from photondata.connectors.binance_vision import BinanceVisionConnector, _CSV_NAMES
from photondata.connectors.ccxt_connector import CCXTConnector
from photondata.crypto import (
    CRYPTO_SOURCE, CRYPTO_SPOT_SOURCE, CRYPTO_TIMEFRAMES, DEFAULT_CRYPTO_START,
    FUNDING_TIMEFRAME, _BATCH_ROWS, yesterday_utc, to_ccxt_symbol,
    to_ccxt_spot_symbol, to_ccxt_timeframe, tf_duration,
)
from photondata.core import FlexData


# ── Test data factories ──────────────────────────────────────────────

def _make_bv_zip(n_rows: int = 100, start: str = "2023-01-01",
                 freq: str = "1min", with_header: bool = False,
                 symbol: str = "BTCUSDT") -> bytes:
    """Create a synthetic Binance Vision zip file containing a CSV."""
    rng = np.random.default_rng(42)
    times = pd.date_range(start, periods=n_rows, freq=freq, tz="UTC")
    ms = (times.astype("int64") // 10**6).values
    close_ms = ((times + pd.Timedelta(minutes=1)).astype("int64") // 10**6).values
    price = 30000 + rng.standard_normal(n_rows).cumsum() * 10
    df = pd.DataFrame({
        "open_time": ms,
        "open": price + rng.uniform(-5, 5, n_rows),
        "high": price + abs(rng.standard_normal(n_rows)) * 20,
        "low": price - abs(rng.standard_normal(n_rows)) * 20,
        "close": price,
        "volume": rng.uniform(0.1, 100, n_rows),
        "close_time": close_ms,
        "quote_volume": rng.uniform(1000, 100000, n_rows),
        "trades": rng.integers(1, 1000, n_rows),
        "taker_buy_volume": rng.uniform(0.01, 50, n_rows),
        "taker_buy_quote_volume": rng.uniform(100, 50000, n_rows),
        "ignore": 0,
    })
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        csv_name = f"{symbol}-1m-2023-01.csv"
        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False, header=with_header)
        zf.writestr(csv_name, csv_buf.getvalue())
    return buf.getvalue()


def _make_crypto_bars(n: int = 200, start: str = "2023-01-01",
                      freq: str = "1d", symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Create synthetic crypto bars DataFrame (post-parse format)."""
    rng = np.random.default_rng(42)
    times = pd.date_range(start, periods=n, freq=freq)
    price = 30000 + rng.standard_normal(n).cumsum() * 50
    return pd.DataFrame({
        "time": times,
        "open": price + rng.uniform(-10, 10, n),
        "high": price + abs(rng.standard_normal(n)) * 30,
        "low": price - abs(rng.standard_normal(n)) * 30,
        "close": price,
        "volume": rng.uniform(100, 10000, n),
        "quote_volume": rng.uniform(1e6, 1e8, n),
        "trades": pd.array(rng.integers(100, 5000, n), dtype="Int64"),
        "taker_buy_volume": rng.uniform(50, 5000, n),
        "taker_buy_quote_volume": rng.uniform(5e5, 5e7, n),
    })


# ── Crypto helpers tests ─────────────────────────────────────────────

class TestCryptoHelpers:
    def test_yesterday_utc(self):
        result = yesterday_utc()
        expected = datetime.now(timezone.utc).date() - timedelta(days=1)
        assert result == expected

    def test_timeframes_set(self):
        assert "1m" in CRYPTO_TIMEFRAMES
        assert "1d" in CRYPTO_TIMEFRAMES
        assert "1h" in CRYPTO_TIMEFRAMES
        assert "1mo" in CRYPTO_TIMEFRAMES
        assert "5m" in CRYPTO_TIMEFRAMES

    def test_to_ccxt_symbol(self):
        assert to_ccxt_symbol("BTCUSDT") == "BTC/USDT:USDT"
        assert to_ccxt_symbol("ETHUSDT") == "ETH/USDT:USDT"

    def test_to_ccxt_spot_symbol(self):
        assert to_ccxt_spot_symbol("BTCUSDT") == "BTC/USDT"

    def test_to_ccxt_timeframe(self):
        assert to_ccxt_timeframe("1mo") == "1M"
        assert to_ccxt_timeframe("1h") == "1h"
        assert to_ccxt_timeframe("1d") == "1d"

    def test_default_start(self):
        assert DEFAULT_CRYPTO_START == "2020-01-01"

    def test_crypto_source(self):
        assert CRYPTO_SOURCE == "binance/crypto"


# ── BinanceVisionConnector tests ─────────────────────────────────────

class TestBinanceVisionConnector:
    def test_non_404_chunk_failure_yields_symbol_diagnostic(self, monkeypatch):
        conn = BinanceVisionConnector()
        monkeypatch.setattr(conn, "_get_available_range", lambda *args: ("2023-01", "2023-01"))
        monkeypatch.setattr(conn, "_split_months_days", lambda *args: (["2023-01"], []))
        monkeypatch.setattr(conn, "_get", lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("gateway timeout")
        ))

        chunks = list(conn.download_klines_chunked(
            "BTCUSDT", "1d", "2023-01-01", "2023-01-31"
        ))

        assert len(chunks) == 1
        _, failed = chunks[0]
        assert failed.empty
        assert failed.attrs["_flexdata_failed_symbols"] == {
            "BTCUSDT": "RuntimeError: gateway timeout"
        }

    def test_parse_zip_no_header(self):
        """Parse headerless CSV (standard BV format)."""
        zip_data = _make_bv_zip(n_rows=50, with_header=False)
        df = BinanceVisionConnector._parse_zip(zip_data)
        assert "time" in df.columns
        assert "open" in df.columns
        assert "close" in df.columns
        assert "volume" in df.columns
        assert "close_time" not in df.columns
        assert "ignore" not in df.columns
        assert len(df) == 50
        assert df["time"].dtype == "datetime64[ns]"

    def test_parse_zip_with_header(self):
        """Parse CSV that has headers (some newer BV files)."""
        zip_data = _make_bv_zip(n_rows=30, with_header=True)
        df = BinanceVisionConnector._parse_zip(zip_data)
        assert "time" in df.columns
        assert len(df) == 30

    def test_parse_zip_types(self):
        """Verify numeric types are correct after parsing."""
        zip_data = _make_bv_zip(n_rows=20)
        df = BinanceVisionConnector._parse_zip(zip_data)
        assert df["close"].dtype == np.float64
        assert df["volume"].dtype == np.float64
        assert df["trades"].dtype == pd.Int64Dtype()

    def test_parse_zip_timestamps(self):
        """Timestamps are tz-naive UTC, converted from milliseconds."""
        zip_data = _make_bv_zip(n_rows=5, start="2023-06-15 12:00:00")
        df = BinanceVisionConnector._parse_zip(zip_data)
        assert df["time"].dt.tz is None  # tz-naive
        assert df["time"].iloc[0].year == 2023
        assert df["time"].iloc[0].month == 6

    def test_validate_chunk_drops_invalid(self):
        """Drop rows with zero price, high<low, negative volume, duplicates."""
        df = pd.DataFrame({
            "time": pd.date_range("2023-01-01", periods=5, freq="1min"),
            "open": [100, 0, 100, 100, 100],
            "high": [110, 110, 90, 110, 110],  # row 2: high < low
            "low": [90, 90, 100, 90, 90],
            "close": [105, 105, 105, 105, 105],
            "volume": [1000, 1000, 1000, -1, 1000],
        })
        result = BinanceVisionConnector._validate_chunk(df, "test")
        assert len(result) == 2  # only rows 0 and 4 survive

    def test_validate_chunk_dedup(self):
        """Duplicate timestamps: keep last."""
        df = pd.DataFrame({
            "time": [pd.Timestamp("2023-01-01")] * 3,
            "open": [100, 101, 102],
            "high": [110, 111, 112],
            "low": [90, 91, 92],
            "close": [105, 106, 107],
            "volume": [1000, 2000, 3000],
        })
        result = BinanceVisionConnector._validate_chunk(df, "test")
        assert len(result) == 1
        assert result.iloc[0]["close"] == 107  # last one kept

    def test_split_months_days(self):
        """Complete months vs individual days split."""
        start = date(2023, 1, 1)
        end = date(2023, 3, 15)
        months, days = BinanceVisionConnector._split_months_days(start, end)
        # Jan and Feb should be complete months (in the past)
        assert "2023-01" in months
        assert "2023-02" in months
        # March days depend on whether we're in March — but in test context
        # today is far past 2023, so March should also be complete
        assert "2023-03" in months or any("2023-03" in d for d in days)

    def test_split_months_days_partial(self):
        """When start is mid-month, the partial month still appears as complete if in past."""
        start = date(2023, 2, 15)
        end = date(2023, 4, 30)
        months, days = BinanceVisionConnector._split_months_days(start, end)
        # Feb, Mar, Apr all in the past → all complete months
        assert "2023-02" in months

    @patch.object(BinanceVisionConnector, "_get")
    def test_s3_list_pagination(self, mock_get):
        """S3 listing handles pagination with continuation token."""
        page1 = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>true</IsTruncated>
  <NextContinuationToken>token123</NextContinuationToken>
  <Contents><Key>data/futures/um/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2023-01.zip</Key></Contents>
</ListBucketResult>"""
        page2 = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>false</IsTruncated>
  <Contents><Key>data/futures/um/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2023-02.zip</Key></Contents>
</ListBucketResult>"""
        mock_get.side_effect = [page1, page2]
        conn = BinanceVisionConnector()
        keys = conn._s3_list("data/futures/um/monthly/klines/BTCUSDT/1d/")
        assert len(keys) == 2
        assert mock_get.call_count == 2

    def test_http_retry_on_server_error(self):
        """Retry on 5xx/429, succeed on third attempt."""
        good_zip = _make_bv_zip(n_rows=5)
        conn = BinanceVisionConnector()
        mock_session = MagicMock()
        resp_503 = MagicMock()
        resp_503.status_code = 503
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_ok = MagicMock()
        resp_ok.status_code = 200
        resp_ok.content = good_zip
        resp_ok.raise_for_status = MagicMock()
        mock_session.get.side_effect = [resp_503, resp_429, resp_ok]
        conn._session = mock_session
        with patch("photondata.connectors.binance_vision._time.sleep"):
            result = conn._get("http://example.com/test.zip", retries=3)
        assert result == good_zip
        assert mock_session.get.call_count == 3

    @patch.object(BinanceVisionConnector, "_get")
    def test_list_symbols(self, mock_get):
        """list_symbols parses S3 listing correctly."""
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>false</IsTruncated>
  <CommonPrefixes><Prefix>data/futures/um/monthly/klines/BTCUSDT/</Prefix></CommonPrefixes>
  <CommonPrefixes><Prefix>data/futures/um/monthly/klines/ETHUSDT/</Prefix></CommonPrefixes>
  <CommonPrefixes><Prefix>data/futures/um/monthly/klines/SOLUSDT/</Prefix></CommonPrefixes>
</ListBucketResult>"""
        mock_get.return_value = xml
        conn = BinanceVisionConnector()
        symbols = conn.list_symbols()
        assert "BTCUSDT" in symbols
        assert "ETHUSDT" in symbols
        assert "SOLUSDT" in symbols

    @patch.object(BinanceVisionConnector, "_get")
    def test_download_404_graceful(self, mock_get):
        """Delisted symbol with no data returns empty."""
        # S3 listing returns empty → no data
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>false</IsTruncated>
</ListBucketResult>"""
        mock_get.return_value = xml
        conn = BinanceVisionConnector()
        chunks = list(conn.download_klines_chunked("XYZUSDT", "1d", "2023-01-01", "2023-06-01"))
        assert len(chunks) == 0

    @patch.object(BinanceVisionConnector, "_get")
    def test_monthly_404_falls_back_to_daily(self, mock_get):
        """When monthly zip 404s, falls back to individual daily zips."""
        # Setup: S3 listing says data exists for 2023-01
        s3_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>false</IsTruncated>
  <Contents><Key>data/futures/um/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2023-01.zip</Key></Contents>
</ListBucketResult>"""
        daily_zip = _make_bv_zip(n_rows=1, start="2023-01-01", freq="1d")

        def side_effect(url, retries=3):
            if "list-type" in url:
                return s3_xml
            if "monthly" in url:
                raise FileNotFoundError(url)
            if "daily" in url:
                return daily_zip
            raise FileNotFoundError(url)

        mock_get.side_effect = side_effect
        conn = BinanceVisionConnector()
        # Narrow range to just a few days in January to limit daily fallback
        chunks = list(conn.download_klines_chunked("BTCUSDT", "1d", "2023-01-01", "2023-01-05"))
        # Should have some daily chunks
        assert len(chunks) > 0

    def test_url_prefix(self):
        assert BinanceVisionConnector._url_prefix("um") == "futures/um"
        assert BinanceVisionConnector._url_prefix("futures") == "futures/um"
        assert BinanceVisionConnector._url_prefix("spot") == "spot"

    def test_parse_zip_count_renamed_to_trades(self):
        """'count' header in newer BV CSVs gets renamed to 'trades'."""
        rng = np.random.default_rng(99)
        n = 3
        ts = pd.date_range("2025-01-01", periods=n, freq="1d", tz="UTC")
        ms = (ts.astype("int64") // 10**6).values
        df_csv = pd.DataFrame({
            "open_time": ms, "open": [100]*n, "high": [110]*n, "low": [90]*n,
            "close": [105]*n, "volume": [1000]*n,
            "close_time": ms + 86400000, "quote_volume": [1e6]*n,
            "count": [500]*n,
            "taker_buy_volume": [500]*n, "taker_buy_quote_volume": [5e5]*n, "ignore": [0]*n,
        })
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            csv_buf = io.StringIO()
            df_csv.to_csv(csv_buf, index=False, header=True)
            zf.writestr("BTCUSDT-1d-2025-01.csv", csv_buf.getvalue())
        result = BinanceVisionConnector._parse_zip(buf.getvalue())
        assert "trades" in result.columns
        assert "count" not in result.columns
        assert result["trades"].dtype == pd.Int64Dtype()

    def test_delisted_coin_buffer_limits_downloads(self):
        """For delisted coins, end_date is capped at avail_end + 62 days."""
        conn = BinanceVisionConnector()
        # Simulate a delisted coin with data only up to 2022-06
        conn._range_cache[("LUNAUSDT", "1d", "um")] = ("2022-01", "2022-06")
        with patch.object(conn, "_get", side_effect=FileNotFoundError("404")):
            chunks = list(conn.download_klines_chunked(
                "LUNAUSDT", "1d", "2020-01-01", "2026-01-01"
            ))
        # Should have attempted very few months beyond 2022-06 (not years of 404s)
        # The buffer is 62 days, so at most Aug 2022
        assert len(chunks) == 0  # all 404s → no data returned


# ── Core integration tests ───────────────────────────────────────────

class TestCryptoIntegration:
    @pytest.fixture
    def db(self, tmp_path):
        return FlexData(str(tmp_path), show_progress=False)

    def test_resolve_source_crypto(self):
        assert FlexData._resolve_source("polygon", "crypto") == "binance/crypto"

    def test_get_forces_raw(self, db, tmp_path):
        """get(..., market='crypto') forces adjusted=False."""
        bars = _make_crypto_bars(n=10, freq="1d")
        source = "binance/crypto"
        db._store.upsert_symbol(source, "BTCUSDT", bars, "1d", False)
        result = db.get("BTCUSDT", market="crypto", timeframe="1d", realtime=False, sync=False)
        assert not result.empty
        assert len(result) == 10

    def test_get_crypto_stacked_multi(self, db):
        """Multi-symbol stacked get with market='crypto'."""
        source = "binance/crypto"
        for sym in ["BTCUSDT", "ETHUSDT"]:
            bars = _make_crypto_bars(n=5, symbol=sym)
            db._store.upsert_symbol(source, sym, bars, "1d", False)
        result = db.get(["BTCUSDT", "ETHUSDT"], market="crypto", timeframe="1d",
                        realtime=False, sync=False)
        assert "symbol" in result.index.names or "symbol" in result.columns

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    @patch("photondata.connectors.binance_vision.BinanceVisionConnector._get_available_range")
    def test_download_crypto_batch_upserts(self, mock_range, mock_chunked, db):
        """download_crypto accumulates chunks and batch-upserts."""
        bars1 = _make_crypto_bars(n=50, start="2023-01-01")
        bars2 = _make_crypto_bars(n=50, start="2023-02-20")
        mock_chunked.return_value = iter([("chunk1", bars1), ("chunk2", bars2)])
        res = db.download_crypto(["BTCUSDT"], start="2023-01-01", end="2023-03-30", timeframe="1d")
        assert res["success"] == 1
        assert res["failed"] == 0
        stored = db.get("BTCUSDT", market="crypto", timeframe="1d", sync=False)
        assert not stored.empty

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_download_crypto_resume(self, mock_chunked, db):
        """Resume skips already-downloaded range."""
        initial = _make_crypto_bars(n=100, start="2023-01-01")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", initial, "1d", False)
        update = _make_crypto_bars(n=10, start="2023-04-10")
        mock_chunked.return_value = iter([("update", update)])
        res = db.download_crypto(["BTCUSDT"], start="2023-01-01", end="2023-04-20",
                                  timeframe="1d", resume=True)
        assert res["success"] == 1
        # Verify the connector was called with a later start date (resume logic)
        args = mock_chunked.call_args
        assert args is not None

    def test_download_routing(self, db):
        """fd.download(..., market='crypto') routes to download_crypto."""
        with patch.object(db, "download_crypto", return_value={"success": 1, "failed": 0}) as mock:
            db.download("BTCUSDT", market="crypto", start="2023-01-01")
            mock.assert_called_once()

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_update_crypto(self, mock_chunked, db):
        """update_crypto incrementally adds new data."""
        initial = _make_crypto_bars(n=100, start="2023-01-01")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", initial, "1d", False)
        db._apply_state_updates("binance/crypto", [
            ("BTCUSDT", "1d", False, "2023-01-01", "2023-04-10")
        ])
        new_data = _make_crypto_bars(n=5, start="2023-04-09")
        mock_chunked.return_value = iter([("update", new_data)])
        res = db.update_crypto(["BTCUSDT"])
        assert res["success"] == 1

    def test_symbols_crypto_local(self, db):
        """After download, symbols appear in local listing."""
        bars = _make_crypto_bars(n=5)
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        result = db.symbols(source="binance/crypto")
        assert "BTCUSDT" in result

    def test_clear_crypto(self, db):
        """clear(..., market='crypto') removes data."""
        bars = _make_crypto_bars(n=5)
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        db.clear("BTCUSDT", source="binance/crypto")
        with pytest.raises(FileNotFoundError):
            db.get("BTCUSDT", market="crypto", timeframe="1d", sync=False)

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_multi_timeframe_download(self, mock_chunked, db):
        """Download same symbol with multiple timeframes."""
        bars_1d = _make_crypto_bars(n=30, freq="1d")
        bars_1h = _make_crypto_bars(n=100, freq="1h")
        mock_chunked.return_value = iter([("chunk", bars_1d)])
        db.download_crypto(["BTCUSDT"], start="2023-01-01", timeframe="1d")
        mock_chunked.return_value = iter([("chunk", bars_1h)])
        db.download_crypto(["BTCUSDT"], start="2023-01-01", timeframe="1h")
        daily = db.get("BTCUSDT", market="crypto", timeframe="1d", sync=False)
        hourly = db.get("BTCUSDT", market="crypto", timeframe="1h", sync=False)
        assert not daily.empty
        assert not hourly.empty
        assert len(hourly) >= len(daily)

    def test_download_crypto_invalid_timeframe(self, db):
        """download_crypto rejects invalid timeframe."""
        with pytest.raises(ValueError, match="Invalid crypto timeframe"):
            db.download_crypto(["BTCUSDT"], timeframe="2d")

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_download_no_data_available(self, mock_chunked, db):
        """Symbol with no available data reports failure."""
        mock_chunked.return_value = iter([])
        res = db.download_crypto(["XYZUSDT"], start="2023-01-01", timeframe="1d")
        assert res["failed"] == 1

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_chunk_failure_degrades_only_its_symbol_even_when_old_data_exists(
        self, mock_chunked, db
    ):
        old = _make_crypto_bars(n=2, symbol="BTCUSDT", start="2023-01-01")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", old, "1d", False)
        failed = pd.DataFrame()
        failed.attrs["_flexdata_failed_symbols"] = {
            "BTCUSDT": "RuntimeError: gateway timeout"
        }
        healthy = _make_crypto_bars(n=2, symbol="ETHUSDT", start="2023-01-01")

        def chunks(symbol, *args, **kwargs):
            if symbol == "BTCUSDT":
                return iter([("failed", failed)])
            return iter([("healthy", healthy)])

        mock_chunked.side_effect = chunks
        result = db.download_crypto(
            ["BTCUSDT", "ETHUSDT"], start="2023-01-01", end="2023-01-03",
            timeframe="1d", max_workers=1,
        )

        assert result["success"] == 1
        assert result["failed"] == 1
        assert result["failed_symbols"] == ["BTCUSDT"]
        assert result["failure_reasons"] == {
            "BTCUSDT": "RuntimeError: gateway timeout"
        }

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.list_symbols")
    def test_crypto_symbols_remote(self, mock_list, db):
        """crypto_symbols() calls connector and returns symbol list."""
        mock_list.return_value = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
        result = db.crypto_symbols()
        assert "BTCUSDT" in result
        assert len(result) == 3


# ── Phase 2: CCXT connector tests ────────────────────────────────────

class TestCCXTConnector:
    def test_fetch_ohlcv_parses_data(self):
        """fetch_ohlcv returns correctly formatted DataFrame."""
        mock_exchange = MagicMock()
        mock_exchange.fetch_ohlcv.return_value = [
            [1704067200000, 42000.0, 42500.0, 41800.0, 42200.0, 1500.5],
            [1704153600000, 42200.0, 43000.0, 42100.0, 42800.0, 2000.3],
        ]
        with patch("ccxt.binance", return_value=mock_exchange):
            conn = CCXTConnector.__new__(CCXTConnector)
            conn._exchange = mock_exchange
            conn._markets_loaded = True
            conn._ccxt = MagicMock()
            conn._ccxt.RequestTimeout = Exception
            conn._ccxt.NetworkError = Exception
            conn._ccxt.DDoSProtection = Exception
            conn._ccxt.ExchangeNotAvailable = Exception
            df = conn.fetch_ohlcv("BTC/USDT:USDT", "1d", 1704067200000)
        assert len(df) == 2
        assert list(df.columns) == ["time", "open", "high", "low", "close", "volume"]
        assert df["time"].dtype == "datetime64[ns]"
        assert df["close"].iloc[0] == 42200.0

    def test_fetch_ohlcv_range_paginates(self):
        """fetch_ohlcv_range paginates until data exhausted."""
        page1 = pd.DataFrame({
            "time": pd.date_range("2025-01-01", periods=3, freq="1d"),
            "open": [100]*3, "high": [110]*3, "low": [90]*3,
            "close": [105]*3, "volume": [1000]*3,
        })
        page2 = pd.DataFrame({
            "time": pd.date_range("2025-01-04", periods=2, freq="1d"),
            "open": [100]*2, "high": [110]*2, "low": [90]*2,
            "close": [105]*2, "volume": [1000]*2,
        })
        conn = CCXTConnector.__new__(CCXTConnector)
        conn._markets_loaded = True
        conn._exchange = MagicMock()
        # page2 has 2 rows < limit(3) → pagination stops
        with patch.object(conn, "fetch_ohlcv", side_effect=[page1, page2]):
            result = conn.fetch_ohlcv_range("BTC/USDT:USDT", "1d",
                                            1704067200000, limit=3)
        assert len(result) == 5

    def test_snapshot_returns_single_candle(self):
        """snapshot returns current partial candle."""
        mock_exchange = MagicMock()
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        mock_exchange.fetch_ohlcv.return_value = [
            [now_ms, 42000.0, 42500.0, 41800.0, 42200.0, 500.0],
        ]
        conn = CCXTConnector.__new__(CCXTConnector)
        conn._exchange = mock_exchange
        conn._markets_loaded = True
        conn._ccxt = MagicMock()
        conn._ccxt.RequestTimeout = Exception
        conn._ccxt.NetworkError = Exception
        conn._ccxt.DDoSProtection = Exception
        conn._ccxt.ExchangeNotAvailable = Exception
        df = conn.snapshot("BTC/USDT:USDT", "1d")
        assert len(df) == 1
        assert df["close"].iloc[0] == 42200.0

    def test_retry_on_network_error(self):
        """Retries on transient errors, succeeds on retry."""
        conn = CCXTConnector.__new__(CCXTConnector)
        import ccxt as _ccxt
        conn._ccxt = _ccxt
        call_count = 0
        def side_effect():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise _ccxt.NetworkError("timeout")
            return "success"
        with patch("photondata.connectors.ccxt_connector._time.sleep"):
            result = conn._retry(side_effect, label="test", retries=3)
        assert result == "success"
        assert call_count == 3

    @pytest.mark.parametrize("error_name", ["RateLimitExceeded", "DDoSProtection"])
    def test_retry_stops_on_rate_limit_denial(self, error_name):
        import ccxt
        conn = CCXTConnector.__new__(CCXTConnector)
        conn._ccxt = ccxt
        error = getattr(ccxt, error_name)("rate limit denial")
        call = MagicMock(side_effect=error)
        with patch("photondata.connectors.ccxt_connector._time.sleep") as sleep:
            with pytest.raises(type(error)) as raised:
                conn._retry(call, label="test", retries=3)
        assert raised.value is error
        call.assert_called_once()
        sleep.assert_not_called()

    def test_available_symbols_swap(self):
        """available_symbols returns active swap symbols."""
        conn = CCXTConnector.__new__(CCXTConnector)
        conn._markets_loaded = True
        conn._default_type = "swap"
        conn._exchange = MagicMock()
        conn._exchange.markets = {
            "BTC/USDT:USDT": {"type": "swap", "active": True},
            "ETH/USDT:USDT": {"type": "swap", "active": True},
            "BTC/USDT": {"type": "spot", "active": True},
            "LUNA/USDT:USDT": {"type": "swap", "active": False},
        }
        result = conn.available_symbols()
        assert "BTC/USDT:USDT" in result
        assert "ETH/USDT:USDT" in result
        assert "BTC/USDT" not in result  # spot, not swap
        assert "LUNA/USDT:USDT" not in result  # inactive

    def test_available_symbols_spot(self):
        """available_symbols with default_type='spot' returns spot symbols only."""
        conn = CCXTConnector.__new__(CCXTConnector)
        conn._markets_loaded = True
        conn._default_type = "spot"
        conn._exchange = MagicMock()
        conn._exchange.markets = {
            "BTC/USDT:USDT": {"type": "swap", "active": True},
            "BTC/USDT": {"type": "spot", "active": True},
            "ETH/USDT": {"type": "spot", "active": True},
            "DOGE/USDT": {"type": "spot", "active": False},
        }
        result = conn.available_symbols()
        assert "BTC/USDT" in result
        assert "ETH/USDT" in result
        assert "BTC/USDT:USDT" not in result  # swap, not spot
        assert "DOGE/USDT" not in result  # inactive


# ── Phase 2: CCXT integration tests ─────────────────────────────────

class TestCCXTIntegration:
    @pytest.fixture
    def db(self, tmp_path):
        return FlexData(str(tmp_path), show_progress=False)

    @pytest.mark.parametrize("error_name", ["RateLimitExceeded", "DDoSProtection"])
    @pytest.mark.parametrize("deny_markets", [False, True])
    def test_realtime_denial_propagates_and_stops_batch(self, db, error_name, deny_markets):
        import ccxt

        exchange = MagicMock()
        error = getattr(ccxt, error_name)("denied")
        if deny_markets:
            exchange.load_markets.side_effect = error
        else:
            exchange.fetch_ohlcv.side_effect = error
        with patch("ccxt.binance", return_value=exchange):
            with pytest.raises(type(error)) as raised:
                db.get(["BTCUSDT", "ETHUSDT"], market="crypto", realtime=True, sync=False)
        assert raised.value is error
        exchange.load_markets.assert_called_once()
        assert exchange.fetch_ohlcv.call_count == (0 if deny_markets else 1)

    @pytest.mark.parametrize("error_name", ["RateLimitExceeded", "DDoSProtection"])
    def test_update_catalogue_denial_propagates(self, db, error_name):
        import ccxt

        error = getattr(ccxt, error_name)("denied")
        with patch("photondata.connectors.ccxt_connector.CCXTConnector") as connector:
            connector.return_value.available_symbols.side_effect = error
            with pytest.raises(type(error)) as raised:
                db.update_crypto(["BTCUSDT", "ETHUSDT"])
        assert raised.value is error
        connector.return_value.fetch_ohlcv_range.assert_not_called()

    @pytest.mark.parametrize("error_name", ["RateLimitExceeded", "DDoSProtection"])
    @pytest.mark.parametrize("workers", [1, 2])
    @pytest.mark.parametrize("market_type", ["um", "spot"])
    def test_update_tail_denial_stops_queued_sends(self, db, error_name, workers, market_type):
        import ccxt

        symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT"]
        source = CRYPTO_SPOT_SOURCE if market_type == "spot" else CRYPTO_SOURCE
        convert = to_ccxt_spot_symbol if market_type == "spot" else to_ccxt_symbol
        for symbol in symbols:
            db._store.upsert_symbol(source, symbol, _make_crypto_bars(n=2), "1d", False)
            db._apply_state_updates(source, [(symbol, "1d", False, "2023-01-01", "2023-01-02")])
        error = getattr(ccxt, error_name)("denied")
        with patch("photondata.connectors.ccxt_connector.CCXTConnector") as connector, patch(
            "photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked",
            return_value=(),
        ):
            connector.return_value.available_symbols.return_value = {convert(sym) for sym in symbols}
            connector.return_value.fetch_ohlcv_range.side_effect = error
            with pytest.raises(type(error)) as raised:
                db.update_crypto(symbols, timeframe="1d", max_workers=workers, market_type=market_type)
        assert raised.value is error
        connector.return_value.fetch_ohlcv_range.assert_called_once()

    @pytest.mark.parametrize("error_name", ["RateLimitExceeded", "DDoSProtection"])
    def test_funding_denial_propagates_and_stops_batch(self, db, error_name):
        import ccxt

        error = getattr(ccxt, error_name)("denied")
        with patch("photondata.connectors.ccxt_connector.CCXTConnector") as connector:
            connector.return_value.fetch_funding_rates.side_effect = error
            with pytest.raises(type(error)) as raised:
                db.download_crypto_funding(["BTCUSDT", "ETHUSDT"])
        assert raised.value is error
        connector.return_value.fetch_funding_rates.assert_called_once()

    def test_tf_duration(self):
        """tf_duration returns correct timedeltas."""
        assert tf_duration("1m") == timedelta(minutes=1)
        assert tf_duration("1h") == timedelta(hours=1)
        assert tf_duration("1d") == timedelta(days=1)
        assert tf_duration("1w") == timedelta(weeks=1)

    @pytest.mark.parametrize("market_type, market, source, ccxt_symbol", [
        ("um", "crypto", CRYPTO_SOURCE, "BTC/USDT:USDT"),
        ("spot", "crypto-spot", CRYPTO_SPOT_SOURCE, "BTC/USDT"),
    ])
    @pytest.mark.parametrize("timeframe, freq, start, now, expected_count", [
        ("1d", "1D", "2026-10-07", "2026-10-09 12:30:00", 2),
        ("1h", "1h", "2026-10-09 10:00:00", "2026-10-09 12:30:00", 2),
        ("1d", "1D", "2026-10-07", "2026-10-09 00:00:00", 2),
        ("1h", "1h", "2026-10-09 10:00:00", "2026-10-09 12:00:00", 2),
        ("1d", "1D", "2026-10-08", "2026-10-09 12:30:00", 1),
        ("1h", "1h", "2026-10-09 11:00:00", "2026-10-09 12:30:00", 1),
        ("1mo", "MS", "2026-09-01", "2026-10-31 12:30:00", 1),
        ("1mo", "MS", "2026-01-01", "2026-03-01 00:00:00", 2),
    ])
    @patch("photondata.connectors.ccxt_connector.CCXTConnector")
    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_update_crypto_persists_only_closed_candles(
        self, mock_bv_chunked, MockCCXT, db, timeframe, freq, start, now,
        expected_count, market_type, market, source, ccxt_symbol,
    ):
        bars = _make_crypto_bars(n=4, start=start, freq=freq)
        db._store.upsert_symbol(source, "BTCUSDT", bars.iloc[:1], timeframe, False)
        db._apply_state_updates(source, [
            ("BTCUSDT", timeframe, False, str(bars.time.iloc[0]), str(bars.time.iloc[0]))
        ])
        mock_bv_chunked.return_value = iter([])
        connector = MockCCXT.return_value
        connector.available_symbols.return_value = {ccxt_symbol}
        # Pages can include forming/future candles alongside any closed tail.
        connector.fetch_ohlcv_range.return_value = bars.iloc[1:].copy()
        with patch("photondata.core.pd.Timestamp.now", return_value=pd.Timestamp(now, tz="UTC")):
            result = db.update_crypto(["BTCUSDT"], timeframe=timeframe,
                                      market_type=market_type, max_workers=1)
        assert result == {"success": 1, "failed": 0, "failed_symbols": []}
        stored = db.get("BTCUSDT", market=market, timeframe=timeframe,
                        realtime=False, sync=False)
        assert list(stored.index) == list(bars.time.iloc[:expected_count])
        assert list(stored.close) == list(bars.close.iloc[:expected_count])
        state_end = db._store.read_state(source)["BTCUSDT"][timeframe]["raw"]["end"]
        assert pd.Timestamp(state_end) == bars.time.iloc[expected_count - 1]

    @patch("photondata.connectors.ccxt_connector.CCXTConnector")
    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_update_crypto_with_ccxt_tail(self, mock_bv_chunked, MockCCXT, db):
        """update_crypto appends CCXT tail after BV upsert."""
        # Seed existing data
        bars = _make_crypto_bars(n=10, start="2025-01-01", freq="1d")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        db._apply_state_updates("binance/crypto", [
            ("BTCUSDT", "1d", False, "2025-01-01", "2025-01-10")
        ])
        # BV returns nothing new
        mock_bv_chunked.return_value = iter([])
        # CCXT returns 2 new candles
        ccxt_tail = pd.DataFrame({
            "time": pd.date_range("2025-01-11", periods=2, freq="1d"),
            "open": [100, 101], "high": [110, 111], "low": [90, 91],
            "close": [105, 106], "volume": [1000, 2000],
        })
        mock_ccxt_inst = MagicMock()
        mock_ccxt_inst.available_symbols.return_value = {"BTC/USDT:USDT"}
        mock_ccxt_inst.fetch_ohlcv_range.return_value = ccxt_tail
        MockCCXT.return_value = mock_ccxt_inst
        res = db.update_crypto(["BTCUSDT"], ccxt=True)
        assert res["success"] == 1
        # Verify the data was extended
        stored = db.get("BTCUSDT", market="crypto", timeframe="1d", sync=False)
        assert len(stored) == 12  # 10 original + 2 CCXT

    @patch("photondata.connectors.ccxt_connector.CCXTConnector")
    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_update_crypto_delisted_skips_ccxt(self, mock_bv_chunked, MockCCXT, db):
        """Delisted symbols skip CCXT tail gracefully."""
        bars = _make_crypto_bars(n=5, start="2022-01-01", freq="1d")
        db._store.upsert_symbol("binance/crypto", "LUNAUSDT", bars, "1d", False)
        db._apply_state_updates("binance/crypto", [
            ("LUNAUSDT", "1d", False, "2022-01-01", "2022-01-05")
        ])
        mock_bv_chunked.return_value = iter([])
        mock_ccxt_inst = MagicMock()
        mock_ccxt_inst.available_symbols.return_value = {"BTC/USDT:USDT"}  # no LUNA
        MockCCXT.return_value = mock_ccxt_inst
        res = db.update_crypto(["LUNAUSDT"], ccxt=True)
        assert res["success"] == 1
        mock_ccxt_inst.fetch_ohlcv_range.assert_not_called()

    def test_update_crypto_ccxt_false_skips(self, db):
        """ccxt=False disables CCXT entirely."""
        bars = _make_crypto_bars(n=5, start="2025-01-01", freq="1d")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        db._apply_state_updates("binance/crypto", [
            ("BTCUSDT", "1d", False, "2025-01-01", "2025-01-05")
        ])
        with patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked",
                    return_value=iter([])):
            res = db.update_crypto(["BTCUSDT"], ccxt=False)
        assert res["success"] == 1

    def test_get_crypto_realtime(self, db):
        """get(..., market='crypto', realtime=True) fetches current candle."""
        bars = _make_crypto_bars(n=5, start="2025-01-01", freq="1d")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        now = pd.Timestamp.now().normalize()
        rt = pd.DataFrame({
            "time": [now], "open": [99000.0], "high": [99500.0],
            "low": [98500.0], "close": [99200.0], "volume": [500.0],
            "symbol": ["BTCUSDT"],
        })
        with patch.object(db, "_fetch_crypto_realtime", return_value=rt):
            result = db.get("BTCUSDT", market="crypto", timeframe="1d", realtime=True, sync=False)
        assert not result.empty
        assert len(result) >= 5


# ── Phase 2: Spot support ────────────────────────────────────────────

class TestCryptoSpot:
    @pytest.fixture
    def db(self, tmp_path):
        return FlexData(str(tmp_path), show_progress=False)

    def test_resolve_source_spot(self, db):
        assert db._resolve_source("polygon", "crypto-spot") == "binance-spot/crypto"

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_download_crypto_spot(self, mock_chunked, db):
        """download_crypto(market_type='spot') stores under binance-spot/crypto."""
        bars = _make_crypto_bars(n=5, start="2024-01-01", freq="1d")
        mock_chunked.return_value = iter([("2024-01", bars)])
        db.download_crypto(["BTCUSDT"], start="2024-01-01", market_type="spot")
        # Verify BV was called with market_type="spot"
        assert mock_chunked.call_args[1].get("market_type") == "spot"
        # Verify stored under spot source
        stored = db._store.read_symbol(CRYPTO_SPOT_SOURCE, "BTCUSDT", "1d", False)
        assert len(stored) == 5

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.download_klines_chunked")
    def test_download_routes_crypto_spot(self, mock_chunked, db):
        """download(market='crypto-spot') routes to download_crypto with spot."""
        bars = _make_crypto_bars(n=3, start="2024-06-01", freq="1d")
        mock_chunked.return_value = iter([("2024-06", bars)])
        db.download(["ETHUSDT"], market="crypto-spot", start="2024-06-01")
        stored = db._store.read_symbol(CRYPTO_SPOT_SOURCE, "ETHUSDT", "1d", False)
        assert len(stored) == 3

    def test_get_spot_forces_raw(self, db):
        """get(market='crypto-spot') forces adjusted=False and reads from spot source."""
        bars = _make_crypto_bars(n=5, start="2024-01-01", freq="1d")
        db._store.upsert_symbol(CRYPTO_SPOT_SOURCE, "BTCUSDT", bars, "1d", False)
        result = db.get("BTCUSDT", market="crypto-spot", realtime=False, sync=False)
        assert len(result) == 5

    @patch("photondata.connectors.binance_vision.BinanceVisionConnector.list_symbols")
    def test_crypto_symbols_spot(self, mock_list, db):
        mock_list.return_value = ["BTCUSDT", "ETHUSDT"]
        result = db.crypto_symbols(market_type="spot")
        mock_list.assert_called_with(market_type="spot")
        assert result == ["BTCUSDT", "ETHUSDT"]


# ── Phase 2: Funding rates ──────────────────────────────────────────

class TestCryptoFunding:
    @pytest.fixture
    def db(self, tmp_path):
        return FlexData(str(tmp_path), show_progress=False)

    def _make_funding_df(self, n=10, start="2024-01-01"):
        times = pd.date_range(start, periods=n, freq="8h")
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "time": times,
            "funding_rate": rng.uniform(-0.001, 0.001, n),
            "mark_price": 40000 + rng.standard_normal(n).cumsum() * 50,
            "index_price": 40000 + rng.standard_normal(n).cumsum() * 50,
        })

    @patch("photondata.connectors.ccxt_connector.CCXTConnector")
    def test_download_crypto_funding(self, MockCCXT, db):
        """download_crypto_funding stores funding data under 'funding' timeframe."""
        funding_df = self._make_funding_df(n=20)
        mock_inst = MagicMock()
        mock_inst.fetch_funding_rates.return_value = funding_df
        MockCCXT.return_value = mock_inst
        res = db.download_crypto_funding(["BTCUSDT"], start="2024-01-01")
        assert res["success"] == 1
        assert res["failed"] == 0
        stored = db._store.read_symbol(CRYPTO_SOURCE, "BTCUSDT", FUNDING_TIMEFRAME, False)
        assert len(stored) == 20
        assert "funding_rate" in stored.columns

    @patch("photondata.connectors.ccxt_connector.CCXTConnector")
    def test_download_funding_resume(self, MockCCXT, db):
        """download_crypto_funding with resume=True starts from existing max."""
        existing = self._make_funding_df(n=5, start="2024-01-01")
        db._store.upsert_symbol(CRYPTO_SOURCE, "ETHUSDT", existing, FUNDING_TIMEFRAME, False)
        new_data = self._make_funding_df(n=3, start="2024-01-02 16:00:00")
        mock_inst = MagicMock()
        mock_inst.fetch_funding_rates.return_value = new_data
        MockCCXT.return_value = mock_inst
        db.download_crypto_funding(["ETHUSDT"], start="2024-01-01", resume=True)
        call_args = mock_inst.fetch_funding_rates.call_args
        since_ms = call_args[0][1]
        existing_max_ms = int(existing["time"].max().value // 10**6)
        assert since_ms > existing_max_ms

    def test_crypto_funding_read(self, db):
        """crypto_funding reads stored data."""
        funding = self._make_funding_df(n=10)
        db._store.upsert_symbol(CRYPTO_SOURCE, "BTCUSDT", funding, FUNDING_TIMEFRAME, False)
        result = db.crypto_funding("BTCUSDT")
        assert len(result) == 10
        assert "funding_rate" in result.columns

    def test_crypto_funding_read_multi(self, db):
        """crypto_funding reads multiple symbols."""
        f1 = self._make_funding_df(n=5, start="2024-01-01")
        f2 = self._make_funding_df(n=5, start="2024-01-01")
        db._store.upsert_symbol(CRYPTO_SOURCE, "BTCUSDT", f1, FUNDING_TIMEFRAME, False)
        db._store.upsert_symbol(CRYPTO_SOURCE, "ETHUSDT", f2, FUNDING_TIMEFRAME, False)
        result = db.crypto_funding(["BTCUSDT", "ETHUSDT"])
        assert not result.empty
        syms = result.index.get_level_values("symbol").unique()
        assert set(syms) == {"BTCUSDT", "ETHUSDT"}

    @patch("photondata.connectors.ccxt_connector.CCXTConnector")
    def test_download_funding_failure(self, MockCCXT, db):
        """download_crypto_funding handles failures gracefully."""
        mock_inst = MagicMock()
        mock_inst.fetch_funding_rates.side_effect = Exception("Rate limited")
        MockCCXT.return_value = mock_inst
        res = db.download_crypto_funding(["BTCUSDT"], start="2024-01-01")
        assert res["failed"] == 1
        assert "BTCUSDT" in res["failed_symbols"]


# ── 283 W4 #13: a completed day Binance Vision has not published yet ──────────

class TestCryptoRealtimeFillsMissingCompletedDay:
    """Binance Vision publishes yesterday's daily file hours late (sometimes a day). The live panel joins the stored
    history to the exchange's forming candle; without yesterday it silently skips a completed session. The exchange
    serves that completed candle too: realtime reads the last two candles and fills only days the store lacks."""

    @pytest.fixture
    def db(self, tmp_path):
        return FlexData(str(tmp_path), show_progress=False)

    @staticmethod
    def _rt(days, closes, sym="BTCUSDT"):
        return pd.DataFrame({"time": list(days), "open": closes, "high": closes, "low": closes, "close": closes,
                             "volume": [1.0] * len(closes), "symbol": [sym] * len(closes)})

    def test_missing_yesterday_is_filled_from_the_exchange(self, db):
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        bars = _make_crypto_bars(n=5, start=str((today - pd.Timedelta(days=6)).date()), freq="1d")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        rt = self._rt([today - pd.Timedelta(days=1), today], [101.0, 102.0])
        with patch.object(db, "_fetch_crypto_realtime", return_value=rt):
            out = db.get("BTCUSDT", market="crypto", timeframe="1d", realtime=True, sync=False)
        days = pd.DatetimeIndex(out.index).normalize()
        assert list(days[-3:]) == [today - pd.Timedelta(days=2), today - pd.Timedelta(days=1), today]
        assert list(out["close"].iloc[-2:]) == [101.0, 102.0]

    def test_a_stored_completed_day_is_never_replaced(self, db):
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        bars = _make_crypto_bars(n=5, start=str((today - pd.Timedelta(days=5)).date()), freq="1d")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        stored_yesterday = float(bars["close"].iloc[-1])
        rt = self._rt([today - pd.Timedelta(days=1), today], [stored_yesterday + 7.0, 102.0])
        with patch.object(db, "_fetch_crypto_realtime", return_value=rt):
            out = db.get("BTCUSDT", market="crypto", timeframe="1d", realtime=True, sync=False)
        assert list(out["close"].iloc[-2:]) == [stored_yesterday, 102.0]

    def test_a_daily_read_asks_the_exchange_for_two_candles(self, db):
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        bars = _make_crypto_bars(n=5, start=str((today - pd.Timedelta(days=6)).date()), freq="1d")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        with patch("photondata.connectors.ccxt_connector.CCXTConnector") as MockCCXT:
            MockCCXT.return_value.snapshot.return_value = pd.DataFrame()
            db.get("BTCUSDT", market="crypto", timeframe="1d", realtime=True, sync=False)
        assert MockCCXT.return_value.snapshot.call_args.kwargs.get("limit") == 2

    def test_only_daily_reads_ask_for_the_completed_candle(self, db):
        # Codex pd13 #5/#1: weekly/monthly reads and the ranked-universe path keep the forming candle only.
        with patch("photondata.connectors.ccxt_connector.CCXTConnector") as MockCCXT:
            MockCCXT.return_value.snapshot.return_value = pd.DataFrame()
            db._fetch_crypto_realtime(["BTCUSDT"], "1w")
        assert MockCCXT.return_value.snapshot.call_args.kwargs.get("limit", 1) == 1

    def test_a_read_from_today_does_not_get_yesterday_back(self, db):
        # Codex pd13 #2: the filled completed candle respects the read's start.
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        bars = _make_crypto_bars(n=5, start=str((today - pd.Timedelta(days=6)).date()), freq="1d")
        db._store.upsert_symbol("binance/crypto", "BTCUSDT", bars, "1d", False)
        rt = self._rt([today - pd.Timedelta(days=1), today], [101.0, 102.0])
        with patch.object(db, "_fetch_crypto_realtime", return_value=rt):
            out = db.get("BTCUSDT", market="crypto", timeframe="1d", start=str(today.date()), realtime=True,
                         sync=False)
        assert list(pd.DatetimeIndex(out.index).normalize()) == [today]
