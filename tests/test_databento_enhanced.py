"""Tests for Databento BBO-1m enhanced candles (Phase 2)."""
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock


def _make_fake_bbo_df(symbols, n_bars=5):
    """Fake Databento bbo-1m DataFrame."""
    rows = []
    base = pd.Timestamp("2026-03-30 14:30:00", tz="UTC")
    for sym in symbols:
        for i in range(n_bars):
            rows.append({
                "ts_event": base + pd.Timedelta(minutes=i),
                "symbol": sym,
                "bid_px_00": 99.5 + i * 0.1,
                "ask_px_00": 100.5 + i * 0.1,
                "bid_sz_00": 100 + i * 10,
                "ask_sz_00": 150 + i * 10,
                "bid_ct_00": 5 + i,
                "ask_ct_00": 8 + i,
            })
    return pd.DataFrame(rows)


class TestDownloadBBO:
    def test_download_bbo_returns_normalized(self):
        from photondata.connectors.databento import DatabentoConnector
        fake_df = _make_fake_bbo_df(["AAPL"])
        mock_data = MagicMock()
        mock_data.to_df.return_value = fake_df.set_index("ts_event")
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            df = conn.download_bbo(["AAPL"], "2026-03-30", "2026-03-30", dataset="XNAS.ITCH")
        assert not df.empty
        expected = ["time", "symbol", "bid_px", "ask_px", "bid_sz", "ask_sz",
                     "bid_ct", "ask_ct", "spread", "mid", "spread_bps"]
        assert list(df.columns) == expected
        assert df["time"].dt.tz is None
        assert (df["spread"] > 0).all()
        assert (df["mid"] > 0).all()

    def test_download_bbo_computed_fields(self):
        from photondata.connectors.databento import DatabentoConnector
        fake_df = pd.DataFrame([{
            "ts_event": pd.Timestamp("2026-03-30 14:30:00", tz="UTC"),
            "symbol": "AAPL",
            "bid_px_00": 99.0, "ask_px_00": 101.0,
            "bid_sz_00": 100, "ask_sz_00": 200,
            "bid_ct_00": 5, "ask_ct_00": 10,
        }])
        mock_data = MagicMock()
        mock_data.to_df.return_value = fake_df.set_index("ts_event")
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            df = conn.download_bbo(["AAPL"], "2026-03-30", "2026-03-30", dataset="XNAS.ITCH")
        assert df["spread"].iloc[0] == pytest.approx(2.0)
        assert df["mid"].iloc[0] == pytest.approx(100.0)
        assert df["spread_bps"].iloc[0] == pytest.approx(200.0)

    def test_download_bbo_uses_bbo_1m_schema(self):
        from photondata.connectors.databento import DatabentoConnector
        mock_data = MagicMock()
        mock_data.to_df.return_value = pd.DataFrame()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            conn.download_bbo(["AAPL"], "2026-03-30", "2026-03-30", dataset="XNAS.ITCH")
            call_kwargs = mock_hist.timeseries.get_range.call_args
            assert call_kwargs.kwargs["schema"] == "bbo-1m"

    def test_download_bbo_empty(self):
        from photondata.connectors.databento import DatabentoConnector
        mock_data = MagicMock()
        mock_data.to_df.return_value = pd.DataFrame()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            df = conn.download_bbo(["AAPL"], "2026-03-30", "2026-03-30")
            assert df.empty


class TestDownloadEnhanced:
    def test_download_with_enhanced_stores_bbo(self, tmp_path):
        from photondata import FlexData
        fake_1m = pd.DataFrame({
            "ts_event": pd.date_range("2026-03-30 14:30", periods=3, freq="1min", tz="UTC"),
            "symbol": "AAPL",
            "open": [100, 101, 102], "high": [101, 102, 103],
            "low": [99, 100, 101], "close": [100.5, 101.5, 102.5],
            "volume": [1000, 2000, 3000],
        }).set_index("ts_event")
        fake_bbo = _make_fake_bbo_df(["AAPL"], n_bars=3).set_index("ts_event")
        fake_1d = pd.DataFrame({
            "time": [pd.Timestamp("2026-03-30")], "symbol": "AAPL",
            "open": [100.0], "high": [103.0], "low": [99.0],
            "close": [102.5], "volume": [6000],
        })
        mock_ohlcv = MagicMock()
        mock_ohlcv.to_df.return_value = fake_1m
        mock_bbo = MagicMock()
        mock_bbo.to_df.return_value = fake_bbo

        with patch("photondata.connectors.databento._import_databento") as mock_db_mod:
            mock_hist = MagicMock()
            def get_range_side_effect(**kwargs):
                if kwargs.get("schema") == "bbo-1m":
                    return mock_bbo
                return mock_ohlcv
            mock_hist.timeseries.get_range.side_effect = get_range_side_effect
            mock_db_mod.return_value.Historical.return_value = mock_hist
            with patch("photondata.connectors.polygon.PolygonConnector.download_bars") as mock_poly:
                mock_poly.return_value = fake_1d
                db = FlexData(str(tmp_path), show_progress=False)
                result = db.download(
                    "AAPL", source="databento", market="equities",
                    timeframe="1m", start="2026-03-30", end="2026-03-30",
                    source_opts={"enhanced": True, "adjustment_source": "polygon"},
                )
        assert result["success"] >= 1
        bbo_path = tmp_path / "databento" / "equities" / "bars" / "1m_bbo" / "raw" / "AAPL.parquet"
        assert bbo_path.exists()


class TestGetEnhanced:
    def _setup_store(self, tmp_path):
        from photondata import FlexData
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        db = FlexData(str(tmp_path), show_progress=False)
        source = DATABENTO_EQUITIES_SOURCE
        times = pd.date_range("2026-03-30 13:30", periods=5, freq="1min")
        bars_1m = pd.DataFrame({
            "time": times, "symbol": "AAPL",
            "open": range(100, 105), "high": range(101, 106),
            "low": range(99, 104), "close": range(100, 105),
            "volume": [1000] * 5,
        })
        db._store.write_symbol(source, "AAPL", bars_1m, "1m", False)
        db._store.set_intraday_time_basis_utc(source)
        bbo = pd.DataFrame({
            "time": times, "symbol": "AAPL",
            "bid_px": [99.5, 100.0, 100.5, 101.0, 101.5],
            "ask_px": [100.5, 101.0, 101.5, 102.0, 102.5],
            "bid_sz": [100] * 5, "ask_sz": [150] * 5,
            "bid_ct": [5] * 5, "ask_ct": [8] * 5,
            "spread": [1.0] * 5, "mid": [100.0, 100.5, 101.0, 101.5, 102.0],
            "spread_bps": [100.0, 99.5, 99.0, 98.5, 98.0],
        })
        db._store.write_symbol(source, "AAPL", bbo, "1m_bbo", False)
        bars_1d = pd.DataFrame({
            "time": [pd.Timestamp("2026-03-30")], "symbol": "AAPL",
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [104.0], "volume": [50000],
        })
        db._store.write_symbol(source, "AAPL", bars_1d, "1d", True)
        db._store.write_symbol(source, "AAPL", bars_1d, "1d", False)
        return db

    def test_get_enhanced_joins_bbo(self, tmp_path):
        db = self._setup_store(tmp_path)
        df = db.get("AAPL", timeframe="1m", source="databento",
                     market="equities", adjusted=False, realtime=False, sync=False,
                     source_opts={"enhanced": True})
        assert not df.empty
        assert "bid_px" in df.columns
        assert "ask_px" in df.columns
        assert "spread" in df.columns
        assert "mid" in df.columns
        assert "spread_bps" in df.columns
        assert len(df) == 5

    def test_get_without_enhanced_no_bbo(self, tmp_path):
        db = self._setup_store(tmp_path)
        df = db.get("AAPL", timeframe="1m", source="databento",
                     market="equities", adjusted=False, realtime=False, sync=False)
        assert "bid_px" not in df.columns

    def test_get_enhanced_adjusted_scales_prices(self, tmp_path):
        """Enhanced columns should be adjusted for splits."""
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        db = self._setup_store(tmp_path)
        source = DATABENTO_EQUITIES_SOURCE
        # Override daily adj with a 2:1 split (adj_close = 52, raw_close = 104)
        bars_1d_adj = pd.DataFrame({
            "time": [pd.Timestamp("2026-03-30")], "symbol": "AAPL",
            "open": [50.0], "high": [52.5], "low": [49.5],
            "close": [52.0], "volume": [100000],
        })
        db._store.write_symbol(source, "AAPL", bars_1d_adj, "1d", True)
        df = db.get("AAPL", timeframe="1m", source="databento",
                     market="equities", adjusted=True, realtime=False, sync=False,
                     source_opts={"enhanced": True})
        # bid_px should be halved (ratio = 52/104 = 0.5)
        assert df["bid_px"].iloc[0] == pytest.approx(99.5 * 0.5, rel=1e-4)
        # bid_sz should be doubled (inverse ratio)
        assert df["bid_sz"].iloc[0] == pytest.approx(100 * 2.0, rel=1e-4)
        # spread_bps should be unchanged (ratio cancels in spread/mid)
        assert df["spread_bps"].iloc[0] == pytest.approx(100.0, rel=1e-2)

    def _setup_multi_store(self, tmp_path):
        from photondata import FlexData
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        db = FlexData(str(tmp_path), show_progress=False)
        source = DATABENTO_EQUITIES_SOURCE
        times = pd.date_range("2026-03-30 13:30", periods=3, freq="1min")
        for sym in ["AAPL", "MSFT"]:
            bars = pd.DataFrame({
                "time": times, "symbol": sym,
                "open": [100, 101, 102], "high": [101, 102, 103],
                "low": [99, 100, 101], "close": [100, 101, 102],
                "volume": [1000] * 3,
            })
            db._store.write_symbol(source, sym, bars, "1m", False)
            bbo = pd.DataFrame({
                "time": times, "symbol": sym,
                "bid_px": [99.5, 100.0, 100.5], "ask_px": [100.5, 101.0, 101.5],
                "bid_sz": [100] * 3, "ask_sz": [150] * 3,
                "bid_ct": [5] * 3, "ask_ct": [8] * 3,
                "spread": [1.0] * 3, "mid": [100.0, 100.5, 101.0],
                "spread_bps": [100.0, 99.5, 99.0],
            })
            db._store.write_symbol(source, sym, bbo, "1m_bbo", False)
            bars_1d = pd.DataFrame({
                "time": [pd.Timestamp("2026-03-30")], "symbol": sym,
                "open": [100.0], "high": [103.0], "low": [99.0],
                "close": [102.0], "volume": [3000],
            })
            db._store.write_symbol(source, sym, bars_1d, "1d", True)
            db._store.write_symbol(source, sym, bars_1d, "1d", False)
        db._store.set_intraday_time_basis_utc(source)
        return db

    def test_get_enhanced_multi_symbol(self, tmp_path):
        db = self._setup_multi_store(tmp_path)
        df = db.get(["AAPL", "MSFT"], timeframe="1m", source="databento",
                     market="equities", adjusted=False, realtime=False, sync=False,
                     source_opts={"enhanced": True}, stack=True)
        assert not df.empty
        assert "bid_px" in df.columns
        assert "spread_bps" in df.columns
        assert set(df.index.get_level_values("symbol").unique()) == {"AAPL", "MSFT"}


class TestLiveCollectorAutoStart:
    def test_ensure_live_collector_creates_collector(self, tmp_path):
        """Auto-start should create and store a LiveCollector."""
        from photondata import FlexData
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        from unittest.mock import patch, MagicMock
        db = FlexData(str(tmp_path), show_progress=False)
        source = DATABENTO_EQUITIES_SOURCE
        assert source not in db._live_collectors
        with patch("photondata.live_collector.LiveCollector") as MockLC, \
             patch("photondata.sessions.is_us_equity_trading_day", return_value=True):
            mock_inst = MagicMock()
            mock_inst.symbols = set()
            mock_inst._thread = None
            mock_inst.is_stale.return_value = False
            mock_inst.get_all_buffers.return_value = pd.DataFrame()
            MockLC.return_value = mock_inst
            mock_conn = MagicMock()
            mock_conn.api_key = "test-key"
            with patch.object(db, "_get_connector", return_value=mock_conn):
                empty_df = pd.DataFrame()
                result = db._ensure_live_collector(source, ["AAPL"], {}, empty_df, "1m")
            mock_inst.start.assert_called_once()
            assert source in db._live_collectors

    def test_ensure_live_collector_skips_non_trading_day(self, tmp_path):
        from photondata import FlexData
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        db = FlexData(str(tmp_path), show_progress=False)
        source = DATABENTO_EQUITIES_SOURCE
        with patch("photondata.sessions.is_us_equity_trading_day", return_value=False):
            empty_df = pd.DataFrame()
            result = db._ensure_live_collector(source, ["AAPL"], {}, empty_df, "1m")
        assert source not in db._live_collectors
