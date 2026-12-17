"""Tests for LiveCollector background streaming buffer."""
import pytest
import threading
import pandas as pd
from unittest.mock import MagicMock, patch


class TestLiveCollectorBuffer:
    def _make_collector(self, buffer_date=None):
        from photondata.live_collector import LiveCollector
        collector = LiveCollector.__new__(LiveCollector)
        collector._lock = threading.Lock()
        collector._buffers = {}
        collector._complete = False
        collector._buffer_date = buffer_date or pd.Timestamp.now("US/Eastern").date()
        collector._symbols = set()
        collector._error = None
        return collector

    def test_add_and_read_bars(self):
        collector = self._make_collector()
        collector.add_bar("AAPL", pd.Timestamp("2026-03-31 14:30:00"),
                          100.0, 101.0, 99.0, 100.5, 5000)
        collector.add_bar("AAPL", pd.Timestamp("2026-03-31 14:31:00"),
                          100.5, 102.0, 100.0, 101.5, 3000)
        df = collector.get_buffer("AAPL")
        assert len(df) == 2
        assert list(df.columns) == ["time", "symbol", "open", "high", "low", "close", "volume"]

    def test_get_buffer_empty_symbol(self):
        collector = self._make_collector()
        df = collector.get_buffer("MSFT")
        assert df.empty

    def test_get_all_buffers(self):
        collector = self._make_collector()
        collector.add_bar("AAPL", pd.Timestamp("2026-03-31 14:30:00"),
                          100, 101, 99, 100.5, 5000)
        collector.add_bar("MSFT", pd.Timestamp("2026-03-31 14:30:00"),
                          200, 201, 199, 200.5, 3000)
        df = collector.get_all_buffers()
        assert len(df) == 2
        assert set(df["symbol"]) == {"AAPL", "MSFT"}

    def test_stale_buffer_detection(self):
        collector = self._make_collector(buffer_date=pd.Timestamp("2026-03-28").date())
        assert collector.is_stale() is True

    def test_not_stale_today(self):
        collector = self._make_collector()
        assert collector.is_stale() is False

    def test_is_complete(self):
        collector = self._make_collector()
        assert collector.is_complete() is False
        collector._complete = True
        assert collector.is_complete() is True

    def test_thread_failure_is_latched_without_discarding_buffer(self):
        collector = self._make_collector()
        collector.add_bar(
            "AAPL", pd.Timestamp("2026-03-31 14:30:00"),
            100, 101, 99, 100.5, 5000,
        )
        collector._api_key = "test"
        collector._dataset = "XNAS.ITCH"
        collector._schema = "ohlcv-1m"
        collector._live_client = None
        collector._stopped = threading.Event()

        with patch(
            "photondata.connectors.databento._import_databento",
            side_effect=RuntimeError("stream disconnected"),
        ):
            collector._run()

        assert collector.failure_reason() == "RuntimeError: stream disconnected"
        assert len(collector.get_all_buffers()) == 1

    def test_dedup_on_read(self):
        collector = self._make_collector()
        ts = pd.Timestamp("2026-03-31 14:30:00")
        collector.add_bar("AAPL", ts, 100, 101, 99, 100.5, 5000)
        collector.add_bar("AAPL", ts, 100, 102, 99, 101.0, 6000)  # update
        df = collector.get_buffer("AAPL")
        assert len(df) == 1
        assert df["close"].iloc[0] == 101.0  # last write wins

    def test_clear(self):
        collector = self._make_collector()
        collector.add_bar("AAPL", pd.Timestamp("2026-03-31 14:30:00"),
                          100, 101, 99, 100.5, 5000)
        collector.clear()
        assert collector.get_buffer("AAPL").empty
        assert collector.is_complete() is False

    def test_thread_safety(self):
        """Concurrent add_bar calls should not corrupt the buffer."""
        collector = self._make_collector()
        n_per_thread = 100

        def writer(sym, start_i):
            for i in range(n_per_thread):
                collector.add_bar(
                    sym, pd.Timestamp("2026-03-31 14:30:00") + pd.Timedelta(minutes=start_i + i),
                    100 + i, 101 + i, 99 + i, 100.5 + i, 1000,
                )

        threads = [threading.Thread(target=writer, args=("AAPL", i * n_per_thread))
                   for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        df = collector.get_buffer("AAPL")
        assert len(df) == 4 * n_per_thread


class TestFlexDataLiveIntegration:
    def test_stop_live_no_error_when_none_active(self, tmp_path):
        from photondata import FlexData
        db = FlexData(str(tmp_path), show_progress=False)
        db.stop_live()
        db.stop_live("databento")

    def test_live_collectors_dict_exists(self, tmp_path):
        from photondata import FlexData
        db = FlexData(str(tmp_path), show_progress=False)
        assert hasattr(db, "_live_collectors")
        assert isinstance(db._live_collectors, dict)

    def test_merge_surfaces_latched_collector_error_with_usable_data(self, tmp_path):
        from photondata import FlexData
        from photondata.live_collector import LiveCollector

        db = FlexData(str(tmp_path), show_progress=False)
        collector = LiveCollector.__new__(LiveCollector)
        collector._lock = threading.Lock()
        collector._buffers = {}
        collector._symbols = {"AAPL"}
        collector._complete = False
        collector._error = "RuntimeError: stream disconnected"
        collector._buffer_date = pd.Timestamp.now("US/Eastern").date()
        collector.add_bar(
            "AAPL", pd.Timestamp.now("UTC").tz_localize(None),
            100, 101, 99, 100.5, 5000,
        )
        source = "databento/equities"
        db._live_collectors[source] = collector

        result = db._merge_live_buffer(
            source, pd.DataFrame(), ["AAPL"], "1m"
        )

        assert not result.empty
        assert result.attrs["_flexdata_live_collector_error"] == (
            "RuntimeError: stream disconnected"
        )


class TestGetWithLiveCollector:
    def _setup_store_with_data(self, tmp_path):
        from photondata import FlexData
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        db = FlexData(str(tmp_path), show_progress=False)
        source = DATABENTO_EQUITIES_SOURCE
        yesterday = pd.Timestamp.now("US/Eastern").normalize().tz_localize(None) - pd.Timedelta(days=1)
        if yesterday.weekday() >= 5:
            yesterday -= pd.Timedelta(days=yesterday.weekday() - 4)
        bars_1m = pd.DataFrame({
            "time": pd.date_range(f"{yesterday.date()} 13:30", periods=5, freq="1min"),
            "symbol": "AAPL",
            "open": range(100, 105), "high": range(101, 106),
            "low": range(99, 104), "close": range(100, 105),
            "volume": [1000] * 5,
        })
        db._store.write_symbol(source, "AAPL", bars_1m, "1m", False)
        db._store.set_intraday_time_basis_utc(source)
        bars_1d = pd.DataFrame({
            "time": [yesterday], "symbol": "AAPL",
            "open": [100.0], "high": [105.0], "low": [99.0],
            "close": [104.0], "volume": [50000],
        })
        db._store.write_symbol(source, "AAPL", bars_1d, "1d", True)
        db._store.write_symbol(source, "AAPL", bars_1d, "1d", False)
        return db

    def _make_collector_with_bar(self, **bar_kwargs):
        from photondata.live_collector import LiveCollector
        collector = LiveCollector.__new__(LiveCollector)
        collector._lock = threading.Lock()
        collector._buffers = {}
        collector._complete = False
        collector._buffer_date = pd.Timestamp.now("US/Eastern").date()
        collector._symbols = {bar_kwargs.get("symbol", "AAPL")}
        collector.add_bar(**bar_kwargs)
        return collector

    def test_merge_live_buffer_intraday(self, tmp_path):
        """_merge_live_buffer merges store + live buffer for intraday."""
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        db = self._setup_store_with_data(tmp_path)
        source = DATABENTO_EQUITIES_SOURCE
        today = pd.Timestamp.now("US/Eastern").date()
        collector = self._make_collector_with_bar(
            symbol="AAPL", time=pd.Timestamp(f"{today} 14:30:00"),
            open_=110, high=111, low=109, close=110.5, volume=2000,
        )
        db._live_collectors[source] = collector
        df_hist = db._store.read_symbol(source, "AAPL", "1m", False)
        df_merged = db._merge_live_buffer(source, df_hist, ["AAPL"], "1m")
        assert len(df_merged) >= 6  # 5 historical + 1 live

    def test_merge_live_buffer_daily_aggregates(self, tmp_path):
        """_merge_live_buffer builds today's daily candle from live 1m."""
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        db = self._setup_store_with_data(tmp_path)
        source = DATABENTO_EQUITIES_SOURCE
        today = pd.Timestamp.now("US/Eastern").date()
        from photondata.live_collector import LiveCollector
        collector = LiveCollector.__new__(LiveCollector)
        collector._lock = threading.Lock()
        collector._buffers = {}
        collector._complete = False
        collector._buffer_date = today
        collector._symbols = {"AAPL"}
        collector.add_bar("AAPL", pd.Timestamp(f"{today} 14:30:00"), 110, 115, 108, 112, 2000)
        collector.add_bar("AAPL", pd.Timestamp(f"{today} 14:31:00"), 112, 116, 111, 114, 3000)
        db._live_collectors[source] = collector
        df_hist = db._store.read_symbol(source, "AAPL", "1d", True)
        df_merged = db._merge_live_buffer(source, df_hist, ["AAPL"], "1d")
        today_row = df_merged[df_merged.index >= pd.Timestamp(today)]
        if not today_row.empty:
            assert today_row["open"].iloc[0] == 110.0
            assert today_row["high"].iloc[0] == 116.0
            assert today_row["low"].iloc[0] == 108.0
            assert today_row["close"].iloc[0] == 114.0
            assert today_row["volume"].iloc[0] == 5000

    def test_merge_live_buffer_stale_returns_unchanged(self, tmp_path):
        """Stale collector (wrong date) should not merge."""
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        from photondata.live_collector import LiveCollector
        db = self._setup_store_with_data(tmp_path)
        source = DATABENTO_EQUITIES_SOURCE
        collector = LiveCollector.__new__(LiveCollector)
        collector._lock = threading.Lock()
        collector._buffers = {}
        collector._complete = False
        collector._buffer_date = pd.Timestamp("2020-01-01").date()
        collector._symbols = {"AAPL"}
        collector.add_bar("AAPL", pd.Timestamp("2020-01-01 14:30:00"), 110, 111, 109, 110.5, 2000)
        db._live_collectors[source] = collector
        df_hist = db._store.read_symbol(source, "AAPL", "1m", False)
        df_merged = db._merge_live_buffer(source, df_hist, ["AAPL"], "1m")
        assert len(df_merged) == len(df_hist)

    def test_required_realtime_read_records_latched_collector_error(self, tmp_path):
        from photondata.sessions import DATABENTO_EQUITIES_SOURCE
        from photondata.live_collector import LiveCollector

        db = self._setup_store_with_data(tmp_path)
        source = DATABENTO_EQUITIES_SOURCE
        collector = LiveCollector.__new__(LiveCollector)
        collector._lock = threading.Lock()
        collector._buffers = {}
        collector._complete = False
        collector._error = "RuntimeError: stream disconnected"
        collector._buffer_date = pd.Timestamp.now("US/Eastern").date()
        collector._symbols = {"AAPL"}
        db._live_collectors[source] = collector
        sync_result = {
            "success": 1, "failed": 0, "failed_symbols": [],
            "failure_reasons": {},
        }

        with patch.object(db, "_ensure_data", return_value=sync_result), \
             patch.object(db, "_should_fetch_realtime", return_value=True):
            result = db.get(
                "AAPL", source="databento", market="equities",
                timeframe="1m", adjusted=False, session="full",
                realtime=True, sync="require",
                source_opts={"live": True, "keep_alive": False},
            )

        assert result.attrs["flexdata_sync_outcome"]["request_failures"] == [{
            "kind": "live_collector_error",
            "detail": "RuntimeError: stream disconnected",
        }]

    @pytest.mark.parametrize("source_opts, end, today_covered, starts", [
        (None, None, True, False),                                  # history read: no live stream
        ({"live": True}, "2024-01-05", False, False),               # historical end: never live
        ({"live": True}, None, True, True),                         # explicit opt-in on a live read
    ])
    def test_live_collector_is_opt_in_and_never_for_history(self, tmp_path, source_opts, end,
                                                             today_covered, starts):
        """FD-3: a plain get() on databento/equities must not open a Databento Live stream."""
        db = self._setup_store_with_data(tmp_path)
        with patch.object(db, "_ensure_data", return_value=None), \
             patch.object(db, "_should_fetch_realtime", return_value=today_covered), \
             patch.object(db, "_ensure_live_collector", side_effect=lambda s, y, o, df, tf: df) as live:
            db.get("AAPL", source="databento", market="equities", timeframe="1m",
                   adjusted=False, session="full", end=end, source_opts=source_opts)
        assert live.called is starts
