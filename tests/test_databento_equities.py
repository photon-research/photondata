"""Tests for Databento equities connector."""
from datetime import date
from unittest.mock import patch, MagicMock

import pandas as pd


class TestEquitiesConstants:
    def test_equities_dataset_constant(self):
        from photondata.sessions import DATABENTO_EQUITIES_DATASET
        assert DATABENTO_EQUITIES_DATASET == "XNAS.ITCH"

    def test_is_trading_day_weekday(self):
        from photondata.sessions import is_us_equity_trading_day
        assert is_us_equity_trading_day(pd.Timestamp("2026-03-30")) is True

    def test_is_trading_day_weekend(self):
        from photondata.sessions import is_us_equity_trading_day
        assert is_us_equity_trading_day(pd.Timestamp("2026-03-28")) is False

    def test_is_trading_day_holiday(self):
        from photondata.sessions import is_us_equity_trading_day
        assert is_us_equity_trading_day(pd.Timestamp("2025-12-25")) is False


def _make_fake_databento_df(symbols, n_bars=5, schema="ohlcv-1m"):
    """Create a fake DataFrame mimicking Databento to_df() output."""
    rows = []
    base = pd.Timestamp("2026-03-30 14:30:00", tz="UTC")
    for sym in symbols:
        for i in range(n_bars):
            rows.append({
                "ts_event": base + pd.Timedelta(minutes=i),
                "symbol": sym,
                "open": 100.0 + i, "high": 101.0 + i,
                "low": 99.0 + i, "close": 100.5 + i,
                "volume": 1000 * (i + 1),
            })
    return pd.DataFrame(rows)


class TestDatabentoEquitiesConnector:
    def test_download_equities_bars_returns_normalized_df(self):
        from photondata.connectors.databento import DatabentoConnector
        fake_df = _make_fake_databento_df(["AAPL"])
        mock_data = MagicMock()
        mock_data.to_df.return_value = fake_df.set_index("ts_event")
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            df = conn.download_equities_bars(
                ["AAPL"], "2026-03-30", "2026-03-30",
                schema="ohlcv-1m", dataset="XNAS.ITCH",
            )
        assert not df.empty
        assert list(df.columns) == ["time", "symbol", "open", "high", "low", "close", "volume"]
        assert (df["symbol"] == "AAPL").all()
        assert df["time"].dt.tz is None

    def test_download_equities_bars_daily_normalizes_time(self):
        from photondata.connectors.databento import DatabentoConnector
        fake_df = pd.DataFrame([{
            "ts_event": pd.Timestamp("2026-03-30", tz="UTC"),
            "symbol": "AAPL",
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 50000,
        }])
        mock_data = MagicMock()
        mock_data.to_df.return_value = fake_df.set_index("ts_event")
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            df = conn.download_equities_bars(
                ["AAPL"], "2026-03-30", "2026-03-30",
                schema="ohlcv-1d", dataset="XNAS.ITCH",
            )
        assert df["time"].iloc[0] == pd.Timestamp("2026-03-30")
        assert df["time"].iloc[0].hour == 0

    def test_download_equities_bars_empty(self):
        from photondata.connectors.databento import DatabentoConnector
        mock_data = MagicMock()
        mock_data.to_df.return_value = pd.DataFrame()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            df = conn.download_equities_bars(
                ["AAPL"], "2026-03-30", "2026-03-30",
                schema="ohlcv-1m", dataset="XNAS.ITCH",
            )
        assert df.empty

    def test_download_equities_uses_raw_symbol_stype(self):
        from photondata.connectors.databento import DatabentoConnector
        mock_data = MagicMock()
        mock_data.to_df.return_value = pd.DataFrame()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            conn.download_equities_bars(
                ["AAPL", "MSFT"], "2026-03-30", "2026-03-30",
                schema="ohlcv-1m", dataset="XNAS.ITCH",
            )
            call_kwargs = mock_hist.timeseries.get_range.call_args
            assert call_kwargs.kwargs["stype_in"] == "raw_symbol"
            assert call_kwargs.kwargs["symbols"] == ["AAPL", "MSFT"]
            assert call_kwargs.kwargs["dataset"] == "XNAS.ITCH"

    def test_download_equities_translates_only_date_only_end(self):
        from photondata.connectors.databento import DatabentoConnector

        mock_data = MagicMock()
        mock_data.to_df.return_value = pd.DataFrame()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            conn.download_equities_bars(["AAPL"], "2026-03-30", "2026-03-30")
            assert mock_hist.timeseries.get_range.call_args.kwargs["end"] == "2026-03-31"
            conn.download_equities_bars(
                ["AAPL"], "2026-03-30T14:00:00+00:00", "2026-03-30T15:00:00+00:00",
            )
            assert (
                mock_hist.timeseries.get_range.call_args.kwargs["end"]
                == "2026-03-30T15:00:00+00:00"
            )

    def test_download_bbo_translates_only_date_only_end(self):
        from photondata.connectors.databento import DatabentoConnector

        mock_data = MagicMock()
        mock_data.to_df.return_value = pd.DataFrame()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")
            conn.download_bbo(
                ["AAPL"], "2026-03-30T14:00:00+00:00",
                "2026-03-30T15:00:00+00:00",
            )

        assert (
            mock_hist.timeseries.get_range.call_args.kwargs["end"]
            == "2026-03-30T15:00:00+00:00"
        )

    def test_equity_requests_normalize_all_bound_types(self):
        from photondata.connectors.databento import DatabentoConnector

        mock_data = MagicMock()
        mock_data.to_df.return_value = pd.DataFrame()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_hist = MagicMock()
            mock_hist.timeseries.get_range.return_value = mock_data
            mock_db.return_value.Historical.return_value = mock_hist
            conn = DatabentoConnector(api_key="test-key")

            cases = [
                ("2026-03-30", date(2026, 3, 30), "2026-03-30", "2026-03-31"),
                (
                    pd.Timestamp("2026-03-30 09:30"),
                    pd.Timestamp("2026-03-30 16:00"),
                    "2026-03-30T13:30:00+00:00",
                    "2026-03-30T20:00:00+00:00",
                ),
                (
                    pd.Timestamp("2026-03-30 09:30", tz="America/New_York"),
                    pd.Timestamp("2026-03-31 00:00"),
                    "2026-03-30T13:30:00+00:00",
                    "2026-03-31T04:00:00+00:00",
                ),
            ]
            for method_name in ("download_equities_bars", "download_bbo"):
                method = getattr(conn, method_name)
                for start, end, expected_start, expected_end in cases:
                    method(["AAPL"], start, end)
                    kwargs = mock_hist.timeseries.get_range.call_args.kwargs
                    assert kwargs["start"] == expected_start
                    assert kwargs["end"] == expected_end
