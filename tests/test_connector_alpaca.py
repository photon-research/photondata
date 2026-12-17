"""Tests for AlpacaConnector behavior (no network)."""
from __future__ import annotations
import logging

import pandas as pd
import pytest
from unittest.mock import MagicMock, patch
from photondata.connectors.alpaca import AlpacaConnector, _resolve_timeframe, _is_intraday



def _pin_session_clock(monkeypatch, when="2024-01-03 12:00:00"):
    """Freeze pd.Timestamp.now at a regular-session time (Wednesday, noon ET)."""
    import pandas as pd

    fixed = pd.Timestamp(when, tz="US/Eastern")

    def _fake_now(tz=None):
        return fixed.tz_localize(None) if tz is None else fixed.tz_convert(tz)

    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))

def _make_mock_barset(rows: list[dict], symbol: str = "AAPL"):
    barset = MagicMock()
    if not rows:
        barset.df = pd.DataFrame()
        return barset
    df = pd.DataFrame(rows).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["symbol"] = symbol
    df = df.set_index(["symbol", "timestamp"]).sort_index()
    barset.df = df
    return barset


def _make_mock_barset_multi(data: dict[str, list[dict]]):
    """Create a mock BarSet with MultiIndex (symbol, timestamp) for multiple symbols."""
    barset = MagicMock()
    frames = []
    for sym, rows in data.items():
        if not rows:
            continue
        df = pd.DataFrame(rows).copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["symbol"] = sym
        frames.append(df)
    if not frames:
        barset.df = pd.DataFrame()
        return barset
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.set_index(["symbol", "timestamp"]).sort_index()
    barset.df = combined
    return barset


def _bar_row(ts: str, px: float = 100.0) -> dict:
    return {"timestamp": ts, "open": px, "high": px + 1, "low": px - 1,
            "close": px, "volume": 1000.0, "trade_count": 10, "vwap": px}


class TestTimeframeHelpers:
    def test_resolve_timeframe(self):
        tf = _resolve_timeframe("1d")
        assert tf.amount == 1
        assert tf.unit.name == "Day"
        tf = _resolve_timeframe("5m")
        assert tf.amount == 5
        assert tf.unit.name == "Minute"
        tf = _resolve_timeframe("2h")
        assert tf.amount == 2
        assert tf.unit.name == "Hour"
        tf = _resolve_timeframe("3mo")
        assert tf.amount == 3
        assert tf.unit.name == "Month"

    def test_resolve_timeframe_invalid(self):
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            _resolve_timeframe("bad")

    def test_is_intraday(self):
        assert _is_intraday("1m") is True
        assert _is_intraday("4h") is True
        assert _is_intraday("1d") is False
        assert _is_intraday("1w") is False
        assert _is_intraday("1mo") is False


class TestDownloadBars:
    def test_download_bars_returns_expected_schema(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        c._data_client.get_stock_bars.return_value = _make_mock_barset([{
            "timestamp": "2024-01-02T05:00:00Z",
            "open": 100.0,
            "high": 101.0,
            "low": 99.5,
            "close": 100.5,
            "volume": 1234.0,
            "trade_count": 50,
            "vwap": 100.3,
        }])
        df = c.download_bars("AAPL", "1d", "2024-01-01", "2024-01-03", adjusted=True)
        assert not df.empty
        assert list(df.columns)[:9] == ["time", "symbol", "open", "high", "low", "close", "volume", "vwap", "cnt"]
        assert (df["symbol"] == "AAPL").all()
        assert df["time"].iloc[0] == pd.Timestamp("2024-01-02")
        req = c._data_client.get_stock_bars.call_args[0][0]
        from alpaca.data.enums import Adjustment
        assert req.adjustment == Adjustment.ALL

    def test_download_bars_adjusted_false_uses_raw(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        c._data_client.get_stock_bars.return_value = _make_mock_barset([])
        c.download_bars("AAPL", "1d", "2024-01-01", "2024-01-03", adjusted=False)
        req = c._data_client.get_stock_bars.call_args[0][0]
        from alpaca.data.enums import Adjustment
        assert req.adjustment == Adjustment.RAW

    def test_download_bars_intraday_rth_filter(self):
        c = AlpacaConnector(api_key="x", secret_key="y", filter_us_regular_hours=True)
        c._data_client = MagicMock()
        c._data_client.get_stock_bars.return_value = _make_mock_barset([
            {
                "timestamp": "2024-01-02T13:00:00Z",
                "open": 100.0,
                "high": 100.2,
                "low": 99.9,
                "close": 100.1,
                "volume": 1.0,
                "trade_count": 1,
                "vwap": 100.1,
            },
            {
                "timestamp": "2024-01-02T14:30:00Z",
                "open": 101.0,
                "high": 101.2,
                "low": 100.9,
                "close": 101.1,
                "volume": 2.0,
                "trade_count": 2,
                "vwap": 101.1,
            },
        ])
        df = c.download_bars("AAPL", "1m", "2024-01-02", "2024-01-02", adjusted=False)
        assert len(df) == 1
        assert df["time"].iloc[0] == pd.Timestamp("2024-01-02 14:30:00")

    def test_download_bars_empty_on_error(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        c._data_client.get_stock_bars.side_effect = RuntimeError("boom")
        df = c.download_bars("AAPL", "1d", "2024-01-01", "2024-01-03", adjusted=True)
        assert df.empty
        assert df.attrs["_flexdata_failed_symbols"] == {
            "AAPL": "RuntimeError: boom"
        }

    def test_multi_batch_failure_marks_only_failed_chunk_and_keeps_healthy_rows(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        healthy = _make_mock_barset_multi({
            "AAPL": [{
                "timestamp": "2024-01-02T21:00:00Z", "open": 100.0,
                "high": 101.0, "low": 99.0, "close": 100.5,
                "volume": 1000.0,
            }]
        })
        c._data_client.get_stock_bars.side_effect = [healthy, RuntimeError("timeout")]

        result = c.download_bars_multi(
            ["AAPL", "MSFT"], "1d", "2024-01-01", "2024-01-03",
            adjusted=True, batch_size=1,
        )

        assert set(result["symbol"]) == {"AAPL"}
        assert result.attrs["_flexdata_failed_symbols"] == {
            "MSFT": "RuntimeError: timeout"
        }

    def test_download_bars_intraday_date_only_expands_end(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        c._data_client.get_stock_bars.return_value = _make_mock_barset([])
        c.download_bars("AAPL", "5m", "2024-06-03", "2024-06-03", adjusted=False)
        req = c._data_client.get_stock_bars.call_args[0][0]
        assert pd.Timestamp(req.end) == pd.Timestamp("2024-06-04 03:59:59")

    def test_download_bars_daily_date_only_end_is_inclusive(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        c._data_client.get_stock_bars.return_value = _make_mock_barset([])
        c.download_bars("AAPL", "1d", "2024-06-03", "2024-06-03", adjusted=False)
        req = c._data_client.get_stock_bars.call_args[0][0]
        # Alpaca includes a bar stamped exactly at end, so the request stops one second short.
        assert pd.Timestamp(req.end) == pd.Timestamp("2024-06-04 03:59:59")

    def test_download_bars_exact_timestamp_end_is_exclusive(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        c._data_client.get_stock_bars.return_value = _make_mock_barset([])
        end = pd.Timestamp("2024-06-03 15:30:00")
        c.download_bars("AAPL", "5m", "2024-06-03 15:00:00", str(end), adjusted=False)
        req = c._data_client.get_stock_bars.call_args[0][0]
        assert pd.Timestamp(req.end) == pd.Timestamp("2024-06-03 19:29:59")
        assert pd.Timestamp(req.start) == pd.Timestamp("2024-06-03 19:00")
        serialized = req.to_request_fields()
        assert serialized["end"] == "2024-06-03T19:29:59+00:00"


class TestSnapshot:
    def test_snapshot_happy_path(self, monkeypatch):
        c = AlpacaConnector(api_key="x", secret_key="y")
        fixed_now = pd.Timestamp("2024-01-02 12:00:00", tz="US/Eastern")

        def _fake_now(tz=None):
            if tz is None:
                return fixed_now.tz_localize(None)
            return fixed_now.tz_convert(tz)

        monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))
        snap = MagicMock()
        bar = MagicMock()
        bar.open = 100.0
        bar.high = 101.0
        bar.low = 99.0
        bar.close = 100.5
        bar.volume = 1000.0
        bar.vwap = 100.4
        bar.trade_count = 123
        bar.timestamp = pd.Timestamp("2024-01-02 21:00:00", tz="UTC")
        snap.daily_bar = bar
        c._data_client = MagicMock()
        c._data_client.get_stock_snapshot.return_value = {"AAPL": snap}
        df = c.snapshot(["AAPL"])
        assert len(df) == 1
        assert df.iloc[0]["symbol"] == "AAPL"
        assert df.iloc[0]["time"] == pd.Timestamp("2024-01-02")

    def test_snapshot_drops_only_stale_vendor_bar(self, monkeypatch):
        c = AlpacaConnector(api_key="x", secret_key="y")
        fixed_now = pd.Timestamp("2024-01-03 12:00:00", tz="US/Eastern")

        monkeypatch.setattr(
            pd.Timestamp, "now",
            staticmethod(lambda tz=None: fixed_now if tz else fixed_now.tz_localize(None)),
        )
        stale = MagicMock()
        stale.daily_bar = MagicMock(
            open=100.0, high=101.0, low=99.0, close=100.5,
            volume=1000.0, vwap=100.4, trade_count=123,
            timestamp=pd.Timestamp("2024-01-02 21:00:00", tz="UTC"),
        )
        fresh = MagicMock()
        fresh.daily_bar = MagicMock(
            open=200.0, high=201.0, low=199.0, close=200.5,
            volume=2000.0, vwap=200.4, trade_count=223,
            timestamp=pd.Timestamp("2024-01-03 21:00:00", tz="UTC"),
        )
        c._data_client = MagicMock()
        c._data_client.get_stock_snapshot.return_value = {
            "AAPL": stale, "MSFT": fresh,
        }

        result = c.snapshot(["AAPL", "MSFT"])

        assert result["symbol"].tolist() == ["MSFT"]
        assert result.attrs["_flexdata_failed_symbols"] == {
            "AAPL": "stale snapshot bar: vendor session 2024-01-02, expected 2024-01-03"
        }

    def test_snapshot_marks_omitted_and_missing_daily_bar_on_expected_session(
        self, monkeypatch,
    ):
        c = AlpacaConnector(api_key="x", secret_key="y")
        fixed_now = pd.Timestamp("2024-01-03 12:00:00", tz="US/Eastern")
        monkeypatch.setattr(
            pd.Timestamp, "now",
            staticmethod(lambda tz=None: fixed_now if tz else fixed_now.tz_localize(None)),
        )
        healthy = MagicMock()
        healthy.daily_bar = MagicMock(
            open=100.0, high=101.0, low=99.0, close=100.5,
            volume=1000.0, vwap=100.4, trade_count=123,
            timestamp=pd.Timestamp("2024-01-03 21:00:00", tz="UTC"),
        )
        no_daily = MagicMock()
        no_daily.daily_bar = None
        c._data_client = MagicMock()
        c._data_client.get_stock_snapshot.return_value = {
            "AAPL": healthy, "QQQ": no_daily,
        }

        result = c.snapshot(["AAPL", "MSFT", "QQQ"])

        assert result["symbol"].tolist() == ["AAPL"]
        assert result.attrs["_flexdata_failed_symbols"] == {
            "MSFT": "snapshot response omitted requested symbol",
            "QQQ": "snapshot response missing daily_bar",
        }

    def test_snapshot_good_friday_is_successful_noop(self, monkeypatch):
        c = AlpacaConnector(api_key="x", secret_key="y")
        fixed_now = pd.Timestamp("2024-03-29 12:00:00", tz="US/Eastern")
        monkeypatch.setattr(
            pd.Timestamp, "now",
            staticmethod(lambda tz=None: fixed_now if tz else fixed_now.tz_localize(None)),
        )
        c._data_client = MagicMock()
        c._data_client.get_stock_snapshot.side_effect = AssertionError(
            "non-session snapshot should not be requested"
        )

        result = c.snapshot(["AAPL"])

        assert result.empty
        assert "_flexdata_failed_symbols" not in result.attrs
        assert "_flexdata_snapshot_error" not in result.attrs
        c._data_client.get_stock_snapshot.assert_not_called()

    def test_snapshot_weekend_returns_empty(self, monkeypatch):
        c = AlpacaConnector(api_key="x", secret_key="y")
        fixed_now = pd.Timestamp("2024-01-06 12:00:00", tz="US/Eastern")

        def _fake_now(tz=None):
            if tz is None:
                return fixed_now.tz_localize(None)
            return fixed_now.tz_convert(tz)

        monkeypatch.setattr(pd.Timestamp, "now", staticmethod(_fake_now))
        c._data_client = MagicMock()
        c._data_client.get_stock_snapshot.return_value = {}
        assert c.snapshot(["AAPL"]).empty

    def test_snapshot_error_warns_with_type_and_marks_empty_frame(self, caplog, monkeypatch):
        _pin_session_clock(monkeypatch)  # snapshots are skipped outside sessions
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        c._data_client.get_stock_snapshot.side_effect = RuntimeError(
            "feed entitlement denied"
        )

        with caplog.at_level(logging.WARNING, logger="flexdata"):
            result = c.snapshot(["AAPL"])

        assert result.empty
        assert result.attrs["_flexdata_snapshot_error"] == (
            "RuntimeError: feed entitlement denied"
        )
        assert "Alpaca snapshot failed: RuntimeError: feed entitlement denied" in caplog.text


def _live_snap(daily_ts, observed_et=None, *, close=100.0):
    """Snapshot whose minute bar and latest trade were last updated at ``observed_et``."""
    from types import SimpleNamespace
    daily = SimpleNamespace(open=close, high=close, low=close, close=close, volume=1.0,
                            vwap=close, trade_count=1, timestamp=pd.Timestamp(daily_ts, tz="UTC"))
    if observed_et is None:
        return SimpleNamespace(daily_bar=daily, minute_bar=None, latest_trade=None)
    t = pd.Timestamp(observed_et, tz="US/Eastern").tz_convert("UTC")
    return SimpleNamespace(daily_bar=daily,
                           minute_bar=SimpleNamespace(timestamp=t.floor("min")),
                           latest_trade=SimpleNamespace(timestamp=t))


class TestSnapshotObservationFreshness:
    def _snapshot_at(self, monkeypatch, now_et, snaps):
        c = AlpacaConnector(api_key="x", secret_key="y")
        _pin_session_clock(monkeypatch, now_et)
        c._data_client = MagicMock()
        c._data_client.get_stock_snapshot.return_value = snaps
        return c.snapshot(list(snaps))

    def test_quiet_symbol_in_a_fresh_response_keeps_its_last_trade(self, monkeypatch):
        # 2026-11-09: thin ETFs with no print for 30-60 min were dropped from the live close.
        result = self._snapshot_at(monkeypatch, "2024-01-03 15:40:10", {
            "SPY": _live_snap("2024-01-03 05:00", "2024-01-03 15:40:05"),
            "EZJ": _live_snap("2024-01-03 05:00", "2024-01-03 12:23:00"),
        })
        assert result["symbol"].tolist() == ["SPY", "EZJ"]
        assert "_flexdata_failed_symbols" not in result.attrs

    def test_whole_response_older_than_thirty_minutes_is_stale(self, monkeypatch):
        result = self._snapshot_at(monkeypatch, "2024-01-03 15:32:10", {
            "AAPL": _live_snap("2024-01-03 05:00", "2024-01-03 09:31:00"),
            "THINETF": _live_snap("2024-01-03 05:00", "2024-01-03 14:52:10"),
        })
        assert result.empty
        reasons = result.attrs["_flexdata_failed_symbols"]
        assert set(reasons) == {"AAPL", "THINETF"}
        assert reasons["AAPL"].startswith("stale snapshot: newest minute/trade in the response 2024-01-03 14:52:10")

    def test_after_close_snapshot_is_judged_against_the_session_close(self, monkeypatch):
        fresh = self._snapshot_at(monkeypatch, "2024-01-03 17:30:00", {
            "AAPL": _live_snap("2024-01-03 05:00", "2024-01-03 15:40:00"),
            "MSFT": _live_snap("2024-01-03 05:00", "2024-01-03 15:20:00"),
        })
        assert fresh["symbol"].tolist() == ["AAPL", "MSFT"]
        stale = self._snapshot_at(monkeypatch, "2024-01-03 17:30:00", {
            "AAPL": _live_snap("2024-01-03 05:00", "2024-01-03 15:20:00"),
        })
        assert stale.empty
        assert "stale snapshot" in stale.attrs["_flexdata_failed_symbols"]["AAPL"]

    def test_no_print_yet_is_stale_only_without_todays_daily_bar(self, monkeypatch):
        result = self._snapshot_at(monkeypatch, "2024-01-03 10:00:00", {
            "THIN": _live_snap("2024-01-03 05:00", None),
            "OLD": _live_snap("2024-01-02 05:00", None),
        })
        assert result["symbol"].tolist() == ["THIN"]
        assert result.attrs["_flexdata_failed_symbols"] == {
            "OLD": "stale snapshot bar: vendor session 2024-01-02, expected 2024-01-03"}


def test_sdk_clients_send_a_finite_http_timeout():
    import requests
    from photondata.connectors.alpaca import _HTTP_TIMEOUT_SECONDS
    c = AlpacaConnector(api_key="x", secret_key="y")
    for client in (c._get_data_client(), c._get_trading_client()):
        with patch.object(requests.Session, "request", return_value="ok") as sent:
            client._session.request("GET", "https://data.alpaca.markets/v2/x")
        assert sent.call_args.kwargs["timeout"] == _HTTP_TIMEOUT_SECONDS


class TestListSymbols:
    def test_list_symbols_maps_to_ticker_dict(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        a = MagicMock()
        a.symbol = "AAPL"
        a.name = "Apple Inc."
        a.exchange = MagicMock()
        a.exchange.value = "NASDAQ"
        a.tradable = True
        a.status = MagicMock()
        a.status.value = "active"
        c._trading_client = MagicMock()
        c._trading_client.get_all_assets.return_value = [a]
        out = c.list_symbols()
        assert out == [{
            "ticker": "AAPL",
            "name": "Apple Inc.",
            "exchange": "NASDAQ",
            "type": "CS",
            "active": True,
            "tradable": True,
        }]

    def test_list_symbols_on_error_returns_empty(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._trading_client = MagicMock()
        c._trading_client.get_all_assets.side_effect = RuntimeError("bad")
        assert c.list_symbols() == []


class TestDownloadBarsMulti:
    def _make_connector(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        c._data_client = MagicMock()
        return c

    def test_multi_basic(self):
        c = self._make_connector()
        c._data_client.get_stock_bars.return_value = _make_mock_barset_multi({
            "AAPL": [_bar_row("2024-01-02T05:00:00Z", 100)],
            "MSFT": [_bar_row("2024-01-02T05:00:00Z", 200)],
        })
        df = c.download_bars_multi(["AAPL", "MSFT"], "1d", "2024-01-01", "2024-01-03", adjusted=True)
        assert len(df) == 2
        assert set(df["symbol"]) == {"AAPL", "MSFT"}
        expected = ["time", "symbol", "open", "high", "low", "close", "volume", "vwap", "cnt"]
        assert list(df.columns)[:9] == expected

    def test_multi_empty_response(self):
        c = self._make_connector()
        c._data_client.get_stock_bars.return_value = _make_mock_barset_multi({})
        df = c.download_bars_multi(["AAPL"], "1d", "2024-01-01", "2024-01-03", adjusted=True)
        assert df.empty

    def test_multi_partial_symbols(self):
        """Request 3 symbols, only 2 return data — verify only those 2 in output."""
        c = self._make_connector()
        c._data_client.get_stock_bars.return_value = _make_mock_barset_multi({
            "AAPL": [_bar_row("2024-01-02T05:00:00Z")],
            "MSFT": [_bar_row("2024-01-02T05:00:00Z")],
        })
        df = c.download_bars_multi(["AAPL", "MSFT", "GOOG"], "1d", "2024-01-01", "2024-01-03", adjusted=True)
        assert set(df["symbol"]) == {"AAPL", "MSFT"}

    def test_multi_batching(self):
        """5 symbols with batch_size=2 should produce 3 SDK calls."""
        c = self._make_connector()
        syms = ["A", "B", "C", "D", "E"]
        batches = [syms[i:i + 2] for i in range(0, len(syms), 2)]
        call_idx = [0]
        def side_effect(req):
            batch = batches[call_idx[0]]
            call_idx[0] += 1
            return _make_mock_barset_multi({s: [_bar_row("2024-01-02T05:00:00Z")] for s in batch})
        c._data_client.get_stock_bars.side_effect = side_effect
        df = c.download_bars_multi(syms, "1d", "2024-01-01", "2024-01-03", adjusted=True, batch_size=2)
        assert c._data_client.get_stock_bars.call_count == 3
        assert set(df["symbol"]) == set(syms)

    def test_multi_batch_exception(self):
        """First batch raises, second succeeds — verify partial result returned."""
        c = self._make_connector()
        call_idx = [0]
        def side_effect(req):
            call_idx[0] += 1
            if call_idx[0] == 1:
                raise RuntimeError("API error")
            return _make_mock_barset_multi({
                "C": [_bar_row("2024-01-02T05:00:00Z")],
                "D": [_bar_row("2024-01-02T05:00:00Z")],
            })
        c._data_client.get_stock_bars.side_effect = side_effect
        df = c.download_bars_multi(["A", "B", "C", "D"], "1d", "2024-01-01", "2024-01-03", adjusted=True, batch_size=2)
        assert not df.empty
        assert set(df["symbol"]) == {"C", "D"}

    def test_multi_intraday_date_expansion(self):
        """Intraday + date-only end should expand end by 1 day."""
        c = self._make_connector()
        c._data_client.get_stock_bars.return_value = _make_mock_barset_multi({})
        c.download_bars_multi(["AAPL"], "5m", "2024-06-03", "2024-06-03", adjusted=False)
        req = c._data_client.get_stock_bars.call_args[0][0]
        assert pd.Timestamp(req.end) == pd.Timestamp("2024-06-04 03:59:59")

    def test_multi_daily_date_only_end_is_inclusive(self):
        c = self._make_connector()
        c._data_client.get_stock_bars.return_value = _make_mock_barset_multi({})
        c.download_bars_multi(["AAPL"], "1d", "2024-06-03", "2024-06-03", adjusted=False)
        req = c._data_client.get_stock_bars.call_args[0][0]
        assert pd.Timestamp(req.end) == pd.Timestamp("2024-06-04 03:59:59")

    def test_multi_exact_timestamp_end_is_exclusive(self):
        c = self._make_connector()
        c._data_client.get_stock_bars.return_value = _make_mock_barset_multi({})
        end = pd.Timestamp("2024-06-03 15:30:00")
        c.download_bars_multi(
            ["AAPL"], "5m", "2024-06-03 15:00:00", end.isoformat(), adjusted=False,
        )
        req = c._data_client.get_stock_bars.call_args[0][0]
        assert pd.Timestamp(req.end) == pd.Timestamp("2024-06-03 19:29:59")


class TestAuctionDelegation:
    def test_download_auction_events_multi_delegates(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        expected = (pd.DataFrame(), ["AAPL"])
        with patch("photondata.connectors.alpaca_auctions.download_auction_events_multi", return_value=expected) as delegated:
            out = c.download_auction_events_multi(["AAPL"], "2024-01-02", "2024-01-03")
        delegated.assert_called_once()
        assert out == expected

    def test_download_primary_auction_daily_delegates(self):
        c = AlpacaConnector(api_key="x", secret_key="y")
        expected = {"daily": pd.DataFrame(), "processed_symbols": ["AAPL"], "coverage_updates": {"AAPL": "2024-01-03"}}
        with patch("photondata.connectors.alpaca_auctions.download_primary_auction_daily", return_value=expected) as delegated:
            out = c.download_primary_auction_daily(["AAPL"], "2024-01-02", "2024-01-03")
        delegated.assert_called_once()
        assert out == expected


def test_registry_has_alpaca():
    from photondata.connectors import _ensure_registered, _REGISTRY
    _ensure_registered()
    assert "alpaca" in _REGISTRY
    from photondata.connectors.alpaca import AlpacaConnector as A
    assert _REGISTRY["alpaca"] is A


def test_get_connector_with_config_passes_kwargs():
    from photondata.connectors import get_connector_with_config
    c = get_connector_with_config("alpaca", cache={}, api_key="k1", secret_key="s1", feed="iex")
    assert c.api_key == "k1"
    assert c.feed == "iex"


class TestFlexDataIntegration:
    def test_download_daily_via_flexdata(self, tmp_path, monkeypatch):
        from photondata.core import FlexData
        db = FlexData(str(tmp_path), show_progress=False)
        c = db._get_connector("alpaca")

        def _fake_download(sym, tf, start, end, adjusted):
            px = 101.0 if adjusted else 100.0
            return pd.DataFrame({
                "time": [pd.Timestamp("2024-01-02")],
                "symbol": [sym],
                "open": [99.0],
                "high": [102.0],
                "low": [98.0],
                "close": [px],
                "volume": [1000.0],
                "vwap": [100.5],
                "cnt": [50],
            })

        monkeypatch.setattr(c, "download_bars", _fake_download)
        result = db.download("AAPL", source="alpaca", start="2024-01-01", end="2024-01-03", timeframe="1d")
        assert result["success"] == 1
        adj = db.get("AAPL", source="alpaca", adjusted=True, sync=False, realtime=False)
        raw = db.get("AAPL", source="alpaca", adjusted=False, sync=False, realtime=False)
        assert adj.iloc[0]["close"] == 101.0
        assert raw.iloc[0]["close"] == 100.0

    def test_realtime_snapshot_via_flexdata(self, tmp_path, monkeypatch):
        from photondata.core import FlexData
        db = FlexData(str(tmp_path), show_progress=False)
        c = db._get_connector("alpaca")
        monkeypatch.setattr(c, "snapshot", lambda syms: pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02")],
            "symbol": ["AAPL"],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [1000.0],
        }))
        out = db._fetch_realtime_candle("alpaca", ["AAPL"], None)
        assert len(out) == 1
        assert out.iloc[0]["symbol"] == "AAPL"


def test_recent_intraday_request_does_not_override_feed():
    c = AlpacaConnector(api_key="x", secret_key="y")
    c._data_client = MagicMock()
    c._data_client.get_stock_bars.return_value = _make_mock_barset([])
    now = pd.Timestamp.now(tz="UTC")

    c.download_bars(
        "SPY", "1m", str(now - pd.Timedelta(minutes=5)), str(now), adjusted=False,
    )

    req = c._data_client.get_stock_bars.call_args[0][0]
    assert req.feed is None


def test_recent_intraday_request_preserves_explicit_sip_feed():
    c = AlpacaConnector(api_key="x", secret_key="y", feed="sip")
    c._data_client = MagicMock()
    c._data_client.get_stock_bars.return_value = _make_mock_barset([])
    now = pd.Timestamp.now(tz="UTC")

    c.download_bars(
        "SPY", "1m", str(now - pd.Timedelta(minutes=5)), str(now), adjusted=False,
    )

    from alpaca.data.enums import DataFeed
    req = c._data_client.get_stock_bars.call_args[0][0]
    assert req.feed == DataFeed.SIP


def test_snapshot_isolates_invalid_symbols_and_retries(monkeypatch):
    import pandas as pd
    _pin_session_clock(monkeypatch)  # snapshots are skipped outside sessions
    from types import SimpleNamespace
    from photondata.connectors.alpaca import AlpacaConnector

    calls = []

    class _Client:
        def get_stock_snapshot(self, request):
            batch = list(request.symbol_or_symbols)
            calls.append(tuple(batch))
            for bad in ("VIX3M", "SKEW"):
                if bad in batch:
                    raise RuntimeError(
                        '{"message":"code=400, message=invalid symbol: %s"}' % bad
                    )
            bar = SimpleNamespace(
                open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0,
                timestamp=pd.Timestamp.now("US/Eastern").tz_convert("UTC"),
            )
            return {s: SimpleNamespace(daily_bar=bar) for s in batch}

    conn = AlpacaConnector.__new__(AlpacaConnector)
    conn.feed = None
    conn._data_client = _Client()
    conn._get_data_client = lambda: conn._data_client

    out = conn.snapshot(["SPY", "VIX3M", "QQQ", "SKEW"])

    assert len(calls) == 3            # two invalid-symbol retries, then success
    assert set(out["symbol"]) == {"SPY", "QQQ"}
    assert "_flexdata_snapshot_error" not in out.attrs


class _CountingBarset:
    """A BarSet whose ``df`` is rebuilt on each access, like alpaca-py's."""

    def __init__(self, frame):
        self._frame, self.reads = frame, 0

    @property
    def df(self):
        self.reads += 1
        return self._frame.copy()


def test_multi_download_reads_the_barset_frame_once_per_batch():
    symbols = [f"S{i}" for i in range(30)]
    frame = _make_mock_barset_multi({
        sym: [_bar_row("2024-01-02T05:00:00Z", 100 + i), _bar_row("2024-01-03T05:00:00Z", 101 + i)]
        for i, sym in enumerate(symbols)
    }).df
    barset = _CountingBarset(frame)
    c = AlpacaConnector(api_key="x", secret_key="y")
    c._data_client = MagicMock()
    c._data_client.get_stock_bars.return_value = barset

    result = c.download_bars_multi(symbols, "1d", "2024-01-01", "2024-01-03", adjusted=True)

    assert barset.reads == 1
    expected = pd.concat(
        [c._barset_to_df(_CountingBarset(frame), symbol=sym, timeframe="1d") for sym in sorted(symbols)],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(result, expected)
