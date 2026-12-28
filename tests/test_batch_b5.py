"""Store-backed regressions from stack-review batch B5 (no network)."""
import io
import zipfile
from unittest.mock import Mock
from urllib.error import HTTPError

import pandas as pd
import pytest

from photondata.core import FlexData


def bars(times):
    return pd.DataFrame({"time": pd.DatetimeIndex(times), "open": 10.,
                         "high": 11., "low": 9., "close": 10., "volume": 100.})


@pytest.fixture
def intraday_db(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    times = ["2024-01-04 14:30", "2024-01-05 14:30", "2024-01-05 14:31"]
    for symbol in ["AAA", "BBB"]:
        db._store.write_symbol("polygon", symbol, bars(times), "1m", False)
    db._store.set_intraday_time_basis_utc("polygon")
    return db


@pytest.mark.parametrize("end,expected", [("2024-01-05", 2),
                                         ("2024-01-05 09:31", 2)])
def test_multi_aggregate_keeps_date_end_and_timestamp_exclusion(intraday_db, end, expected):
    db = intraday_db
    kwargs = dict(start="2024-01-04", end=end, timeframe="5m", adjusted=False,
                  realtime=False, sync=False, source="polygon")
    single = db.get("AAA", **kwargs)
    multi = db.get(["AAA", "BBB"], **kwargs)
    assert len(single) == expected
    pd.testing.assert_frame_equal(single, multi.xs("AAA", level="symbol"), check_freq=False)


def test_reuse_post_filter_keeps_requested_last_day(intraday_db):
    db = intraday_db
    db._store.write_reuse_map("polygon", {"AAA": {
        "current": {"start": "2024-01-04", "name": "current"}, "prior": []}})
    result = db.get(["AAA", "BBB"], start="2024-01-01", end="2024-01-05",
                    timeframe="1m", adjusted=False, sync=False, realtime=False, source="polygon")
    assert result.xs("AAA", level="symbol").index.max() == pd.Timestamp("2024-01-05 09:31")


@pytest.mark.parametrize("market", [None, "futures"])
def test_aggregated_read_reports_corrupt_symbol(intraday_db, monkeypatch, market):
    db = intraday_db
    if market:
        db._store.write_symbol("databento/futures", "AAA", bars(["2024-01-04 14:30"]), "1m", False)
        db._store.set_intraday_time_basis_utc("databento/futures")
    original = db._store.read_symbol
    def read(source, symbol, *args, **kwargs):
        if symbol == "BBB":
            raise OSError("corrupt parquet")
        return original(source, symbol, *args, **kwargs)
    monkeypatch.setattr(db._store, "read_symbol", read)
    result = db.get(["AAA", "BBB"], timeframe="5m", adjusted=False,
                    sync=False, realtime=False, market=market, source="polygon")
    assert result.attrs["_flexdata_failed_symbols"] == {"BBB": "OSError: corrupt parquet"}


@pytest.mark.parametrize("market,now,last", [
    (None, "2026-10-25 10:00", "2026-10-23 19:59"),
    (None, "2026-10-26 08:00", "2026-10-23 19:59"),
    (None, "2026-12-25 10:00", "2026-12-24 17:59"),
    ("futures", "2026-10-25 10:00", "2026-10-23 20:59"),
    ("futures", "2026-10-26 08:00", "2026-10-26 11:59"),
])
def test_closed_session_does_not_sync_repeatedly(tmp_path, monkeypatch, market, now, last):
    db = FlexData(str(tmp_path), show_progress=False)
    symbol = "ES" if market else "AAA"
    source = "databento/futures" if market else "polygon"
    db._store.apply_state_updates(source, [(symbol, "1m", False, "2026-01-01", last)])
    frozen = pd.Timestamp(now, tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: frozen.tz_convert(tz) if tz else frozen.tz_localize(None))
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    update = Mock()
    monkeypatch.setattr(db, "update_futures" if market else "update", update)
    for _ in range(2):
        db._ensure_data([symbol], start=None, end=None, timeframe="1m",
                        source="polygon", market=market, force=False)
    update.assert_not_called()


def test_futures_globex_trade_date_tops_off_once_then_is_fresh(tmp_path, monkeypatch):
    db = FlexData(str(tmp_path), show_progress=False)
    source = "databento/futures"
    db._store.apply_state_updates(source, [("ES", "1m", False, "2026-01-01", "2026-10-25 23:00")])
    frozen = pd.Timestamp("2026-10-26 08:00", tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: frozen.tz_convert(tz) if tz else frozen.tz_localize(None))
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    def update(*args):
        db._store.apply_state_updates(source, [("ES", "1m", False, "2026-01-01", "2026-10-26 11:59")])
    update_mock = Mock(side_effect=update)
    monkeypatch.setattr(db, "update_futures", update_mock)
    for _ in range(2):
        db._ensure_data(["ES"], start=None, end=None, timeframe="1m", source="polygon", market="futures", force=False)
    assert update_mock.call_count == 1


@pytest.mark.parametrize("market", [None, "futures"])
@pytest.mark.parametrize("end", ["2026-10-24", "2026-10-25", pd.Timestamp("2026-10-25 10:00")])
def test_explicit_weekend_sync_end_stops_at_closed_session(tmp_path, monkeypatch, market, end):
    db = FlexData(str(tmp_path), show_progress=False)
    source, symbol = ("databento/futures", "ES") if market else ("polygon", "AAA")
    db._store.apply_state_updates(source, [(symbol, "1m", False, "2026-01-01", "2026-10-23 20:59" if market else "2026-10-23 19:59")])
    frozen = pd.Timestamp("2026-10-25 10:00", tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: frozen.tz_convert(tz) if tz else frozen.tz_localize(None))
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    update = Mock()
    monkeypatch.setattr(db, "update_futures" if market else "update", update)
    for _ in range(2):
        db._ensure_data([symbol], start=None, end=end, timeframe="1m", source="polygon", market=market, force=False)
    update.assert_not_called()


@pytest.mark.parametrize("now,last,fresh,end", [
    ("2026-10-27 08:00", "2026-10-23 20:59", "2026-10-27 11:59", None),
    ("2026-10-26 16:30", "2026-10-26 19:59", "2026-10-26 20:29", None),
    ("2026-10-25 20:00", "2026-10-23 20:59", "2026-10-25 23:59", "2026-10-25"),
    ("2026-10-25 19:00", "2026-10-23 20:59", "2026-10-25 22:59", "2026-10-25"),
    ("2026-10-25 19:00", "2026-10-23 20:59", "2026-10-25 22:59", pd.Timestamp("2026-10-25 19:00")),
    ("2026-10-25 19:00", "2026-10-23 20:59", "2026-10-25 22:59", None),
    ("2026-10-26 08:00", "2026-10-23 20:59", "2026-10-26 11:59", None),
])
def test_futures_freshness_does_not_use_rth_rollover(tmp_path, monkeypatch, now, last, fresh, end):
    db = FlexData(str(tmp_path), show_progress=False)
    source = "databento/futures"
    db._store.apply_state_updates(source, [("ES", "1m", False, "2026-01-01", last)])
    frozen = pd.Timestamp(now, tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: frozen.tz_convert(tz) if tz else frozen.tz_localize(None))
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    def update(*args):
        db._store.apply_state_updates(source, [("ES", "1m", False, "2026-01-01", fresh)])
    update_mock = Mock(side_effect=update)
    monkeypatch.setattr(db, "update_futures", update_mock)
    for _ in range(2):
        db._ensure_data(["ES"], start=None, end=end, timeframe="1m", source="polygon", market="futures", force=False)
    assert update_mock.call_count == 1


@pytest.mark.parametrize("end,last", [
    (pd.Timestamp("2026-10-26 09:33"), "2026-10-26 13:31"),
    (pd.Timestamp("2026-10-26 21:00"), "2026-10-26 13:30"),
])
def test_historical_intraday_end_does_not_allow_live_lag(tmp_path, monkeypatch, end, last):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.apply_state_updates("polygon", [("AAA", "1m", False, "2026-01-01", last)])
    frozen = pd.Timestamp("2026-10-27 12:00", tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: frozen.tz_convert(tz) if tz else frozen.tz_localize(None))
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    update = Mock()
    monkeypatch.setattr(db, "update", update)
    db._ensure_data(["AAA"], start=None, end=end, timeframe="1m", source="polygon", market=None, force=False)
    update.assert_called_once()


def test_daily_symbol_diff_check_is_memoized(tmp_path, monkeypatch):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol("polygon", "AAA", bars(["2026-10-22"]), "1d", True)
    db._store.apply_state_updates("polygon", [("AAA", "1d", True, "2026-10-22", "2026-10-22")])
    connector = Mock()
    connector.download_bars_multi.return_value = pd.DataFrame({"symbol": ["AAA"], "close": [10.]})
    monkeypatch.setattr(db, "_get_connector", lambda *a: connector)
    monkeypatch.setattr(db, "_adj_refresh_target", lambda: pd.Timestamp("2026-10-23"))
    for _ in range(2):
        assert db.refresh_adjusted("polygon", symbols=["AAA"])["polygon"]["refreshed"] == 0
    assert connector.download_bars_multi.call_count == 1


def test_ranked_short_query_uses_full_lookback(tmp_path):
    from tests.test_ranked_universe_cache import _ranked_volume_spec, _seed_daily
    db = FlexData(str(tmp_path), show_progress=False)
    dates = pd.bdate_range("2024-01-02", periods=100)
    _seed_daily(db._store, "polygon", "AAA", dates, volumes=[1000.] * 100)
    _seed_daily(db._store, "polygon", "BBB", dates, volumes=[10.] * 90 + [2000.] * 10)
    spec = _ranked_volume_spec(lag_sessions=1)
    spec["selector"]["metric"].update(lookback=63, agg="mean")
    kw = dict(universe=spec, end=str(dates[-1].date()), source="polygon", sync=False, realtime=False)
    long = db.get(start=str(dates[0].date()), **kw)
    short = db.get(start=str(dates[-2].date()), **kw)
    pd.testing.assert_frame_equal(long.loc[dates[-2]:], short)


@pytest.mark.parametrize("provider", ["polygon", "eodhd"])
@pytest.mark.parametrize("code", [429, 503])
def test_retry_exhaustion_keeps_http_error(monkeypatch, provider, code):
    from photondata.connectors.polygon import PolygonConnector
    from photondata.connectors.eodhd import EodhdConnector
    module = __import__(f"photondata.connectors.{provider}", fromlist=["urlopen"])
    connector = (PolygonConnector if provider == "polygon" else EodhdConnector)(api_key="test", max_retries=1)
    monkeypatch.setattr(module, "urlopen", Mock(side_effect=HTTPError("https://example.invalid", code, "outage", {}, None)))
    monkeypatch.setattr(module.time, "sleep", lambda *a: None)
    with pytest.raises(RuntimeError, match=str(code)):
        connector._request_json("/test")


def test_binance_microsecond_timestamp():
    from photondata.connectors.binance_vision import BinanceVisionConnector
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("bars.csv", "1735689600000000,10,11,9,10,100,1735689659999999,1000,1,50,500,0\n")
    frame = BinanceVisionConnector._parse_zip(buf.getvalue())
    assert frame.time.iloc[0] == pd.Timestamp("2025-01-01")


def test_refresh_cli_returns_failure(monkeypatch):
    import photondata
    from photondata.__main__ import main
    monkeypatch.setattr(photondata, "refresh_adjusted", lambda **kw: {"polygon": {"status": "incomplete", "failed": 1}})
    assert main(["refresh"]) == 1


def test_binance_reports_interior_404_but_not_trailing_404(monkeypatch):
    from photondata.connectors.binance_vision import BinanceVisionConnector
    connector = BinanceVisionConnector()
    monkeypatch.setattr(connector, "_get_available_range", lambda *a: ("2025-01", "2025-01"))
    monkeypatch.setattr(connector, "_split_months_days", lambda *a: ([], ["2025-01-02", "2025-01-03", "2025-01-04"]))
    monkeypatch.setattr(connector, "_get", Mock(side_effect=[FileNotFoundError(), b"ok", FileNotFoundError()]))
    monkeypatch.setattr(connector, "_parse_zip", lambda *a: bars(["2025-01-03"]))
    chunks = list(connector.download_klines_chunked("BTCUSDT", "1d", "2025-01-02", "2025-01-04"))
    failures = [(label, df.attrs["_flexdata_failed_symbols"]) for label, df in chunks
                if df is not None and df.attrs.get("_flexdata_failed_symbols")]
    assert len(failures) == 1
    assert failures[0][0].endswith("2025-01-02")


def test_binance_reports_404_before_a_later_monthly_archive(monkeypatch):
    from photondata.connectors.binance_vision import BinanceVisionConnector
    connector = BinanceVisionConnector()
    monkeypatch.setattr(connector, "_get_available_range", lambda *a: ("2025-01", "2025-02"))
    monkeypatch.setattr(connector, "_get", Mock(side_effect=[FileNotFoundError(), FileNotFoundError(), b"ok"]))
    monkeypatch.setattr(connector, "_parse_zip", lambda *a: bars(["2025-02-28"]))
    chunks = list(connector.download_klines_chunked("BTCUSDT", "1d", "2025-01-31", "2025-02-28"))
    failures = [label for label, df in chunks if df is not None and df.attrs.get("_flexdata_failed_symbols")]
    assert failures == ["BTCUSDT 1d 2025-01-31"]


@pytest.mark.parametrize("empty", [False, True])
def test_futures_update_clears_only_recovered_ranges_and_skips_empty_rebuild(tmp_path, monkeypatch, empty):
    import photondata.connectors.databento as databento
    import photondata.futures as futures
    class Connector:
        def download_1min(self, *args):
            return pd.DataFrame() if empty else bars(["2026-10-23 15:00"])
    monkeypatch.setattr(databento, "DatabentoConnector", Connector)
    db = FlexData(str(tmp_path), show_progress=False)
    db._connectors["databento"] = Connector()
    source = "databento/futures"
    db._store.upsert_symbol(source, "ES", bars(["2026-10-23 14:00"]), "1m", False)
    missing = [["2026-10-22", "2026-10-23"], ["2025-01-01", "2025-01-02"]]
    db._store.write_state(source, {"ES": {"missing_ranges": missing}})
    rebuild = Mock(return_value={})
    monkeypatch.setattr(futures, "rebuild_futures", rebuild)
    result = db.update_futures(["ES"], retries=1)
    assert result["failed"] == 0
    remaining = db._store.read_state(source)["ES"]["missing_ranges"]
    assert remaining == [missing[1]]
    assert rebuild.call_count == (0 if empty else 1)


def test_futures_full_session_aggregation_crosses_midnight(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    times = pd.date_range("2024-01-08 23:00", "2024-01-09 21:59", freq="min")
    db._store.write_symbol("databento/futures", "ES", bars(times), "1m", False)
    db._store.set_intraday_time_basis_utc("databento/futures")
    result = db.get("ES", market="futures", timeframe="4h", session="full",
                    adjusted=False, sync=False, realtime=False)
    assert result.index[0] == pd.Timestamp("2024-01-08 18:00")
    assert result.volume.sum() == 138000.
    assert len(result) == 7  # First/last buckets are partial at the 16:00 session anchor.
    assert result.index[1:3].tolist() == [pd.Timestamp("2024-01-08 20:00"), pd.Timestamp("2024-01-09")]


def test_futures_weekend_cache_ending_thursday_evening_still_updates(tmp_path, monkeypatch):
    # Thursday 19:59 ET is Friday's Globex session; on Sunday most of Friday is still missing.
    db = FlexData(str(tmp_path), show_progress=False)
    source = "databento/futures"
    db._store.apply_state_updates(source, [("ES", "1m", False, "2026-01-01", "2026-10-22 23:59")])
    frozen = pd.Timestamp("2026-10-25 12:00", tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: frozen.tz_convert(tz) if tz else frozen.tz_localize(None))
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    update = Mock()
    monkeypatch.setattr(db, "update_futures", update)
    db._ensure_data(["ES"], start=None, end=None, timeframe="1m", source="polygon", market="futures", force=False)
    update.assert_called_once()


def test_invalid_rename_map_does_not_fail_every_refresh(tmp_path, caplog):
    # One bad stored chain (seen on a live host) must not stop other symbols' adjusted refresh.
    import json
    db = FlexData(str(tmp_path), show_progress=False)
    path = db._store._rename_map_path("eodhd")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"WEKWQ": [
        {"ticker": "WE", "start": None, "end": "2023-11-15"},
        {"ticker": "WEWKQ", "start": "2023-11-16", "end": None},
    ]}))
    assert db._rename_refresh_start("eodhd", "AAPL", connector=None) is None
    assert db._rename_refresh_start("eodhd", "WEKWQ", connector=None) is None
    assert "invalid chain WEKWQ" in caplog.text


def test_explicit_live_end_requires_the_latest_completed_bar(tmp_path, monkeypatch):
    # A decision at 10:15:05 ET needs the 10:14 bar; a cache ending at 10:13 must sync (no extra one-bar lag).
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.apply_state_updates("polygon", [("QQQ", "1m", False, "2026-11-02", "2026-11-06 15:13")])
    frozen = pd.Timestamp("2026-11-06 10:15:05", tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: frozen.tz_convert(tz) if tz else frozen.tz_localize(None))
    monkeypatch.setattr(db, "_has_api_credentials", lambda *a: True)
    update = Mock()
    monkeypatch.setattr(db, "update", update)
    db._ensure_data(["QQQ"], start=None, end=frozen, timeframe="1m", source="polygon", market=None, force=False)
    update.assert_called_once()
    update.reset_mock()
    db._store.apply_state_updates("polygon", [("QQQ", "1m", False, "2026-11-02", "2026-11-06 15:14")])
    db._ensure_data(["QQQ"], start=None, end=frozen, timeframe="1m", source="polygon", market=None, force=False)
    update.assert_not_called()   # the forming 10:15 bar is never chased


def test_bad_chain_elsewhere_keeps_a_valid_symbols_rename_guard(tmp_path):
    import json
    db = FlexData(str(tmp_path), show_progress=False)
    path = db._store._rename_map_path("eodhd")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "WEKWQ": [{"ticker": "WE", "start": None, "end": "2023-11-15"},
                  {"ticker": "WEWKQ", "start": "2023-11-16", "end": None}],
        "META": [{"ticker": "FB", "start": None, "end": "2022-06-08"},
                 {"ticker": "META", "start": "2022-06-09", "end": None}],
    }))
    assert db._rename_refresh_start("eodhd", "META", connector=None) == "2022-06-09"
    assert db._rename_refresh_start("eodhd", "WEKWQ", connector=None) is None
    assert db._rename_refresh_start("alpaca", "META", connector=None) is None   # Alpaca joins renames itself


def test_bad_chain_is_dropped_on_its_own_and_every_reader_keeps_the_valid_chains(tmp_path, caplog):
    # A bad stored chain fails only itself: every rename-map reader sees the valid chains and a warning names it.
    import json
    db = FlexData(str(tmp_path), show_progress=False)
    path = db._store._rename_map_path("alpaca")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "WEKWQ": [{"ticker": "WE", "start": None, "end": "2023-11-15"},
                  {"ticker": "WEWKQ", "start": "2023-11-16", "end": None}],
        "BAD2": [{"ticker": "BAD2", "start": "not-a-date"}],
        "META": [{"ticker": "FB", "start": None, "end": "2022-06-08"},
                 {"ticker": "META", "start": "2022-06-09", "end": None}],
    }))
    assert set(db._store.read_rename_map("alpaca")) == {"META"}
    assert db._store.rename_map_aliases("alpaca") == {"FB"}
    assert db._store.rename_map_canonical_for("alpaca", "META") == "META"
    assert "invalid chain WEKWQ" in caplog.text and "invalid chain BAD2" in caplog.text
    path.write_text("[]")   # an unreadable file as a whole still raises
    with pytest.raises(ValueError):
        db._store.read_rename_map("alpaca")
