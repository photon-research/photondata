import asyncio
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import sys
import threading
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

import photondata as fd
from photondata import sessions
from photondata.connectors import ibkr
from photondata.connectors.ibkr import IbkrConnector, IbkrError, disconnect_all


_NOW = pd.Timestamp("2026-04-15 14:02", tz="UTC")
_DAILY = ("1d", "2024-01-01", "2024-01-03")


class Contract(SimpleNamespace):
    def __init__(self, *, conId=0, primaryExchange="", **kwargs):
        super().__init__(conId=conId, primaryExchange=primaryExchange, **kwargs)


class RequestError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def bar(when="2024-01-02", close=10.5, *, average=10.2, count=12, volume=100):
    when = date.fromisoformat(when) if len(when) == 10 else pd.Timestamp(when)
    return SimpleNamespace(date=when, open=10.0, high=11.0, low=9.0, close=close,
                           volume=volume, average=average, barCount=count)


def detail(symbol, venue, conid, timezone="America/Toronto"):
    return SimpleNamespace(contract=Contract(secType="STK", symbol=symbol, primaryExchange=venue, conId=conid),
                           timeZoneId=timezone)


@pytest.fixture(autouse=True)
def clean_sessions():
    disconnect_all()
    yield
    disconnect_all()


@pytest.fixture
def fake(monkeypatch):
    module = ModuleType("ib_async")
    module.Contract = Contract
    module.RequestError = RequestError
    module.StartupFetchNONE = object()
    module.calls = defaultdict(list)
    module.answers = defaultdict(deque)
    module.threads = set()
    module.instances = []
    in_flight = False

    class IB:
        RaiseRequestErrors = False

        def __init__(self):
            self.connected = False
            module.instances.append(self)

        async def request(self, name, args, default):
            nonlocal in_flight
            assert not in_flight, "IBKR requests overlapped"
            in_flight = True
            try:
                module.threads.add(threading.get_ident())
                module.calls[name].append(args)
                await asyncio.sleep(0.001)
                scripted = module.answers[name]
                answer = scripted.popleft() if scripted else default
                if isinstance(answer, Exception):
                    raise answer
                return answer
            finally:
                in_flight = False

        async def connectAsync(self, host, port, *, clientId, timeout, readonly, fetchFields):
            assert self.RaiseRequestErrors
            await self.request("connect", (host, port, clientId, timeout, readonly, fetchFields), None)
            self.connected = True

        async def reqContractDetailsAsync(self, contract):
            venue = contract.primaryExchange or ("NYSE" if contract.secType == "STK" else "")
            qualified = Contract(**{**vars(contract), "primaryExchange": venue,
                                    "conId": len(module.calls["details"]) + 1})
            details = SimpleNamespace(contract=qualified, timeZoneId="America/New_York")
            return await self.request("details", contract, [details])

        async def reqHeadTimeStampAsync(self, contract, what, rth, formatDate):
            return await self.request("head", (contract, what, rth, formatDate),
                                      pd.Timestamp("2024-01-02 14:30", tz="UTC"))

        async def reqHistoricalDataAsync(self, contract, end, duration, bar_size, what, rth, *, formatDate, timeout):
            return await self.request("history", (contract, end, duration, bar_size, what, rth, formatDate, timeout),
                                      [bar()])

        def isConnected(self):
            return self.connected

        def disconnect(self):
            self.connected = False
            module.calls["disconnect"].append(self)

    module.IB = IB
    monkeypatch.setitem(sys.modules, "ib_async", module)
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(
        lambda tz=None: _NOW.tz_convert(tz) if tz else _NOW.tz_localize(None)))
    return module


def test_us_lookup_and_contract_cache(fake):
    conn = IbkrConnector(request_interval=0)
    fake.answers["details"].append([detail("BRK B", "LSE", 7), detail("BRK B", "NYSE", 8)])
    raw = conn.fetch("brk.b", *_DAILY, adjusted=False)
    adjusted = conn.fetch("BRK.B", *_DAILY)
    query, = fake.calls["details"]
    assert (query.symbol, query.secType, query.exchange, query.currency) == ("BRK B", "STK", "SMART", "USD")
    assert [args[0].conId for args in fake.calls["history"]] == [8, 8]
    assert raw.symbol.tolist() == adjusted.symbol.tolist() == ["BRK.B"]


def test_non_us_lookup_filters_primary_exchange(fake):
    conn = IbkrConnector(exchange="TSE", request_interval=0)
    fake.answers["details"].append([detail("RY", "NYSE", 12), detail("RY", "TSE", 13)])
    df = conn.fetch("RY", *_DAILY)
    query, = fake.calls["details"]
    assert (query.secType, query.exchange, query.primaryExchange, query.currency) == ("STK", "SMART", "TSE", "CAD")
    assert fake.calls["history"][0][0].conId == 13
    assert df.close.tolist() == [10.5]


def test_fx_lookup_and_daily_reply_reuse(fake):
    conn = IbkrConnector(exchange="FX", request_interval=0)
    fake.answers["history"].append([bar(volume=-1)])
    raw = conn.fetch("eurusd", *_DAILY, adjusted=False)
    adj = conn.fetch("EURUSD", *_DAILY)
    query, = fake.calls["details"]
    history, = fake.calls["history"]
    assert (query.secType, query.symbol, query.currency, query.exchange) == ("CASH", "EUR", "USD", "IDEALPRO")
    assert history[4:7] == ("MIDPOINT", 0, 2)
    assert fake.calls["head"][0][1:] == ("MIDPOINT", 0, 2)
    pd.testing.assert_frame_equal(raw, adj)
    assert raw.close.tolist() == [10.5]
    assert raw.volume.isna().all()
    assert {"vwap", "cnt"}.isdisjoint(raw.columns)


def test_daily_request_and_bounds(fake):
    conn = IbkrConnector(request_interval=0)
    fake.answers["head"].append(pd.Timestamp("2026-04-07 13:30Z"))
    bars = [bar("2026-04-06"), bar("2026-04-07"), bar("2026-04-09", average=-1, count=0), bar("2026-04-10")]
    fake.answers["history"].extend([bars, bars])
    raw = conn.fetch("AAPL", "1d", "2026-04-07", "2026-04-09", adjusted=False, rth=False)
    adj = conn.fetch("AAPL", "1d", "2026-04-07", "2026-04-09T04:00:00Z")
    raw_request, adj_request = fake.calls["history"]
    assert raw_request[1:7] == ("", "10 D", "1 day", "TRADES", 1, 2)
    assert adj_request[1:7] == ("", "10 D", "1 day", "ADJUSTED_LAST", 1, 2)
    assert [req[1:] for req in fake.calls["head"]] == [("TRADES", 1, 2)]
    assert raw.time.tolist() == [pd.Timestamp("2026-04-07"), pd.Timestamp("2026-04-09")]
    assert adj.time.tolist() == [pd.Timestamp("2026-04-07")]
    assert raw.iloc[0].vwap == 10.2 and raw.iloc[0].cnt == 12
    assert pd.isna(raw.iloc[1].vwap) and pd.isna(raw.iloc[1].cnt)


def test_daily_truncated_history_fails_fetch_and_store_path(fake):
    conn = IbkrConnector(request_interval=0)
    fake.answers["head"].append(pd.Timestamp("2010-01-04 14:30Z"))
    fake.answers["history"].append([bar("2015-01-02")])
    with pytest.raises(IbkrError, match="2015-01-02.*2010-01-04.*incomplete") as exc:
        conn.fetch("AAPL", "1d", "2012-01-03", "2016-01-04")
    df = conn.download_bars("aapl", "1d", "2012-01-03", "2016-01-04", True)
    assert df.empty
    assert df.attrs == {"_flexdata_failed_symbols": {"AAPL": str(exc.value)}}


def test_daily_drops_unfinished_bars(fake, monkeypatch):
    monkeypatch.setattr(sessions, "last_closed_us_equity_session", lambda now=None: pd.Timestamp("2026-04-13"))
    fake.answers["details"].append([detail("BHP", "ASX", 11, "Australia/Sydney")])
    bars = [bar("2026-04-13"), bar("2026-04-14"), bar("2026-04-15"), bar("2026-04-16")]
    fake.answers["history"].extend([bars, bars])
    non_us = IbkrConnector(exchange="ASX", request_interval=0).fetch("BHP", "1d", "2026-04-13", "2026-04-16")
    us = IbkrConnector(request_interval=0).fetch("AAPL", "1d", "2026-04-13", "2026-04-16")
    # It's already April 16 in Sydney while still April 15 in New York.
    assert non_us.time.tolist() == list(pd.to_datetime(["2026-04-13", "2026-04-14", "2026-04-15"]))
    assert us.time.tolist() == [pd.Timestamp("2026-04-13")]


def test_intraday_walk_respects_head_and_drops_forming_bar(fake):
    conn = IbkrConnector(request_interval=0)
    fake.answers["head"].append(pd.Timestamp("2026-03-26 14:00Z"))
    fake.answers["history"].extend([
        [bar("2026-04-08 14:00Z"), bar("2026-04-15 13:55Z"), bar("2026-04-15 14:00Z")],
        [],
        [bar("2026-03-26 14:00Z"), bar("2026-04-08 14:00Z", close=9.5)],
    ])
    df = conn.fetch("AAPL", "5m", "2026-03-05", "2026-04-15 10:05", rth=True)
    assert [req[1:7] for req in fake.calls["history"]] == [
        ("20260415-14:02:00", "1 W", "5 mins", "TRADES", True, 2),
        ("20260408-14:00:00", "1 W", "5 mins", "TRADES", True, 2),
        ("20260401-14:00:00", "1 W", "5 mins", "TRADES", True, 2),
    ]
    assert fake.calls["head"][0][1:] == ("TRADES", True, 2)
    assert df.time.tolist() == list(pd.to_datetime(["2026-03-26 14:00", "2026-04-08 14:00", "2026-04-15 13:55"]))
    assert df.close.tolist() == [10.5, 9.5, 10.5]


def test_intraday_mid_walk_error_fails_fetch(fake):
    conn = IbkrConnector(request_interval=0)
    fake.answers["history"].extend([[bar("2026-04-08 14:00Z")], RequestError(10197, "competing session")])
    with pytest.raises(IbkrError, match="another session.*10197"):
        conn.fetch("AAPL", "5m", "2026-04-01", "2026-04-15")
    assert [req[1] for req in fake.calls["history"]] == ["20260415-14:02:00", "20260408-14:00:00"]


def test_permission_error_identifies_market(fake):
    conn = IbkrConnector(exchange="TSE", request_interval=0)
    fake.answers["history"].append(RequestError(354, "Not subscribed"))
    with pytest.raises(IbkrError, match="no market data subscription for STK on TSE.*354"):
        conn.fetch("RY", *_DAILY)


def test_hmds_no_data_is_an_empty_frame(fake):
    conn = IbkrConnector(request_interval=0)
    fake.answers["history"].append(RequestError(162, "HMDS query returned no data"))
    df = conn.fetch("AAPL", *_DAILY)
    assert df.empty
    assert df.columns.tolist() == ["time", "symbol", "open", "high", "low", "close", "volume", "vwap", "cnt"]
    assert df.attrs == {}


def test_pacing_error_retries_identical_request(fake, monkeypatch):
    sleeps = []
    real_sleep = asyncio.sleep

    async def sleep(seconds):
        if seconds == 60:
            sleeps.append(seconds)
        else:
            await real_sleep(seconds)

    monkeypatch.setattr(ibkr.asyncio, "sleep", sleep)
    conn = IbkrConnector(request_interval=0)
    fake.answers["history"].extend([RequestError(162, "Historical data request pacing violation"), [bar()]])
    assert conn.fetch("AAPL", *_DAILY).close.tolist() == [10.5]
    first, second = fake.calls["history"]
    assert first == second
    assert sleeps == [60]


def test_empty_reply_after_timeout_is_a_failure(fake, monkeypatch):
    conn = IbkrConnector(request_interval=0, timeout=1.5)
    fake.answers["history"].append([])
    monkeypatch.setattr(ibkr, "monotonic", lambda: 1.5 if fake.calls["history"] else 0.0)
    with pytest.raises(IbkrError, match="request timed out for AAPL"):
        conn.fetch("AAPL", *_DAILY)
    assert fake.calls["history"][0][-1] == 1.5


def test_connect_failure_is_cached_for_all_connectors(fake):
    fake.answers["connect"].append(ConnectionRefusedError("refused"))
    errors = []
    for symbol in ("AAPL", "MSFT"):
        conn = IbkrConnector(host="broker.test", port=4002, request_interval=0)
        with pytest.raises(IbkrError, match="cannot reach TWS or IB Gateway at broker.test:4002") as exc:
            conn.fetch(symbol, *_DAILY)
        errors.append(str(exc.value))
    assert fake.calls["connect"] == [("broker.test", 4002, 992, 20, True, fake.StartupFetchNONE)]
    assert errors[0] == errors[1]


def test_shared_session_serializes_calls_from_four_workers(fake):
    connectors = [IbkrConnector(request_interval=0), IbkrConnector(request_interval=0)]
    ready = threading.Barrier(4)

    def work(i):
        ready.wait(timeout=5)
        return connectors[i % 2].fetch(f"TEST{i}", *_DAILY)

    assert fake.instances == []
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(work, range(4)))
    assert [df.symbol.item() for df in results] == ["TEST0", "TEST1", "TEST2", "TEST3"]
    assert len(fake.calls["connect"]) == len(fake.instances) == len(fake.threads) == 1
    assert threading.get_ident() not in fake.threads
    assert len(fake.calls["history"]) == 4
    disconnect_all()
    assert fake.calls["disconnect"] == fake.instances
    assert not fake.instances[0].isConnected()


def test_intraday_download_fails_without_connecting(fake):
    df = IbkrConnector(request_interval=0).download_bars("aapl", "5m", "2024-01-01", "2024-01-03", True)
    assert df.empty
    assert "ibkr_bars" in df.attrs["_flexdata_failed_symbols"]["AAPL"]
    assert fake.instances == []


def test_core_download_read_and_full_raw_update(fake, tmp_path, monkeypatch):
    db = fd.FlexData(tmp_path, connector_options={"ibkr": {"request_interval": 0}}, show_progress=False)
    raw = [bar("2026-04-06", 10.5), bar("2026-04-10", 10.6)]
    adj = [bar("2026-04-06", 9.5), bar("2026-04-10", 9.6)]
    fake.answers["history"].extend([adj, raw, [bar(close=8.5)], [bar(close=8.6)]])
    assert db.download(["AAPL"], source="ibkr", start="2026-04-06", end="2026-04-10")["success"] == 1
    for adjusted, closes in [(False, [10.5, 10.6]), (True, [9.5, 9.6])]:
        bars = db.get("AAPL", source="ibkr", start="2026-04-06", end="2026-04-10", adjusted=adjusted,
                      sync=False, realtime=False)
        assert bars.close.tolist() == closes

    assert db.download(["RY"], source="ibkr/tse", start="2024-01-01", end="2024-01-03")["success"] == 1
    assert (tmp_path / "ibkr/tse/bars/1d/raw/RY.parquet").exists()
    assert db.get("RY", source="ibkr/tse", start="2024-01-01", end="2024-01-03",
                  adjusted=False, sync=False, realtime=False).close.tolist() == [8.6]
    with pytest.raises(ValueError, match="IBKR intraday bars are not stored; use photondata.ibkr_bars"):
        db.download(["RY"], source="ibkr/tse", timeframe="5m")

    # Expire the reply cache and simulate a split with no newer date in either lane.
    expired = ibkr.monotonic() + 61
    monkeypatch.setattr(ibkr, "monotonic", lambda: expired)
    fake.calls["history"].clear()
    fake.answers["history"].extend([
        [bar("2026-04-06", 4.75), bar("2026-04-10", 4.8)],
        [bar("2026-04-06", 5.25), bar("2026-04-10", 5.3)],
    ])
    assert db.update(["AAPL"], source="ibkr", timeframe="1d")["success"] == 1
    assert [(req[2], req[4]) for req in fake.calls["history"]] == [("11 D", "ADJUSTED_LAST"), ("11 D", "TRADES")]
    for adjusted, closes in [(False, [5.25, 5.3]), (True, [4.75, 4.8])]:
        bars = db.get("AAPL", source="ibkr", start="2026-04-06", end="2026-04-10", adjusted=adjusted,
                      sync=False, realtime=False)
        assert bars.close.tolist() == closes


def test_public_intraday_bars_are_aware_and_never_stored(fake, tmp_path, monkeypatch):
    db = fd.FlexData(tmp_path, connector_options={"ibkr": {"port": 4002, "request_interval": 0}})
    monkeypatch.setattr(fd, "_default", db)
    fake.answers["head"].append(pd.Timestamp("2026-04-10 14:00Z"))
    fake.answers["history"].append([bar("2026-04-10 14:00Z", volume=-1)])
    df = fd.ibkr_bars("EURUSD", timeframe="1h", exchange="FX", start="2026-04-10 10:00", end="2026-04-11")
    assert df.time.tolist() == [pd.Timestamp("2026-04-10 14:00Z")]
    assert df.close.tolist() == [10.5]
    assert fake.calls["connect"][0][1] == 4002
    assert fake.calls["history"][0][2:7] == ("1 M", "1 hour", "MIDPOINT", False, 2)
    assert list(tmp_path.iterdir()) == []


def test_source_less_refresh_skips_ibkr_and_its_exchanges(fake, tmp_path):
    db = fd.FlexData(tmp_path, show_progress=False)
    for source in ("ibkr", "ibkr/tse"):
        directory = tmp_path / source
        directory.mkdir()
        (directory / "state.json").write_text("{}")
    assert db.refresh_adjusted() == {}
    assert fake.instances == []


def test_refused_request_is_not_sent_again_for_the_other_lane(fake):
    conn = IbkrConnector(exchange="FX", request_interval=0)
    fake.answers["history"].append(RequestError(162, "No market data permissions for IDEALPRO CASH"))
    for adjusted in (True, False):
        with pytest.raises(IbkrError, match="no market data subscription for CASH on IDEALPRO"):
            conn.fetch("EURUSD", *_DAILY, adjusted=adjusted)
    assert len(fake.calls["history"]) == 1


def test_reused_reply_from_before_the_close_keeps_the_bar_unfinished(fake, monkeypatch):
    clock = {"now": pd.Timestamp("2026-04-15 19:59:50", tz="UTC")}   # 15:59:50 New York, session open
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(
        lambda tz=None: clock["now"].tz_convert(tz) if tz else clock["now"].tz_localize(None)))
    bars = [bar("2026-04-14"), bar("2026-04-15", close=11.0)]
    fake.answers["history"].append(bars)
    conn = IbkrConnector(request_interval=0)
    before = conn.fetch("AAPL", "1d", "2026-04-14", "2026-04-15", adjusted=False)
    clock["now"] = pd.Timestamp("2026-04-15 20:00:10", tz="UTC")    # after the close, reply reused
    after = conn.fetch("AAPL", "1d", "2026-04-14", "2026-04-15", adjusted=False)
    assert len(fake.calls["history"]) == 1
    assert before.time.tolist() == after.time.tolist() == [pd.Timestamp("2026-04-14")]


def test_daily_timestamp_bounds_are_read_in_new_york(fake):
    fake.answers["details"].append([detail("BHP", "ASX", 11, "Australia/Sydney")])
    fake.answers["history"].append([bar("2026-04-13"), bar("2026-04-14"), bar("2026-04-15")])
    df = IbkrConnector(exchange="ASX", request_interval=0).fetch("BHP", "1d", "2026-04-13", "2026-04-14T17:00:00Z")
    # 17:00 UTC is 13:00 New York on 04-14 (the store's daily clock), though already 04-15 in Sydney.
    assert df.time.tolist() == list(pd.to_datetime(["2026-04-13", "2026-04-14"]))


def test_head_pacing_violation_is_retried_and_other_head_errors_fail(fake, monkeypatch):
    real_sleep = asyncio.sleep

    async def sleep(seconds):
        if seconds != 60:
            await real_sleep(seconds)

    monkeypatch.setattr(ibkr.asyncio, "sleep", sleep)
    fake.answers["head"].extend([RequestError(162, "Historical data request pacing violation"),
                                 pd.Timestamp("2010-01-04 14:30Z")])
    fake.answers["history"].append([bar("2015-01-02")])
    with pytest.raises(IbkrError, match="incomplete"):   # the head was learned, so the check still runs
        IbkrConnector(request_interval=0).fetch("AAPL", "1d", "2012-01-03", "2016-01-04")
    assert len(fake.calls["head"]) == 2
    fake.answers["head"].append(RequestError(321, "Error validating request"))
    with pytest.raises(IbkrError, match="IBKR error 321"):
        IbkrConnector(request_interval=0).fetch("MSFT", "1d", "2012-01-03", "2016-01-04")


@pytest.mark.parametrize("kwargs", [{"client_id": 0}, {"timeout": 0}])
def test_order_binding_client_and_no_timeout_are_refused(kwargs):
    with pytest.raises(ValueError):
        IbkrConnector(**kwargs)


def test_store_rejects_ibkr_intraday_before_any_request(fake, tmp_path):
    db = fd.FlexData(tmp_path, connector_options={"ibkr": {"request_interval": 0}}, show_progress=False)
    with pytest.raises(ValueError, match="photondata.ibkr_bars"):
        db.get("AAPL", source="ibkr", timeframe="5m", start="2026-04-01")
    with pytest.raises(ValueError, match="photondata.ibkr_bars"):
        db.update(["AAPL"], source="ibkr", timeframe="1h")
    assert fake.instances == []
    assert not (tmp_path / "ibkr").exists()


def test_update_keeps_stored_lanes_on_short_reply_and_ignores_upsert(fake, tmp_path, monkeypatch):
    db = fd.FlexData(tmp_path, connector_options={"ibkr": {"request_interval": 0}}, show_progress=False)
    fake.answers["history"].extend([[bar("2026-04-06", 9.5), bar("2026-04-10", 9.6)],
                                    [bar("2026-04-06", 10.5), bar("2026-04-10", 10.6)]])
    assert db.download(["AAPL"], source="ibkr", start="2026-04-06", end="2026-04-10")["success"] == 1
    expired = ibkr.monotonic() + 61
    monkeypatch.setattr(ibkr, "monotonic", lambda: expired)
    fake.calls["history"].clear()
    # Split basis changed, but the adjusted reply lost the first stored day.
    fake.answers["history"].extend([[bar("2026-04-10", 4.8)],
                                    [bar("2026-04-06", 5.25), bar("2026-04-10", 5.3)]])
    result = db.update(["AAPL"], source="ibkr", timeframe="1d", adjusted_mode="upsert", detailed=True)
    assert result["failed_symbols"] == ["AAPL"]
    assert "less than the stored 2026-04-06 to 2026-04-10; stored lane kept" in result["failure_reasons"]["AAPL"]
    # upsert mode still asks both lanes from the stored start (whole rewrite), not from the last day.
    assert [(req[2], req[4]) for req in fake.calls["history"]] == [("11 D", "ADJUSTED_LAST"), ("11 D", "TRADES")]
    adjusted = db.get("AAPL", source="ibkr", start="2026-04-06", end="2026-04-10", sync=False, realtime=False)
    assert adjusted.close.tolist() == [9.5, 9.6]


def test_update_keeps_stored_lane_when_reply_ends_early(fake, tmp_path, monkeypatch):
    db = fd.FlexData(tmp_path, connector_options={"ibkr": {"request_interval": 0}}, show_progress=False)
    fake.answers["history"].extend([[bar("2026-04-06", 9.5), bar("2026-04-10", 9.6)],
                                    [bar("2026-04-06", 10.5), bar("2026-04-10", 10.6)]])
    assert db.download(["AAPL"], source="ibkr", start="2026-04-06", end="2026-04-10")["success"] == 1
    expired = ibkr.monotonic() + 61
    monkeypatch.setattr(ibkr, "monotonic", lambda: expired)
    fake.answers["history"].extend([[bar("2026-04-06", 9.5), bar("2026-04-10", 9.6)], [bar("2026-04-06", 5.25)]])
    result = db.update(["AAPL"], source="ibkr", timeframe="1d", detailed=True)
    assert result["failed_symbols"] == ["AAPL"]
    raw = db.get("AAPL", source="ibkr", start="2026-04-06", end="2026-04-10", adjusted=False,
                 sync=False, realtime=False)
    assert raw.close.tolist() == [10.5, 10.6]


def test_naive_bound_in_a_clock_change_gap_is_accepted(fake):
    fake.answers["details"].append([detail("BHP", "ASX", 11, "Australia/Sydney")])
    fake.answers["history"].append([bar("2026-03-09")])
    df = IbkrConnector(exchange="ASX", request_interval=0).fetch("BHP", "1d", "2026-03-08 02:30", "2026-03-10")
    assert df.time.tolist() == [pd.Timestamp("2026-03-09")]
