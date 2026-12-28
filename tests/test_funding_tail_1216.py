"""Funding tail: after the monthly Binance Vision files, the public fapi fundingRate endpoint (no key) adds the
settlements since, so a read is current to the last settlement instead of the end of last month."""
import json

import pandas as pd
import pytest

from photondata import datasets as ds

FUNDING = ds.get_row("funding")


def _store(root, symbol, times, rates=None, interval=8.0):
    """A stored Vision funding file and its state entry, as update_dataset leaves them."""
    t = pd.to_datetime(times)
    frame = pd.DataFrame({"time": t, "available_at": t, "rate": rates or [0.0001] * len(t),
                          "interval_hours": interval, "time_raw": t + pd.Timedelta(milliseconds=1)})
    path = ds._path(root, "funding", symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds._normalize(frame, FUNDING).to_parquet(path)
    ds._write_state_entry(root, "funding", symbol, {"start": str(t.min()), "end": str(t.max()),
                                                    "missing_chunks": [], "cut": "none", "last_updated": "2026-12-01"})


def _rest(symbol, times, rate=0.0002, jitter_ms=2):
    return [{"symbol": symbol, "fundingTime": int(pd.Timestamp(t).value // 10**6) + jitter_ms,
             "fundingRate": f"{rate:.8f}", "markPrice": "1.0", "rateType": "Regular"} for t in times]


class FakeRest:
    def __init__(self, answers=None, errors=None):
        self.answers = answers or {}     # symbol -> list of rows
        self.errors = errors or {}       # symbol -> exception
        self.calls = []

    def __call__(self, symbol, start_ms):
        self.calls.append((symbol, start_ms))
        if symbol in self.errors:
            raise self.errors[symbol]
        return [r for r in self.answers.get(symbol, []) if r["fundingTime"] >= start_ms]


@pytest.fixture
def no_vision(monkeypatch):
    """The Vision part finds nothing new (its own tests cover it); only the tail is under test here."""
    monkeypatch.setattr(ds, "_connector", lambda: type("C", (), {
        "list_dataset_symbols": lambda self, *a: [],
        "download_dataset_chunked": lambda self, *a, **k: iter(())})())


def _state(root):
    return json.loads((ds._folder(root, "funding") / "state.json").read_text())


def test_tail_adds_settlements_after_the_monthly_files(tmp_path, no_vision, monkeypatch):
    _store(tmp_path, "BTCUSDT", ["2026-11-30 08:00", "2026-11-30 16:00"])
    rest = FakeRest({"BTCUSDT": _rest("BTCUSDT", ["2026-11-30 16:00", "2026-12-01 00:00", "2026-12-01 04:00"])})
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    out = ds.update_dataset(tmp_path, "funding", ["BTCUSDT"])
    got = ds.get_dataset(tmp_path, "funding", ["BTCUSDT"])
    assert list(got["time_end"].astype(str)) == ["2026-11-30 08:00:00", "2026-11-30 16:00:00",
                                             "2026-12-01 00:00:00", "2026-12-01 04:00:00"]
    tail = got.iloc[2:]
    assert list(tail["rate"]) == [0.0002, 0.0002]
    assert list(tail["interval_hours"]) == [8.0, 4.0]          # the gap from the settlement before
    assert got.iloc[1]["rate"] == 0.0001                      # a stored settlement is not overwritten
    raw = ds._normalize(pd.read_parquet(ds._path(tmp_path, "funding", "BTCUSDT")), FUNDING)
    assert str(raw["time_raw"].iloc[-1]) == "2026-12-01 04:00:00.002000"
    assert (raw["available_at"] == raw["time"]).all()
    assert rest.calls == [("BTCUSDT", int(pd.Timestamp("2026-11-30 16:00:00.001").value // 10**6) + 1)]
    entry = _state(tmp_path)["BTCUSDT"]
    assert entry["end"] == "2026-12-01 04:00:00" and entry["missing_chunks"] == []
    assert out["tail"] == {"asked": 1, "written": 1, "failed": 0, "failed_symbols": []}


def test_an_explicit_end_asks_no_tail(tmp_path, no_vision, monkeypatch):
    _store(tmp_path, "BTCUSDT", ["2026-11-30 16:00"])
    rest = FakeRest()
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    out = ds.update_dataset(tmp_path, "funding", ["BTCUSDT"], end="2026-11-30")
    assert rest.calls == [] and "tail" not in out


def test_a_delivered_contract_is_not_asked(tmp_path, no_vision, monkeypatch):
    _store(tmp_path, "OLDUSDT", ["2026-11-30 16:00"])
    _store(tmp_path, "BTCUSDT", ["2026-11-30 16:00"])
    rest = FakeRest()
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    ds.update_dataset(tmp_path, "funding", ["OLDUSDT", "BTCUSDT"],
                      deliveries={"OLDUSDT": pd.Timestamp("2026-10-01")})
    assert [s for s, _ in rest.calls] == ["BTCUSDT"]


def test_a_failed_tail_keeps_the_file_and_does_not_fail_the_dataset(tmp_path, no_vision, monkeypatch):
    _store(tmp_path, "BTCUSDT", ["2026-11-30 16:00"])
    _store(tmp_path, "ETHUSDT", ["2026-11-30 16:00"])
    rest = FakeRest({"ETHUSDT": _rest("ETHUSDT", ["2026-12-01 00:00"])},
                    errors={"BTCUSDT": ConnectionError("HTTP 503")})
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    out = ds.update_dataset(tmp_path, "funding", ["BTCUSDT", "ETHUSDT"])
    assert out["failed"] == 0
    assert out["tail"] == {"asked": 2, "written": 1, "failed": 1, "failed_symbols": ["BTCUSDT"]}
    assert _state(tmp_path)["BTCUSDT"]["end"] == "2026-11-30 16:00:00"
    assert _state(tmp_path)["ETHUSDT"]["end"] == "2026-12-01 00:00:00"


def test_a_ban_stops_the_tail(tmp_path, no_vision, monkeypatch):
    for sym in ("AUSDT", "BUSDT", "CUSDT"):
        _store(tmp_path, sym, ["2026-11-30 16:00"])
    rest = FakeRest(errors={"BUSDT": ds.BinanceBanned("banned until ...")})
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    out = ds.update_dataset(tmp_path, "funding", ["AUSDT", "BUSDT", "CUSDT"])
    assert [s for s, _ in rest.calls] == ["AUSDT", "BUSDT"]
    assert out["tail"]["failed_symbols"] == ["BUSDT", "CUSDT"]


def test_a_symbol_without_monthly_files_starts_at_last_month(tmp_path, no_vision, monkeypatch):
    monkeypatch.setattr(ds, "_now", lambda: pd.Timestamp("2026-12-16 01:00"))
    rest = FakeRest({"NEWUSDT": _rest("NEWUSDT", ["2026-12-10 00:00", "2026-12-10 08:00"])})
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    ds.update_dataset(tmp_path, "funding", ["NEWUSDT"])
    assert rest.calls == [("NEWUSDT", int(pd.Timestamp("2026-11-01").value // 10**6))]
    got = ds.get_dataset(tmp_path, "funding", ["NEWUSDT"])
    assert list(got["interval_hours"]) == [8.0, 8.0]   # the first row takes the gap to the next one


def test_a_failed_first_download_is_not_cut_to_the_tail(tmp_path, no_vision, monkeypatch):
    # night 1: the first download fails. The tail must not store last month alone: the stored end it leaves would
    # keep night 2 from asking the years before. The contract is also TRADING in the specs, which adds it again.
    monkeypatch.setattr(ds, "_trading_from_specs", lambda root: ["BTCUSDT"])
    asked = []

    class Vision:
        def list_dataset_symbols(self, *a):
            return ["BTCUSDT"]

        def download_dataset_chunked(self, bv_type, symbol, interval, listing, days, **k):
            asked.append(days[0].isoformat())
            if len(asked) == 1:
                raise ConnectionError("listing timed out")
            return iter(())
    monkeypatch.setattr(ds, "_connector", Vision)
    rest = FakeRest({"BTCUSDT": _rest("BTCUSDT", ["2026-12-01 00:00", "2026-12-01 08:00"])})
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    out = ds.update_dataset(tmp_path, "funding")
    assert out["failed_symbols"] == ["BTCUSDT"] and out["tail"]["asked"] == 0 and rest.calls == []
    out = ds.update_dataset(tmp_path, "funding")
    assert asked == [ds.DEFAULT_CRYPTO_START] * 2 and out["tail"]["written"] == 1


def test_with_no_symbols_named_the_tail_asks_the_listing(tmp_path, monkeypatch):
    """The nightly call names no symbols: the tail asks the same symbols the Vision part does."""
    monkeypatch.setattr(ds, "_connector", lambda: type("C", (), {
        "list_dataset_symbols": lambda self, *a: ["BTCUSDT"],
        "download_dataset_chunked": lambda self, *a, **k: iter(())})())
    _store(tmp_path, "BTCUSDT", ["2026-11-30 16:00"])
    rest = FakeRest()
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    ds.update_dataset(tmp_path, "funding")
    assert [s for s, _ in rest.calls] == ["BTCUSDT"]



def test_a_contract_delisted_lately_gets_its_last_settlements_up_to_the_delivery(tmp_path, no_vision, monkeypatch):
    """Vision resumes the day after the stored end, so the tail must bring a delivered contract to its delivery
    (Opus review: else a 1h contract delisting on D loses D-1 23:00 for good). Asked within 31 days, capped."""
    monkeypatch.setattr(ds, "_now", lambda: pd.Timestamp("2026-12-16 01:00"))
    _store(tmp_path, "GONEUSDT", ["2026-12-14 21:00", "2026-12-14 22:00"], interval=1.0)
    _store(tmp_path, "OLDUSDT", ["2026-10-01 16:00"])
    rest = FakeRest({"GONEUSDT": _rest("GONEUSDT", ["2026-12-14 23:00", "2026-12-15 00:00", "2026-12-15 01:00"])})
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    ds.update_dataset(tmp_path, "funding", ["GONEUSDT", "OLDUSDT"],
                      deliveries={"GONEUSDT": pd.Timestamp("2026-12-15 00:00"), "OLDUSDT": pd.Timestamp("2026-10-02")})
    assert [s for s, _ in rest.calls] == ["GONEUSDT"]
    got = ds.get_dataset(tmp_path, "funding", ["GONEUSDT"])
    assert list(got["time_end"].astype(str))[-2:] == ["2026-12-14 23:00:00", "2026-12-15 00:00:00"]


def test_a_contract_listed_this_month_is_asked_from_the_specs(tmp_path, monkeypatch):
    """A contract listed this month has no monthly file, so it is not in Vision's listing; the nightly tail also
    asks every contract the stored specs show TRADING."""
    monkeypatch.setattr(ds, "_connector", lambda: type("C", (), {
        "list_dataset_symbols": lambda self, *a: ["BTCUSDT"],
        "download_dataset_chunked": lambda self, *a, **k: iter(())})())
    monkeypatch.setattr(ds, "_trading_from_specs", lambda root: ["BTCUSDT", "NEWUSDT"])
    rest = FakeRest()
    monkeypatch.setattr(ds, "_funding_rest_get", rest)
    ds.update_dataset(tmp_path, "funding")
    assert [s for s, _ in rest.calls] == ["BTCUSDT", "NEWUSDT"]
