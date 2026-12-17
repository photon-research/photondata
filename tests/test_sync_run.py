"""``photondata sync``: what one run does, and what it must never do.

The run is the orchestration a nightly job would otherwise do by hand for the
Binance catalog, generalised over a kept list: specs first, then the dataset's own updaters, then one
coverage line, then the cutoff. A fake client records the calls, so no test touches a vendor.
"""
import json

import pandas as pd
import pytest

from photondata import sync as fdsync
from photondata.storage import ParquetStore


class FakeClient:
    """Records the verbs a run calls. Any verb the run must never use raises."""

    def __init__(self, root, *, failing=()):
        self.path = root
        self.calls = []
        self.failing = set(failing)

    def _record(self, verb, **kw):
        self.calls.append((verb, kw))
        if verb in self.failing:
            raise RuntimeError(f"{verb} failed")
        return {"success": 1, "failed": 0, "written": 1}

    def refresh_adjusted(self, *a, **kw):   # pragma: no cover - the run must never call this
        raise AssertionError("a sync must not refresh a shared adjusted lane")

    def update(self, symbols=None, **kw):
        return self._record("update", symbols=symbols, **kw)

    def update_crypto(self, symbols=None, **kw):
        return self._record("update_crypto", symbols=symbols, **kw)

    def update_futures(self, products=None, **kw):
        return self._record("update_futures", products=products, **kw)

    def update_dataset(self, name, **kw):
        return self._record("update_dataset", dataset=name, **kw)

    def update_datasets(self, names=None, **kw):
        self._record("update_datasets", names=names, **kw)
        return {name: {"success": 1, "failed": 0} for name in (names or ())}


def _bars(root, source, symbol, dates, *, timeframe="1d", adjusted=True):
    store = ParquetStore(root)
    store.ensure_dirs(source, timeframe, adjusted)
    frame = pd.DataFrame({"time": pd.to_datetime(dates), "close": 1.0, "symbol": symbol})
    frame.to_parquet(store._symbol_path(source, timeframe, adjusted, symbol), index=False)


def _state(root, source, entries):
    path = ParquetStore(root)._state_path(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))


def _research_list(root):
    """A stock dataset that is NOT a shared live lane, so the run really calls an updater. The default
    stocks_daily is certified, never written."""
    (root / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "stocks_daily", "source": "polygon", "timeframes": ["1d"]}]}))


def _stock_store(root, *, ends, source="alpaca"):
    sessions = pd.bdate_range("2026-11-02", "2026-12-04")
    for symbol, end in ends.items():
        _bars(root, source, symbol, [d for d in sessions if d <= pd.Timestamp(end)])
    _state(root, source, {s: {"1d": {"adjusted": {"end": str(e), "rows": 20}}} for s, e in ends.items()})
    (root / source / "meta.json").write_text(json.dumps({"adj_refreshed_date": "2026-12-04"}))


NOW = pd.Timestamp("2026-12-05 04:00", tz="UTC")   # 23:00 ET on the 4th: after the close, before 06:00 ET


# ── what the run must never do ───────────────────────────────────────

def test_a_run_writes_nothing_on_a_shared_adjusted_lane(tmp_path):
    """FakeClient.refresh_adjusted raises, and update() writes the very adjusted files live and paper
    read, so sync checks the shared lane and its separate updater writes it."""
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04", "MSFT": "2026-12-04"})
    client = FakeClient(tmp_path)
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": ["AAPL", "MSFT"]}, now=NOW)
    assert client.calls == []
    assert result["stocks_daily"]["status"] == "ok"


def test_a_run_reports_a_shared_adjusted_lane_that_is_behind(tmp_path):
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04"})
    (tmp_path / "alpaca" / "meta.json").write_text(json.dumps({"adj_refreshed_date": "2026-11-26"}))
    result = fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["stocks_daily"],
                        listings={"stocks_daily": ["AAPL"]}, now=NOW)
    problems = " ".join(result["stocks_daily"]["problems"])
    assert "adjusted" in problems and "2026-11-26" in problems


# ── the roster keeps the dead out of the cutoff ──────────────────────

def test_a_stored_symbol_the_vendor_no_longer_lists_is_retired_not_a_straggler(tmp_path):
    """The vendor listing is active-only, so an unlisted stored symbol is the vendor saying it does not
    trade. It must not count against the cutoff, and a read of it must still be able to warn."""
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04", "DEAD": "2026-11-10"})
    result = fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["stocks_daily"],
                        listings={"stocks_daily": ["AAPL"]}, now=NOW)
    manifest = fdsync.read_manifest(tmp_path, "stocks_daily")
    assert manifest["stragglers"] == []
    assert manifest["retired"] == ["DEAD"]
    assert manifest["expected"] == 1
    assert result["stocks_daily"]["status"] == "ok"


def test_a_listed_symbol_short_of_the_cutoff_is_a_straggler(tmp_path):
    _stock_store(tmp_path, ends={f"S{i}": "2026-12-04" for i in range(100)} | {"LATE": "2026-12-01"})
    result = fdsync.run(tmp_path, client=FakeClient(tmp_path),
                        datasets=["stocks_daily"],
                        listings={"stocks_daily": [f"S{i}" for i in range(100)] + ["LATE"]}, now=NOW)
    assert fdsync.read_manifest(tmp_path, "stocks_daily")["stragglers"] == ["LATE"]
    assert result["stocks_daily"]["status"] == "ok"


def test_too_many_listed_symbols_short_of_the_cutoff_fail_the_run(tmp_path):
    ends = {f"S{i}": "2026-12-04" for i in range(10)} | {f"L{i}": "2026-12-01" for i in range(5)}
    _stock_store(tmp_path, ends=ends)
    result = fdsync.run(tmp_path, client=FakeClient(tmp_path),
                        datasets=["stocks_daily"], listings={"stocks_daily": sorted(ends)}, now=NOW)
    assert result["stocks_daily"]["status"] == "error"
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None, "no cutoff from a bad run"


# ── the cutoff is the last thing a run does ──────────────────────────

def test_a_failed_updater_publishes_no_cutoff(tmp_path):
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04"}, source="polygon")
    _research_list(tmp_path)
    result = fdsync.run(tmp_path, client=FakeClient(tmp_path, failing={"update"}),
                        datasets=["stocks_daily"], listings={"stocks_daily": ["AAPL"]}, now=NOW)
    assert result["stocks_daily"]["status"] == "error"
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None


def test_the_cutoff_is_the_last_closed_session_for_stocks(tmp_path):
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04"})
    fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["stocks_daily"],
               listings={"stocks_daily": ["AAPL"]}, now=NOW)
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")


def test_the_manifest_records_the_tokens_of_the_copy_it_certified(tmp_path):
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04"})
    fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["stocks_daily"],
               listings={"stocks_daily": ["AAPL"]}, now=NOW)
    tokens = fdsync.read_manifest(tmp_path, "stocks_daily")["tokens"]
    assert tokens["adj_refreshed_date"] == "2026-12-04"
    assert tokens["state"] == fdsync.state_token(tmp_path, "alpaca", timeframe="1d")


def test_a_gap_inside_the_span_is_recorded_as_a_hole(tmp_path):
    sessions = [d for d in pd.bdate_range("2026-11-02", "2026-12-04")
                if d not in (pd.Timestamp("2026-11-18"), pd.Timestamp("2026-11-19"))]
    _bars(tmp_path, "alpaca", "GAPPY", sessions)
    _bars(tmp_path, "alpaca", "AAPL", pd.bdate_range("2026-11-02", "2026-12-04"))
    _state(tmp_path, "alpaca", {s: {"1d": {"adjusted": {"end": "2026-12-04", "rows": 20}}}
                                for s in ("GAPPY", "AAPL")})
    (tmp_path / "alpaca" / "meta.json").write_text(json.dumps({"adj_refreshed_date": "2026-12-04"}))
    fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["stocks_daily"],
               listings={"stocks_daily": ["AAPL", "GAPPY"]}, now=NOW)
    assert fdsync.read_manifest(tmp_path, "stocks_daily")["holes"] == ["GAPPY"]


# ── per-market updaters, and the live API headroom ───────────────────

def test_a_crypto_run_does_the_specs_pass_first_and_stays_off_the_live_api(tmp_path):
    """Archive only: update_crypto's CCXT tail shares the host-wide Binance ban file with live, and the
    specs snapshot comes first so the catalog tables get that night's delivery cuts."""
    source = "binance/crypto"
    _bars(tmp_path, source, "BTCUSDT", pd.date_range("2026-11-02", "2026-12-04"), adjusted=False)
    _state(tmp_path, source, {"BTCUSDT": {"1d": {"raw": {"end": "2026-12-04", "rows": 33}}}})
    client = FakeClient(tmp_path)
    fdsync.run(tmp_path, client=client, listings={"crypto_daily": ["BTCUSDT"]},
               datasets=["crypto_daily"], now=NOW)
    crypto = [kw for name, kw in client.calls if name == "update_crypto"]
    assert crypto and crypto[0]["ccxt"] is False
    names = [name for name, _ in client.calls]
    assert names.index("update_dataset") < names.index("update_datasets")


def test_a_futures_dataset_uses_the_futures_updater(tmp_path):
    source = "databento/futures"
    _bars(tmp_path, source, "ES.n.0", pd.bdate_range("2026-11-02", "2026-12-04"), adjusted=False)
    _state(tmp_path, source, {"ES.n.0": {"1d": {"raw": {"end": "2026-12-04", "rows": 24}}}})
    client = FakeClient(tmp_path)
    fdsync.run(tmp_path, client=client, listings={"futures_daily": ["ES.n.0"]},
               datasets=["futures_daily"], now=NOW)
    assert [name for name, _ in client.calls] == ["update_futures"]


# ── guards around the run ────────────────────────────────────────────

def test_a_run_defers_below_the_free_space_reserve(tmp_path):
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04"})
    result = fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["stocks_daily"],
                        listings={"stocks_daily": ["AAPL"]}, now=NOW, free_reserve_bytes=2 ** 60)
    assert result["stocks_daily"]["status"] == "deferred"
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None


def test_a_second_run_of_the_same_dataset_stands_down(tmp_path):
    _stock_store(tmp_path, ends={"AAPL": "2026-12-04"})
    with fdsync.run_lock(tmp_path, "stocks_daily") as held:
        assert held is True
        result = fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["stocks_daily"],
                            listings={"stocks_daily": ["AAPL"]}, now=NOW)
    assert result["stocks_daily"]["status"] == "busy"


def test_an_unknown_dataset_name_is_an_error_not_a_silent_skip(tmp_path):
    with pytest.raises(fdsync.SyncListError):
        fdsync.run(tmp_path, client=FakeClient(tmp_path), datasets=["nope"], now=NOW)


# ── the command ──────────────────────────────────────────────────────

def test_the_cli_prints_one_line_per_dataset_and_returns_non_zero_on_a_problem(tmp_path, capsys, monkeypatch):
    from photondata.__main__ import main

    _stock_store(tmp_path, ends={"AAPL": "2026-12-04"}, source="polygon")
    _research_list(tmp_path)
    monkeypatch.setattr(fdsync, "_client", lambda root: FakeClient(root, failing={"update"}))
    monkeypatch.setattr(fdsync, "_listing", lambda client, entry: ["AAPL"])
    assert main(["sync", "--path", str(tmp_path), "--dataset", "stocks_daily"]) != 0
    out = capsys.readouterr().out
    assert "stocks_daily" in out and "error" in out
