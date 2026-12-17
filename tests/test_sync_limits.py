"""The per-night stop, and the check a second machine makes before trusting a cutoff.

The night's spend is bounded by the clock, not by counting vendor requests: counting would mean
hooking the connectors, which the live stack shares. A run that runs out of time stops cleanly between
symbol batches and publishes no cutoff past what it actually filled.
"""
import json

import pandas as pd
import pytest

from photondata import sync as fdsync
from photondata.storage import ParquetStore

NOW = pd.Timestamp("2026-12-05 04:00", tz="UTC")


class SlowClient:
    """Each updater call costs `cost` of a fake clock."""

    def __init__(self, root, *, cost=pd.Timedelta(minutes=10)):
        self.path = root
        self.now = NOW
        self.cost = cost
        self.batches = []

    def clock(self):
        return self.now

    def refresh_adjusted(self, *a, **kw):   # pragma: no cover
        raise AssertionError("a sync must not refresh a shared adjusted lane")

    def update(self, symbols=None, **kw):
        self.batches.append(list(symbols or ()))
        self.now = self.now + self.cost
        return {"success": len(symbols or ()), "failed": 0}


def _research_list(root):
    """A kept list whose stock dataset is NOT a shared live lane, so the run really calls an updater.
    The default stocks_daily is check-only: the live prep owns that lane's writes."""
    (root / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "stocks_daily", "source": "polygon", "timeframes": ["1d"]}]}))


def _store(root, ends, source="alpaca"):
    store = ParquetStore(root)
    store.ensure_dirs(source, "1d", True)
    sessions = pd.bdate_range("2026-11-02", "2026-12-04")
    for symbol, end in ends.items():
        frame = pd.DataFrame({"time": [d for d in sessions if d <= pd.Timestamp(end)],
                              "close": 1.0, "symbol": symbol})
        frame.to_parquet(store._symbol_path(source, "1d", True, symbol), index=False)
    store._state_path(source).write_text(json.dumps(
        {s: {"1d": {"adjusted": {"end": str(e), "rows": 24}}} for s, e in ends.items()}))
    (root / source / "meta.json").write_text(json.dumps({"adj_refreshed_date": "2026-12-04"}))


# ── the per-night stop ───────────────────────────────────────────────

def test_the_run_splits_the_roster_into_batches(tmp_path):
    ends = {f"S{i}": "2026-12-04" for i in range(25)}
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)
    client = SlowClient(tmp_path, cost=pd.Timedelta(0))
    fdsync.run(tmp_path, client=client, datasets=["stocks_daily"], listings={"stocks_daily": sorted(ends)},
               now=NOW, batch_size=10)
    assert [len(batch) for batch in client.batches] == [10, 10, 5]


def test_a_run_out_of_time_stops_between_batches_and_publishes_no_cutoff(tmp_path):
    ends = {f"S{i}": "2026-12-04" for i in range(25)}
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)
    client = SlowClient(tmp_path, cost=pd.Timedelta(minutes=20))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": sorted(ends)}, now=NOW,
                        batch_size=10, max_minutes=25, clock=client.clock)
    assert len(client.batches) == 2, "it stops before the third batch, not in the middle of one"
    assert result["stocks_daily"]["status"] == "error"
    assert "out of time" in " ".join(result["stocks_daily"]["problems"])
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None


def test_a_run_inside_its_time_publishes_normally(tmp_path):
    ends = {f"S{i}": "2026-12-04" for i in range(25)}
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)
    client = SlowClient(tmp_path, cost=pd.Timedelta(minutes=1))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": sorted(ends)}, now=NOW,
                        batch_size=10, max_minutes=25, clock=client.clock)
    assert result["stocks_daily"]["status"] == "ok"
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")


# ── what a second machine checks before trusting a cutoff ────────────

def test_a_copy_whose_files_match_the_manifest_is_ready(tmp_path):
    _store(tmp_path, {"AAPL": "2026-12-04"})
    entry = fdsync.load_list(tmp_path)[0]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 24)}, stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1")
    assert fdsync.verify(tmp_path, "stocks_daily") == []


def test_a_copy_still_catching_up_is_not_ready(tmp_path):
    """Replication gives no ordering: the manifest can land before the parquet it certifies."""
    _store(tmp_path, {"AAPL": "2026-12-04"})
    entry = fdsync.load_list(tmp_path)[0]
    tokens = fdsync._tokens(tmp_path, entry)
    _store(tmp_path, {"AAPL": "2026-12-02"})   # this machine's copy is still behind
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 24)}, stragglers=[], expected=1,
                   tokens=tokens, run_id="r1")
    assert fdsync.verify(tmp_path, "stocks_daily") == ["files", "state"]


def test_verifying_a_dataset_with_no_cutoff_says_so(tmp_path):
    with pytest.raises(fdsync.NoCutoff):
        fdsync.verify(tmp_path, "stocks_daily")


def test_the_cli_verifies_and_returns_non_zero_when_a_copy_is_not_ready(tmp_path, capsys):
    from photondata.__main__ import main

    _store(tmp_path, {"AAPL": "2026-12-04"})
    entry = fdsync.load_list(tmp_path)[0]
    tokens = fdsync._tokens(tmp_path, entry)
    _store(tmp_path, {"AAPL": "2026-12-02"})
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 24)}, stragglers=[], expected=1,
                   tokens=tokens, run_id="r1")
    assert main(["sync", "--path", str(tmp_path), "--dataset", "stocks_daily", "--verify"]) != 0
    assert "NOT READY" in capsys.readouterr().out


# ── the roster the run actually asks the vendor for ──────────────────

def test_the_roster_comes_from_the_vendor_listing_not_from_what_is_stored(tmp_path):
    """The default roster must not be 'everything stored'. The store keeps delisted names for ever, so
    that roster would make every dead name a straggler and no run could ever certify anything."""
    _store(tmp_path, {"AAPL": "2026-12-04", "DEAD": "2026-05-01"}, source="polygon")
    _research_list(tmp_path)

    class Connector:
        def list_symbols(self, **kw):
            return [{"symbol": "AAPL"}, {"symbol": "NEW"}]

    class Client(SlowClient):
        def _get_connector(self, source):
            return Connector()

    client = Client(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"], now=NOW)
    assert client.batches == [["AAPL", "NEW"]]
    manifest = fdsync.read_manifest(tmp_path, "stocks_daily")
    assert manifest["retired"] == ["DEAD"]
    assert result["stocks_daily"]["status"] == "ok"


def test_a_dataset_with_an_explicit_roster_asks_for_exactly_that(tmp_path):
    """Futures have products, not a listing: the kept list names them."""
    store = ParquetStore(tmp_path)
    store.ensure_dirs("databento/futures", "1d", False)
    frame = pd.DataFrame({"time": pd.bdate_range("2026-11-02", "2026-12-04"), "close": 1.0,
                          "symbol": "ES.n.0"})
    frame.to_parquet(store._symbol_path("databento/futures", "1d", False, "ES.n.0"), index=False)
    store._state_path("databento/futures").write_text(json.dumps(
        {"ES.n.0": {"1d": {"raw": {"end": "2026-12-04", "rows": 24}}}}))
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "futures_daily", "source": "databento/futures", "market": "futures",
         "timeframes": ["1d"], "symbols": ["ES.n.0"]}]}))
    seen = {}

    class Client(SlowClient):
        def update_futures(self, products=None, **kw):
            seen["products"] = list(products or ())
            return {"success": 1, "failed": 0}

    fdsync.run(tmp_path, client=Client(tmp_path, cost=pd.Timedelta(0)), now=NOW)
    assert seen["products"] == ["ES.n.0"], "the continuous symbol's case must survive"
    assert fdsync.cutoff(tmp_path, "futures_daily") == pd.Timestamp("2026-12-04")


def test_syncthing_conflict_keys_in_state_are_not_counted_as_symbols(tmp_path):
    """About half of the real alpaca state.json keys are .sync-conflict-* artifacts."""
    _store(tmp_path, {"AAPL": "2026-12-04"})
    state = json.loads(ParquetStore(tmp_path)._state_path("alpaca").read_text())
    state["AAPL.sync-conflict-20260828-233134-HJLBO2H"] = {
        "1d": {"adjusted": {"end": "2026-08-26", "rows": 9}}}
    ParquetStore(tmp_path)._state_path("alpaca").write_text(json.dumps(state))
    entry = fdsync.load_list(tmp_path)[0]
    assert sorted(fdsync.stored_ends(tmp_path, entry)) == ["AAPL"]


def test_a_run_on_a_store_that_does_not_exist_yet_does_not_crash(tmp_path):
    fresh = tmp_path / "brand-new"
    fresh.mkdir(parents=True)
    _research_list(fresh)
    result = fdsync.run(fresh, client=SlowClient(fresh, cost=pd.Timedelta(0)),
                        datasets=["stocks_daily"], listings={"stocks_daily": ["AAPL"]}, now=NOW)
    # Nothing is stored yet, so the single owed symbol is short of the cutoff: an error, not a crash.
    assert result["stocks_daily"]["status"] == "error"


def test_the_kept_futures_dataset_names_what_the_store_and_the_updater_use():
    """The store keys futures by root (ES); the Databento continuous symbol lives in the connector.

    The first version of this entry named ES.n.0 and timeframe 1d. Neither exists in the store:
    ``sessions.resolve_db_symbol`` builds ES.n.0 inside the connector, and the daily lane is rebuilt
    from 1m without a state entry of its own. Every name therefore missed ``stored_ends``, so every
    run would have failed on stragglers. Nothing caught it, because the roster test above writes its
    own list instead of reading the kept one.
    """
    from photondata.sessions import resolve_db_symbol, root_from_db_symbol

    entry = {item.name: item for item in fdsync.DEFAULT_LIST}["futures_daily"]
    assert entry.timeframes == ("1m",), "the 1m lane is the only one update_futures records"
    for name in entry.symbols:
        assert root_from_db_symbol(resolve_db_symbol(name)) == name, (
            f"{name} is not a root the connector round-trips")


def test_the_kept_futures_dataset_certifies_a_store_keyed_the_real_way(tmp_path):
    """End to end on the kept entry itself, against root keys and a 1m state lane."""
    entry = {item.name: item for item in fdsync.DEFAULT_LIST}["futures_daily"]
    store = ParquetStore(tmp_path)
    store.ensure_dirs(entry.source, "1m", False)
    state = {}
    for name in entry.symbols:
        frame = pd.DataFrame({"time": pd.bdate_range("2026-11-02", "2026-12-04"), "close": 1.0,
                              "symbol": name})
        frame.to_parquet(store._symbol_path(entry.source, "1m", False, name), index=False)
        state[name] = {"1m": {"raw": {"end": "2026-12-04 21:59:00", "rows": 24}}}
    store._state_path(entry.source).write_text(json.dumps(state))
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": entry.name, "source": entry.source, "market": entry.market,
         "timeframes": list(entry.timeframes), "symbols": list(entry.symbols)}]}))
    seen = {}

    class Client(SlowClient):
        def update_futures(self, products=None, **kw):
            seen["products"] = list(products or ())
            return {"success": len(products or ()), "failed": 0}

    result = fdsync.run(tmp_path, client=Client(tmp_path, cost=pd.Timedelta(0)), now=NOW)
    assert seen["products"] == sorted(entry.symbols), "the kept roster reaches the updater verbatim"
    assert result["futures_daily"]["status"] == "ok", result["futures_daily"]["problems"]
    assert result["futures_daily"]["stragglers"] == []
    assert fdsync.cutoff(tmp_path, "futures_daily") == pd.Timestamp("2026-12-04")


def test_the_night_stops_between_catalog_tables_too(tmp_path):
    """The clock has to reach inside the table pass, not only the symbol batches.

    The five crypto tables went out in one ``update_datasets`` call with a single check in front of
    it, so once the tables began, ``--max-minutes`` could not stop them. The real pass is long: the
    5-minute metrics table alone is over 7 GB, and a run that overran its budget was still holding the
    dataset when the next night's timer fired.
    """
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "crypto_daily", "source": "binance/crypto", "market": "crypto",
         "timeframes": ["1d"], "tables": ["mark_1h", "premium_1h", "funding"]}]}))
    store = ParquetStore(tmp_path)
    store.ensure_dirs("binance/crypto", "1d", False)
    frame = pd.DataFrame({"time": pd.date_range("2026-11-02", "2026-12-04"), "close": 1.0,
                          "symbol": "BTCUSDT"})
    frame.to_parquet(store._symbol_path("binance/crypto", "1d", False, "BTCUSDT"), index=False)
    store._state_path("binance/crypto").write_text(json.dumps(
        {"BTCUSDT": {"1d": {"raw": {"end": "2026-12-04", "rows": 33}}}}))
    asked = []

    class Client(SlowClient):
        def crypto_symbols(self, **kw):
            return ["BTCUSDT"]

        def update_dataset(self, name, **kw):
            asked.append(name)
            self.now = self.now + self.cost
            return {"written": 1}

        def update_datasets(self, names=None, **kw):
            out = {}
            for name in names or ():
                out[name] = self.update_dataset(name)
            return out

        def update_crypto(self, symbols=None, **kw):
            self.batches.append(list(symbols or ()))
            self.now = self.now + self.cost
            return {"success": len(symbols or ()), "failed": 0}

    client = Client(tmp_path, cost=pd.Timedelta(minutes=10))
    result = fdsync.run(tmp_path, client=client, datasets=["crypto_daily"], now=NOW,
                        max_minutes=25, clock=client.clock)
    assert result["crypto_daily"]["status"] == "error"
    assert any("out of time" in problem.lower() for problem in result["crypto_daily"]["problems"]), \
        result["crypto_daily"]["problems"]
    assert not fdsync.read_manifest(tmp_path, "crypto_daily"), "an overrun publishes no cutoff"
    assert asked == ["specs", "mark_1h"], (
        f"the clock must stop the pass between tables, not after all of them: {asked}")
