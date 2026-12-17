"""What a failure costs the night: a named symbol, an unnamed count, and a catalog table behind.

Three faults found while the first nightly syncs ran:

* any ``failed`` count stopped the whole dataset, so two delisted Binance tickers with no archive
  (ANTUSDT, NUUSDT) would have held ``crypto_daily`` back for good;
* the out-of-time check in front of the publish discarded a night whose work had all finished,
  because every update step checks the clock before it starts, not after;
* the cutoff said nothing about the catalog tables, so a backtest could read funding weeks stale
  under a current cutoff without a word.
"""
import json

import pandas as pd
from photondata import sync as fdsync
from photondata.storage import ParquetStore

from tests.test_sync_limits import NOW, SlowClient, _research_list, _store


# ── a failure the updater can name ───────────────────────────────────

def test_a_named_failed_symbol_does_not_stop_the_night(tmp_path):
    """It is short of the cutoff like any other straggler, and the share limit already bounds those."""
    ends = {f"S{i}": "2026-12-04" for i in range(25)}
    ends["S7"] = "2026-12-01"           # the vendor has no archive for it, so it never catches up
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)

    class Client(SlowClient):
        def update(self, symbols=None, **kw):
            asked = list(symbols or ())
            self.batches.append(asked)
            named = [name for name in asked if name == "S7"]
            return {"success": len(asked) - len(named), "failed": len(named),
                    "failed_symbols": named}

    client = Client(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": sorted(ends)}, now=NOW, batch_size=10)
    assert result["stocks_daily"]["status"] == "ok", result["stocks_daily"]["problems"]
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")
    assert fdsync.read_manifest(tmp_path, "stocks_daily")["stragglers"] == ["S7"], \
        "the cutoff must name the symbol that is not current"


def test_too_many_named_failures_still_stop_the_night(tmp_path):
    """The same share limit decides: a table-wide failure is loud, two dead tickers are not."""
    ends = {f"S{i}": "2026-12-01" for i in range(25)}
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)

    class Client(SlowClient):
        def update(self, symbols=None, **kw):
            asked = list(symbols or ())
            self.batches.append(asked)
            return {"success": 0, "failed": len(asked), "failed_symbols": asked}

    client = Client(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": sorted(ends)}, now=NOW, batch_size=10)
    assert result["stocks_daily"]["status"] == "error"
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None


def test_a_failure_with_no_name_stops_the_night(tmp_path):
    """Nothing says which symbols those were, so nothing can decide they are only stragglers."""
    ends = {f"S{i}": "2026-12-04" for i in range(25)}
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)

    class Client(SlowClient):
        def update(self, symbols=None, **kw):
            self.batches.append(list(symbols or ()))
            return {"success": len(symbols or ()) - 1, "failed": 1}

    client = Client(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": sorted(ends)}, now=NOW, batch_size=10)
    assert result["stocks_daily"]["status"] == "error"
    assert any("failed" in problem for problem in result["stocks_daily"]["problems"])
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None


def test_an_updater_level_error_stops_the_night(tmp_path):
    ends = {f"S{i}": "2026-12-04" for i in range(10)}
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)

    class Client(SlowClient):
        def update(self, symbols=None, **kw):
            self.batches.append(list(symbols or ()))
            return {"error": "the vendor refused the key"}

    client = Client(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": sorted(ends)}, now=NOW, batch_size=10)
    assert result["stocks_daily"]["status"] == "error"
    assert any("refused the key" in problem for problem in result["stocks_daily"]["problems"])
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None


# ── the budget stops work, it does not void finished work ────────────

def test_work_that_finishes_just_past_the_budget_still_publishes(tmp_path):
    """Every update step checks the clock before it starts, so a check in front of the publish can
    only fire once all the work is done: it threw away a complete night."""
    ends = {f"S{i}": "2026-12-04" for i in range(10)}
    _store(tmp_path, ends, source="polygon")
    _research_list(tmp_path)
    client = SlowClient(tmp_path, cost=pd.Timedelta(minutes=26))
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"],
                        listings={"stocks_daily": sorted(ends)}, now=NOW,
                        batch_size=10, max_minutes=25, clock=client.clock)
    assert len(client.batches) == 1, "one batch, and it was allowed to start"
    assert result["stocks_daily"]["status"] == "ok", result["stocks_daily"]["problems"]
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")


# ── the catalog tables the cutoff also covers ────────────────────────

def _crypto_list(root, tables):
    (root / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "crypto_daily", "source": "binance/crypto", "market": "crypto",
         "timeframes": ["1d"], "tables": list(tables)}]}))


def _crypto_store(root):
    store = ParquetStore(root)
    store.ensure_dirs("binance/crypto", "1d", False)
    frame = pd.DataFrame({"time": pd.date_range("2026-11-02", "2026-12-04"), "close": 1.0,
                          "symbol": "BTCUSDT"})
    frame.to_parquet(store._symbol_path("binance/crypto", "1d", False, "BTCUSDT"), index=False)
    store._state_path("binance/crypto").write_text(json.dumps(
        {"BTCUSDT": {"1d": {"raw": {"end": "2026-12-04", "rows": 33}}}}))


def _table_state(root, table, end):
    folder = root / "binance" / "crypto" / "data" / table
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "state.json").write_text(json.dumps(
        {"BTCUSDT": {"start": "2020-01-01 00:00:00", "end": end, "missing_chunks": []}}))


class _TableClient(SlowClient):
    def crypto_symbols(self, **kw):
        return ["BTCUSDT"]

    def update_dataset(self, name, **kw):
        return {"written": 1}

    def update_datasets(self, names=None, **kw):
        return {name: {"written": 1} for name in names or ()}

    def update_crypto(self, symbols=None, **kw):
        self.batches.append(list(symbols or ()))
        return {"success": len(symbols or ()), "failed": 0}


def test_the_cutoff_names_every_catalog_table_and_its_end(tmp_path):
    """Each table is judged on its OWN freshness, from its catalog row: funding is published a month
    at a time, so the end of the last complete month is current for it, not yesterday."""
    _crypto_store(tmp_path)
    _crypto_list(tmp_path, ["mark_1h", "funding"])
    _table_state(tmp_path, "mark_1h", "2026-12-05 00:00:00")      # interval ending 12-05 00:00 = 12-04
    _table_state(tmp_path, "funding", "2026-11-30 23:59:59")       # the last complete month
    client = _TableClient(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["crypto_daily"], now=NOW)
    assert result["crypto_daily"]["status"] == "ok", result["crypto_daily"]["problems"]
    manifest = fdsync.read_manifest(tmp_path, "crypto_daily")
    assert manifest["tables"] == {"mark_1h": "2026-12-05 00:00:00",
                                 "funding": "2026-11-30 23:59:59"}
    assert manifest["stragglers"] == [], "both tables are current on their own cadence"


def test_a_table_behind_its_own_freshness_is_a_straggler(tmp_path):
    _crypto_store(tmp_path)
    _crypto_list(tmp_path, ["mark_1h", "funding"])
    _table_state(tmp_path, "mark_1h", "2026-12-05 00:00:00")
    _table_state(tmp_path, "funding", "2026-10-31 23:59:59")       # a month behind its own cadence
    client = _TableClient(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["crypto_daily"], now=NOW)
    assert result["crypto_daily"]["status"] == "ok", result["crypto_daily"]["problems"]
    manifest = fdsync.read_manifest(tmp_path, "crypto_daily")
    assert manifest["stragglers"] == ["funding"]
    assert manifest["tables"]["funding"] == "2026-10-31 23:59:59"
    assert fdsync.cutoff(tmp_path, "crypto_daily") == pd.Timestamp("2026-12-04"), \
        "a lagging table is named, it does not drag the bar cutoff back"


def test_too_many_tables_behind_stop_the_night(tmp_path):
    """The same share limit as the symbols: one table of three may lag, two may not."""
    _crypto_store(tmp_path)
    _crypto_list(tmp_path, ["mark_1h", "funding"])
    _table_state(tmp_path, "mark_1h", "2026-11-01 00:00:00")
    _table_state(tmp_path, "funding", "2026-10-31 23:59:59")
    client = _TableClient(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["crypto_daily"], now=NOW)
    assert result["crypto_daily"]["status"] == "error"
    assert fdsync.read_manifest(tmp_path, "crypto_daily") is None


def test_a_table_with_nothing_stored_is_named_with_no_end(tmp_path):
    """A table the store has never held is behind by definition, and the manifest says so plainly."""
    _crypto_store(tmp_path)
    _crypto_list(tmp_path, ["funding"])
    client = _TableClient(tmp_path, cost=pd.Timedelta(0))
    result = fdsync.run(tmp_path, client=client, datasets=["crypto_daily"], now=NOW)
    assert result["crypto_daily"]["status"] == "ok", result["crypto_daily"]["problems"]
    manifest = fdsync.read_manifest(tmp_path, "crypto_daily")
    assert manifest["tables"] == {"funding": None}
    assert manifest["stragglers"] == ["funding"]
