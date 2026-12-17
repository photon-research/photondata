"""The faults the Codex adversarial review of f215481 found. One test per finding.

Named by what goes wrong, not by finding number, so they still read in a year.
"""
import json
import subprocess
import sys

import pandas as pd
import pytest

import photondata as fd
from photondata import sync as fdsync
from photondata.storage import ParquetStore

NOW = pd.Timestamp("2026-12-05 04:00", tz="UTC")
SESSIONS = pd.bdate_range("2026-11-02", "2026-12-04")


class Recorder:
    """Records every verb, and can return a failure the way the real updaters do."""

    def __init__(self, root, *, results=None):
        self.path = root
        self.calls = []
        self.results = results or {}

    def refresh_adjusted(self, *a, **kw):   # pragma: no cover
        raise AssertionError("a sync must not refresh a shared adjusted lane")

    def _verb(self, name, **kw):
        self.calls.append((name, kw))
        return self.results.get(name, {"success": 1, "failed": 0})

    def update(self, symbols=None, **kw):
        return self._verb("update", symbols=list(symbols or ()), **kw)

    def update_crypto(self, symbols=None, **kw):
        return self._verb("update_crypto", symbols=list(symbols or ()), **kw)

    def update_futures(self, products=None, **kw):
        return self._verb("update_futures", products=list(products or ()), **kw)

    def update_dataset(self, name, **kw):
        return self._verb("update_dataset", dataset=name, **kw)

    def update_datasets(self, names=None, **kw):
        self.calls.append(("update_datasets", {"names": list(names or ())}))
        return self.results.get("update_datasets",
                                {name: {"success": 1, "failed": 0} for name in (names or ())})

    def crypto_symbols(self, **kw):
        return ["BTCUSDT", "OLDUSDT"]

    def _get_connector(self, source):
        return self

    def list_symbols(self, **kw):
        return [{"symbol": "AAPL"}]


def _bars(root, source, symbol, dates, *, timeframe="1d", adjusted=True):
    store = ParquetStore(root)
    store.ensure_dirs(source, timeframe, adjusted)
    pd.DataFrame({"time": pd.to_datetime(dates), "open": 1.0, "high": 1.0, "low": 1.0,
                  "close": 1.0, "volume": 100.0, "symbol": symbol}).to_parquet(
        store._symbol_path(source, timeframe, adjusted, symbol), index=False)


def _stocks(root, *, ends=None, stamp="2026-12-04"):
    ends = ends or {"AAPL": "2026-12-04"}
    for symbol, end in ends.items():
        _bars(root, "alpaca", symbol, [d for d in SESSIONS if d <= pd.Timestamp(end)])
    ParquetStore(root)._state_path("alpaca").write_text(json.dumps(
        {s: {"1d": {"adjusted": {"end": str(e)}}} for s, e in ends.items()}))
    (root / "alpaca" / "meta.json").write_text(json.dumps({"adj_refreshed_date": stamp}))


# ── 3: the shared adjusted lane is check-only ────────────────────────

def test_a_live_adjusted_lane_is_never_written_only_checked(tmp_path):
    """update() writes the adjusted files that live and paper read. A certifier must not call it."""
    _stocks(tmp_path)
    client = Recorder(tmp_path)
    result = fdsync.run(tmp_path, client=client, datasets=["stocks_daily"], now=NOW)
    assert client.calls == [], "a check-only dataset calls no updater at all"
    assert result["stocks_daily"]["status"] == "ok"
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")


# ── 4 and 10: a returned failure is never silently fine ─────────────

def _one_futures_symbol(root, end):
    """A kept dataset of exactly one symbol, so its straggler limit is zero."""
    source = "databento/futures"
    _bars(root, source, "ES.n.0", SESSIONS, adjusted=False)
    ParquetStore(root)._state_path(source).write_text(
        json.dumps({"ES.n.0": {"1d": {"raw": {"end": end}}}}))
    (root / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "futures_daily", "source": source, "market": "futures", "timeframes": ["1d"],
         "symbols": ["ES.n.0"]}]}))
    return Recorder(root, results={"update_futures": {"success": 0, "failed": 1,
                                                      "failed_symbols": ["ES.n.0"]}})


def test_a_named_failure_whose_data_is_current_does_not_fail_the_dataset(tmp_path):
    """Changed under REVIEW-1129's 12-08 10:54 agreement: a NAMED failure is not fatal, because the
    symbol's own stored end already decides whether it is short. The run only logs the name."""
    client = _one_futures_symbol(tmp_path, "2026-12-04")
    result = fdsync.run(tmp_path, client=client, now=NOW)
    assert result["futures_daily"]["status"] == "ok", result["futures_daily"]["problems"]
    assert fdsync.cutoff(tmp_path, "futures_daily") == pd.Timestamp("2026-12-04")


def test_a_named_failure_that_leaves_the_symbol_short_still_blocks_the_cutoff(tmp_path):
    """The straggler share is what stops it: one symbol owed, so none of them may lag."""
    client = _one_futures_symbol(tmp_path, "2026-12-01")
    result = fdsync.run(tmp_path, client=client, now=NOW)
    assert result["futures_daily"]["status"] == "error"
    assert "ES.n.0" in " ".join(result["futures_daily"]["problems"]) or \
        "short of" in " ".join(result["futures_daily"]["problems"])
    assert fdsync.read_manifest(tmp_path, "futures_daily") is None


def test_a_failure_the_updater_cannot_name_still_fails_the_dataset(tmp_path):
    """The real updaters return {'failed': n}; they do not raise. With no name, nothing can decide
    the symbol is only a straggler, so the whole dataset stops."""
    source = "databento/futures"
    _bars(tmp_path, source, "ES.n.0", SESSIONS, adjusted=False)
    ParquetStore(tmp_path)._state_path(source).write_text(
        json.dumps({"ES.n.0": {"1d": {"raw": {"end": "2026-12-04"}}}}))
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "futures_daily", "source": source, "market": "futures", "timeframes": ["1d"],
         "symbols": ["ES.n.0"]}]}))
    client = Recorder(tmp_path, results={"update_futures": {"success": 0, "failed": 1}})
    result = fdsync.run(tmp_path, client=client, now=NOW)
    assert result["futures_daily"]["status"] == "error"
    assert fdsync.read_manifest(tmp_path, "futures_daily") is None


def test_a_failing_catalog_table_fails_the_crypto_dataset(tmp_path):
    source = "binance/crypto"
    for symbol in ("BTCUSDT", "OLDUSDT"):
        _bars(tmp_path, source, symbol, pd.date_range("2026-11-02", "2026-12-04"), adjusted=False)
    ParquetStore(tmp_path)._state_path(source).write_text(json.dumps(
        {s: {"1d": {"raw": {"end": "2026-12-04"}}} for s in ("BTCUSDT", "OLDUSDT")}))
    client = Recorder(tmp_path, results={"update_datasets": {"funding": {"error": "ban"}}})
    result = fdsync.run(tmp_path, client=client, datasets=["crypto_daily"],
                        listings={"crypto_daily": ["BTCUSDT", "OLDUSDT"]}, now=NOW)
    assert result["crypto_daily"]["status"] == "error"
    assert "funding" in " ".join(result["crypto_daily"]["problems"])


def test_every_advertised_timeframe_must_reach_the_cutoff(tmp_path):
    """Certifying on the first timeframe alone would let a stale 1h lane publish."""
    source = "binance/crypto"
    _bars(tmp_path, source, "BTCUSDT", pd.date_range("2026-11-02", "2026-12-04"), adjusted=False)
    _bars(tmp_path, source, "BTCUSDT", pd.date_range("2026-11-02", "2026-12-01", freq="h"),
          timeframe="1h", adjusted=False)
    ParquetStore(tmp_path)._state_path(source).write_text(json.dumps({"BTCUSDT": {
        "1d": {"raw": {"end": "2026-12-04"}}, "1h": {"raw": {"end": "2026-12-01 23:00:00"}}}}))
    result = fdsync.run(tmp_path, client=Recorder(tmp_path), datasets=["crypto_daily"],
                        listings={"crypto_daily": ["BTCUSDT"]}, now=NOW)
    assert result["crypto_daily"]["status"] == "error"
    assert "1h" in " ".join(result["crypto_daily"]["problems"])


# ── 11: a behind adjusted lane blocks the cutoff ─────────────────────

def test_a_behind_adjusted_stamp_blocks_the_cutoff_instead_of_only_warning(tmp_path):
    _stocks(tmp_path, stamp="2026-11-26")
    result = fdsync.run(tmp_path, client=Recorder(tmp_path), datasets=["stocks_daily"], now=NOW)
    assert result["stocks_daily"]["status"] == "error"
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None


def test_symbols_the_adjusted_pass_could_not_refresh_block_the_cutoff(tmp_path):
    _stocks(tmp_path)
    (tmp_path / "alpaca" / "meta.json").write_text(json.dumps(
        {"adj_refreshed_date": "2026-12-04", "adj_refresh_failed_symbols": ["AAPL"]}))
    result = fdsync.run(tmp_path, client=Recorder(tmp_path), datasets=["stocks_daily"], now=NOW)
    assert result["stocks_daily"]["status"] == "error"
    assert "AAPL" in " ".join(result["stocks_daily"]["problems"])


# ── 9: the crypto roster is what is trading, not what the archive has ──

def test_the_crypto_roster_comes_from_the_specs_snapshot_not_the_archive_listing(tmp_path):
    """Binance Vision lists every contract it ever archived. The specs table the store already keeps
    says which ones are TRADING."""
    source = "binance/crypto"
    for symbol in ("BTCUSDT", "OLDUSDT"):
        _bars(tmp_path, source, symbol, pd.date_range("2026-11-02", "2026-12-04"), adjusted=False)
    ParquetStore(tmp_path)._state_path(source).write_text(json.dumps(
        {s: {"1d": {"raw": {"end": "2026-12-04"}}} for s in ("BTCUSDT", "OLDUSDT")}))
    specs = tmp_path / "binance" / "crypto" / "data" / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    for symbol, status in (("BTCUSDT", "TRADING"), ("OLDUSDT", "SETTLING")):
        # contract_type as the real snapshot writes it: the roster is one family, see
        # tests/test_sync_roster_1209.py. This test is about the status, not the family.
        pd.DataFrame({"time": [pd.Timestamp("2026-12-04")], "available_at": [pd.Timestamp("2026-12-04")],
                      "status": [status], "contract_type": ["PERPETUAL"]}
                     ).to_parquet(specs / f"{symbol}.parquet", index=False)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["crypto_daily"]
    assert fdsync._listing(Recorder(tmp_path), entry) == ["BTCUSDT"]


# ── 16 and 20: config that cannot hurt the store ─────────────────────

def test_a_dataset_name_cannot_escape_the_sync_folder(tmp_path):
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "../escape", "source": "alpaca"}]}))
    with pytest.raises(fdsync.SyncListError, match="name"):
        fdsync.load_list(tmp_path)


def test_two_datasets_cannot_claim_the_same_source_and_timeframe(tmp_path):
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "a", "source": "alpaca", "timeframes": ["1d"]},
        {"name": "b", "source": "alpaca", "timeframes": ["1d"]}]}))
    with pytest.raises(fdsync.SyncListError, match="alpaca"):
        fdsync.load_list(tmp_path)


def test_a_timeframe_given_as_a_string_is_rejected_not_split_into_letters(tmp_path):
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "a", "source": "alpaca", "timeframes": "1d"}]}))
    with pytest.raises(fdsync.SyncListError, match="timeframes"):
        fdsync.load_list(tmp_path)


# ── 19: what the command returns ─────────────────────────────────────

def test_verifying_an_unknown_dataset_name_is_an_error(tmp_path):
    from photondata.__main__ import main

    assert main(["sync", "--path", str(tmp_path), "--dataset", "typo", "--verify"]) != 0


def test_a_deferred_run_returns_non_zero(tmp_path, monkeypatch):
    from photondata.__main__ import main

    _stocks(tmp_path)
    monkeypatch.setattr(fdsync, "_client", lambda root: Recorder(root))
    assert main(["sync", "--path", str(tmp_path), "--dataset", "stocks_daily",
                 "--reserve-gb", "1000000"]) != 0


# ── 1 and 15: the token says something about the files ───────────────

def test_a_replaced_parquet_fails_verification_even_with_unchanged_state(tmp_path):
    """State metadata can replicate ahead of the bars, and a price correction keeps the same end."""
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1")
    assert fdsync.verify(tmp_path, "stocks_daily") == []
    _bars(tmp_path, "alpaca", "AAPL", [d for d in SESSIONS if d <= pd.Timestamp("2026-12-02")])
    assert fdsync.verify(tmp_path, "stocks_daily") == ["files"]


def test_a_token_that_is_gone_is_a_mismatch_not_a_pass(tmp_path):
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1")
    (tmp_path / "alpaca" / "meta.json").write_text(json.dumps({}))
    assert "adj_refreshed_date" in fdsync.verify(tmp_path, "stocks_daily")


# ── 18: a read-only copy can still be verified ───────────────────────

def test_verifying_takes_no_write_lock(tmp_path):
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1")
    lock = tmp_path / "alpaca" / "state.lock"
    if lock.exists():
        lock.unlink()
    assert fdsync.verify(tmp_path, "stocks_daily") == []
    assert not lock.exists(), "verifying a replica must not create a writer lock"


# ── 26: the lock holds across processes ──────────────────────────────

def test_the_run_lock_holds_against_another_process(tmp_path):
    checkout = __import__("pathlib").Path(__file__).resolve().parents[1]
    script = f'''
import importlib.util, sys
from pathlib import Path
wt = Path({str(checkout)!r})
spec = importlib.util.spec_from_file_location("photondata", wt / "__init__.py",
                                              submodule_search_locations=[str(wt)])
pkg = importlib.util.module_from_spec(spec); sys.modules["photondata"] = pkg
spec.loader.exec_module(pkg)
from photondata import sync
with sync.run_lock({str(tmp_path)!r}, "stocks_daily") as held:
    print("held" if held else "stood down")
'''
    with fdsync.run_lock(tmp_path, "stocks_daily") as mine:
        assert mine is True
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "stood down" in done.stdout


# ── 6: a certified read really is offline ────────────────────────────

def test_a_certified_read_turns_off_the_live_bar_too(tmp_path):
    """sync=False alone leaves realtime=True, which can fetch and append today's forming bar."""
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1")
    seen = []
    real = fd.FlexData.get

    def spy(self, symbols=None, **kw):
        seen.append(kw)
        return real(self, symbols, **kw)

    fd.FlexData.get = spy
    try:
        fd.open(tmp_path).get("AAPL", start="2026-11-02", source="alpaca", cutoff="stocks_daily")
    finally:
        fd.FlexData.get = real
    inner = seen[-1]   # the recursive read the cutoff block makes
    assert inner["sync"] is False
    assert inner["realtime"] is False
    assert inner.get("cutoff") is None, "the recursive read must not re-enter the cutoff block"


def test_a_certified_read_refuses_a_universe_until_membership_is_offline(tmp_path):
    """An index universe can still refresh EODHD constituents under sync=False."""
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1")
    with pytest.raises(ValueError, match="universe"):
        fd.open(tmp_path).get(universe="sp500", start="2026-11-02", source="alpaca",
                              cutoff="stocks_daily")


# ── 5: a cutoff only certifies its own inputs ────────────────────────

def test_a_cutoff_cannot_certify_a_different_source_or_timeframe(tmp_path):
    _stocks(tmp_path)
    _bars(tmp_path, "polygon", "AAPL", SESSIONS)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1",
                   source=entry.source, timeframes=entry.timeframes)
    with pytest.raises(fdsync.NotCertified, match="polygon"):
        fd.open(tmp_path).get("AAPL", start="2026-11-02", source="polygon", cutoff="stocks_daily")
    with pytest.raises(fdsync.NotCertified, match="1h"):
        fd.open(tmp_path).get("AAPL", start="2026-11-02", source="alpaca", timeframe="1h",
                              cutoff="stocks_daily")


# ── 7: the clamp ─────────────────────────────────────────────────────

def test_the_clamp_keeps_the_cutoff_day_and_no_bar_after_it(tmp_path):
    """There are bars past the cutoff on disk: the clamp has to actually cut them."""
    _stocks(tmp_path, ends={"AAPL": "2026-12-04"})
    _bars(tmp_path, "alpaca", "AAPL", pd.bdate_range("2026-11-02", "2026-12-11"))
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 24)}, stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1",
                   source=entry.source, timeframes=entry.timeframes)
    with pytest.warns(UserWarning):
        df = fd.open(tmp_path).get("AAPL", start="2026-11-02", end="2026-12-11",
                                   source="alpaca", cutoff="stocks_daily")
    assert df.index.max() == pd.Timestamp("2026-12-04")


def test_an_end_inside_the_cutoff_day_is_not_a_truncation(tmp_path):
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1",
                   source=entry.source, timeframes=entry.timeframes)
    df = fd.open(tmp_path).get("AAPL", start="2026-11-02", end="2026-12-04 18:00",
                               source="alpaca", cutoff="stocks_daily")
    assert df.attrs["photondata_cutoff"]["truncated"] is False


def test_a_timezone_aware_end_does_not_crash_the_clamp(tmp_path):
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1",
                   source=entry.source, timeframes=entry.timeframes)
    with pytest.warns(UserWarning):
        df = fd.open(tmp_path).get("AAPL", start="2026-11-02", end="2026-12-11T00:00:00Z",
                                   source="alpaca", cutoff="stocks_daily")
    assert df.attrs["photondata_cutoff"]["truncated"] is True


# ── 12: a requested symbol that came back empty ──────────────────────

def test_a_requested_straggler_with_no_rows_is_still_reported(tmp_path):
    _stocks(tmp_path, ends={"AAPL": "2026-12-04", "LATE": "2026-11-05"})
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=["LATE"], expected=2,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1", straggler_share=0.6,
                   source=entry.source, timeframes=entry.timeframes)
    with pytest.warns(UserWarning, match="LATE"):
        df = fd.open(tmp_path).get(["AAPL", "LATE"], start="2026-12-02", end="2026-12-04",
                                   source="alpaca", cutoff="stocks_daily")
    assert df.attrs["photondata_cutoff"]["stragglers_touched"] == ["LATE"]


# ── 21: one warning channel, and silence means silent ────────────────

def test_stale_none_reports_in_attrs_without_warning(tmp_path, recwarn):
    _stocks(tmp_path)
    entry = {e.name: e for e in fdsync.load_list(tmp_path)}["stocks_daily"]
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols=fdsync.stored_ends(tmp_path, entry), stragglers=[], expected=1,
                   tokens=fdsync._tokens(tmp_path, entry), run_id="r1",
                   source=entry.source, timeframes=entry.timeframes)
    df = fd.open(tmp_path).get("AAPL", start="2026-11-02", end="2026-12-11", source="alpaca",
                               cutoff="stocks_daily", stale=None)
    assert df.attrs["photondata_cutoff"]["truncated"] is True
    assert [w for w in recwarn if issubclass(w.category, UserWarning)] == []


# ── DECISIONS 309: what the kept list holds ──────────────────────────

def test_the_kept_list_holds_the_five_minute_crypto_tables(tmp_path):
    """DECISIONS 309. metrics_1h is a view of metrics_5m's files and has no updater, so listing it
    would only make update_dataset return its 'this is a view' notice."""
    entries = {entry.name: entry for entry in fdsync.load_list(tmp_path)}
    crypto = entries["crypto_daily"]
    assert "5m" in crypto.timeframes
    assert "metrics_5m" in crypto.tables
    assert "metrics_1h" not in crypto.tables


def test_every_listed_catalog_table_really_has_an_updater(tmp_path):
    """A view has no files of its own; listing one would certify a table nothing updates."""
    from photondata import datasets as ds

    for entry in fdsync.load_list(tmp_path):
        for table in entry.tables:
            assert ds.get_row(table).view_of is None, f"{table} is a view"


# ── the replication leftovers (OWNER Q 3/6: the folder becomes one-way) ──

def test_listing_the_conflict_files_changes_nothing(tmp_path):
    _stocks(tmp_path)
    junk = tmp_path / "alpaca" / "bars" / "1d" / "adjusted" / \
        "AAPL.sync-conflict-20260828-233134-HJLBO2H.parquet"
    junk.write_bytes(b"x" * 10)
    (tmp_path / "alpaca" / "state.sync-conflict-20260828-233139-HJLBO2H.json").write_text("{}")
    found = fdsync.conflict_files(tmp_path)
    assert len(found) == 2
    assert junk.exists(), "listing must not delete anything"


def test_the_command_previews_the_conflict_files_without_confirm(tmp_path, capsys):
    from photondata.__main__ import main

    _stocks(tmp_path)
    junk = tmp_path / "alpaca" / "bars" / "1d" / "adjusted" / \
        "AAPL.sync-conflict-20260828-233134-HJLBO2H.parquet"
    junk.write_bytes(b"x" * 10)
    assert main(["sync", "--path", str(tmp_path), "--clean-conflicts"]) == 0
    assert "1 file" in capsys.readouterr().out
    assert junk.exists(), "a preview must not delete anything"


def test_the_command_deletes_the_conflict_files_only_with_confirm(tmp_path):
    from photondata.__main__ import main

    _stocks(tmp_path)
    junk = tmp_path / "alpaca" / "bars" / "1d" / "adjusted" / \
        "AAPL.sync-conflict-20260828-233134-HJLBO2H.parquet"
    junk.write_bytes(b"x" * 10)
    keep = tmp_path / "alpaca" / "bars" / "1d" / "adjusted" / "AAPL.parquet"
    assert main(["sync", "--path", str(tmp_path), "--clean-conflicts", "--confirm"]) == 0
    assert not junk.exists()
    assert keep.exists(), "a real symbol file must survive"


# ── the real residue is in state.json, not on disk ───────────────────

def _conflicted_state(root):
    """Half of the real alpaca state.json is entries like this: the parquet files they described are
    long gone, but 5966 of its 11957 top-level keys are still conflict names (checked 2026-12-07)."""
    _stocks(tmp := root)
    state = json.loads((tmp / "alpaca" / "state.json").read_text())
    real = dict(state)
    for symbol in ("PPG", "TROW", "FISV"):
        state[f"{symbol}.sync-conflict-20260828-233134-HJLBO2H"] = {
            "1d": {"adjusted": {"last_updated": "2026-08-28", "start": "2016-01-04 00:00:00",
                                "end": "2026-08-27 00:00:00"}}}
    (tmp / "alpaca" / "state.json").write_text(json.dumps(state))
    return real


def test_the_cleanup_counts_the_dead_state_keys_too(tmp_path):
    _conflicted_state(tmp_path)
    files, _, keys = fdsync.conflict_residue(tmp_path)
    assert files == 0, "the conflict parquet files are already gone"
    assert keys == {"alpaca": 3}


def test_a_preview_leaves_every_state_key_in_place(tmp_path, capsys):
    from photondata.__main__ import main

    _conflicted_state(tmp_path)
    before = (tmp_path / "alpaca" / "state.json").read_text()
    assert main(["sync", "--path", str(tmp_path), "--clean-conflicts"]) == 0
    assert "3 dead state entr" in capsys.readouterr().out
    assert (tmp_path / "alpaca" / "state.json").read_text() == before


def test_confirm_drops_only_the_dead_state_keys(tmp_path):
    from photondata.__main__ import main

    real = _conflicted_state(tmp_path)
    assert main(["sync", "--path", str(tmp_path), "--clean-conflicts", "--confirm"]) == 0
    after = json.loads((tmp_path / "alpaca" / "state.json").read_text())
    assert after == real, "every real symbol keeps exactly the entry it had"


def test_the_state_cleanup_writes_under_the_state_lock(tmp_path):
    """A live writer may be merging its own entries into this file at the same time."""
    from photondata import storage

    _conflicted_state(tmp_path)
    used = []
    real = storage.ParquetStore.mutate_state

    def spy(self, source, mutator):
        used.append(source)
        return real(self, source, mutator)

    storage.ParquetStore.mutate_state = spy
    try:
        fdsync.remove_conflict_residue(tmp_path, confirm=True)
    finally:
        storage.ParquetStore.mutate_state = real
    assert used == ["alpaca"]


# ── REVIEW-1129 02:11 condition (1) ──────────────────────────────────

def test_a_hand_written_list_cannot_claim_the_live_adjusted_source(tmp_path):
    """REVIEW-1129, class C: without this, a sync.json entry on alpaca with the flag off would reach
    _update's normal path and call client.update(), which writes the adjusted files live and paper read."""
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "stocks_daily", "source": "alpaca", "timeframes": ["1d"],
         "live_adjusted_lane": False}]}))
    with pytest.raises(fdsync.SyncListError, match="live_adjusted_lane"):
        fdsync.load_list(tmp_path)


def test_the_guard_covers_a_missing_flag_and_a_sub_source(tmp_path):
    for entry in ({"name": "s", "source": "alpaca", "timeframes": ["1d"]},
                  {"name": "s", "source": "alpaca/stocks", "timeframes": ["1d"]}):
        (tmp_path / "sync.json").write_text(json.dumps({"datasets": [entry]}))
        with pytest.raises(fdsync.SyncListError, match="live_adjusted_lane"):
            fdsync.load_list(tmp_path)


def test_a_source_the_live_stack_does_not_read_needs_no_flag(tmp_path):
    """The guard names the shared lane only; research sources stay ordinary datasets."""
    (tmp_path / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "research_daily", "source": "polygon", "timeframes": ["1d"]}]}))
    entries = fdsync.load_list(tmp_path)
    assert [e.name for e in entries] == ["research_daily"]
    assert entries[0].live_adjusted_lane is False


def test_the_default_list_passes_its_own_guard(tmp_path):
    assert {e.name for e in fdsync.load_list(tmp_path)} == {
        "stocks_daily", "futures_daily", "crypto_daily"}
