"""The nightly sync's kept list, per-dataset cutoff manifest and read clamp.

The contract these tests pin down:
  * a cutoff is published only after every symbol file of the run is in place;
  * the cutoff advances past named stragglers, but not past too many of them;
  * the kept universe keeps symbols the vendor listing has dropped (no survivorship);
  * nothing about the live/paper read path changes unless a reader asks for a cutoff.
"""
import json

import pandas as pd
import pytest

from photondata import sync as fdsync
from photondata.storage import ParquetStore


def _write_bars(root, source, symbol, dates, *, adjusted=True, timeframe="1d"):
    store = ParquetStore(root)
    store.ensure_dirs(source, timeframe, adjusted)
    frame = pd.DataFrame({"time": pd.to_datetime(dates), "close": 1.0, "symbol": symbol})
    frame.to_parquet(store._symbol_path(source, timeframe, adjusted, symbol), index=False)


def _state(root, source, entries):
    path = ParquetStore(root)._state_path(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))


# ── the kept list ────────────────────────────────────────────────────

def test_kept_list_falls_back_to_the_built_in_defaults(tmp_path):
    entries = fdsync.load_list(tmp_path)
    assert entries, "the built-in list must name at least one dataset"
    assert all(entry.name and entry.source for entry in entries)


def test_kept_list_reads_the_store_config_when_present(tmp_path):
    (tmp_path / "sync.json").write_text(json.dumps({
        "datasets": [{"name": "research_daily", "source": "polygon", "timeframes": ["1d"]}]
    }))
    entries = fdsync.load_list(tmp_path)
    assert [entry.name for entry in entries] == ["research_daily"]
    assert entries[0].timeframes == ("1d",)


def test_a_malformed_kept_list_is_an_error_not_a_silent_default(tmp_path):
    (tmp_path / "sync.json").write_text('{"datasets": [{"source": "alpaca"}]}')
    with pytest.raises(fdsync.SyncListError):
        fdsync.load_list(tmp_path)


# ── the universe keeps the dead ──────────────────────────────────────

def test_kept_universe_keeps_stored_symbols_the_listing_has_dropped(tmp_path):
    """A delisted name is gone from the vendor's active listing (core.download_all lists
    symbol_status='active' only), so the universe is the union with what is already stored."""
    _write_bars(tmp_path, "alpaca", "AAPL", pd.bdate_range("2026-12-01", "2026-12-04"))
    _write_bars(tmp_path, "alpaca", "DEAD", pd.bdate_range("2026-11-03", "2026-11-07"))
    universe = fdsync.kept_universe(tmp_path, source="alpaca", timeframe="1d", listed=["AAPL", "NEW"])
    assert universe == ["AAPL", "DEAD", "NEW"]


def test_kept_universe_drops_sync_conflict_artifacts(tmp_path):
    _write_bars(tmp_path, "alpaca", "AAPL", pd.bdate_range("2026-12-01", "2026-12-04"))
    _write_bars(tmp_path, "alpaca", "AAPL.sync-conflict-20260828-233134-HJLBO2H",
                pd.bdate_range("2026-12-01", "2026-12-04"))
    universe = fdsync.kept_universe(tmp_path, source="alpaca", timeframe="1d", listed=[])
    assert universe == ["AAPL"]


# ── the cutoff manifest ──────────────────────────────────────────────

def test_content_token_follows_the_stored_ends_not_the_file_bytes(tmp_path):
    first = fdsync.content_token({"AAPL": ("2026-12-04", 5), "MSFT": ("2026-12-04", 5)})
    same = fdsync.content_token({"MSFT": ("2026-12-04", 5), "AAPL": ("2026-12-04", 5)})
    moved = fdsync.content_token({"AAPL": ("2026-12-05", 6), "MSFT": ("2026-12-04", 5)})
    assert first == same, "the token must not depend on dict order"
    assert first != moved


def test_a_published_manifest_names_its_cutoff_stragglers_holes_and_tokens(tmp_path):
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 5), "DEAD": ("2026-11-07", 5)},
                   stragglers=["DEAD"], holes=["MSFT"],
                   tokens={"state": "abc", "adj_refreshed_date": "2026-12-04"},
                   run_id="r1", straggler_share=0.5)
    manifest = fdsync.read_manifest(tmp_path, "stocks_daily")
    assert manifest["stragglers"] == ["DEAD"]
    assert manifest["holes"] == ["MSFT"]
    assert manifest["tokens"]["adj_refreshed_date"] == "2026-12-04"
    assert manifest["symbols"] == 2
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")


def test_no_manifest_means_no_cutoff(tmp_path):
    assert fdsync.read_manifest(tmp_path, "stocks_daily") is None
    assert fdsync.cutoff(tmp_path, "stocks_daily") is None


def test_too_many_stragglers_refuse_to_advance_the_cutoff(tmp_path):
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-03",
                   symbols={f"S{i}": ("2026-12-03", 5) for i in range(100)},
                   stragglers=[], tokens={"state": "a"}, run_id="r0")
    with pytest.raises(fdsync.TooManyStragglers):
        fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                       symbols={f"S{i}": ("2026-12-04", 6) for i in range(100)},
                       stragglers=[f"S{i}" for i in range(20)],
                       tokens={"state": "b"}, run_id="r1", straggler_share=0.01)
    kept = fdsync.read_manifest(tmp_path, "stocks_daily")
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-03"), \
        "the old cutoff must survive a bad run"
    assert kept["run_id"] == "r0"


def test_a_small_dataset_allows_at_most_one_straggler(tmp_path):
    """Without the floor a four-symbol dataset allows one, not five: a floor of five would have let
    three of four required symbols lag while the cutoff still advanced."""
    four = {f"S{i}": ("2026-12-04", 6) for i in range(4)}
    assert fdsync.SyncEntry(name="d", source="s").straggler_limit(4) == 1
    with pytest.raises(fdsync.TooManyStragglers):
        fdsync.publish(tmp_path, "small", complete_through="2026-12-04", symbols=four,
                       stragglers=["S0", "S1"], tokens={"state": "a"}, run_id="r1")
    assert fdsync.cutoff(tmp_path, "small") is None


def test_a_few_stragglers_still_advance_the_cutoff(tmp_path):
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={f"S{i}": ("2026-12-04", 6) for i in range(100)},
                   stragglers=["S1", "S2"], tokens={"state": "a"}, run_id="r1",
                   straggler_share=0.05)
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")


def test_the_cutoff_never_goes_backwards(tmp_path):
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 6)}, stragglers=[],
                   tokens={"state": "a"}, run_id="r1")
    with pytest.raises(fdsync.CutoffWentBackwards):
        fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-03",
                       symbols={"AAPL": ("2026-12-03", 5)}, stragglers=[],
                       tokens={"state": "b"}, run_id="r2")
    assert fdsync.cutoff(tmp_path, "stocks_daily") == pd.Timestamp("2026-12-04")


def test_the_manifest_is_installed_atomically(tmp_path):
    """A half-written manifest must never be visible: the file is staged beside and replaced."""
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 6)}, stragglers=[],
                   tokens={"state": "a"}, run_id="r1")
    directory = fdsync.manifest_path(tmp_path, "stocks_daily").parent
    assert [p.name for p in directory.glob("*.tmp")] == []
    assert json.loads(fdsync.manifest_path(tmp_path, "stocks_daily").read_text())["run_id"] == "r1"


# ── one run at a time ────────────────────────────────────────────────

def test_a_second_run_of_one_dataset_does_not_start(tmp_path):
    with fdsync.run_lock(tmp_path, "stocks_daily") as first:
        assert first is True
        with fdsync.run_lock(tmp_path, "stocks_daily") as second:
            assert second is False, "a second run must stand down, not wait"


def test_two_different_datasets_run_together(tmp_path):
    with fdsync.run_lock(tmp_path, "stocks_daily") as first:
        with fdsync.run_lock(tmp_path, "crypto_daily") as second:
            assert (first, second) == (True, True)


# ── the stored copy moving under a published cutoff ──────────────────

def test_a_moved_token_is_reported_so_a_restatement_cannot_hide(tmp_path):
    """A vendor restatement rewrites history in place under an unchanged cutoff. The adjusted-refresh
    day stamp is the cheap signal that it happened."""
    fdsync.publish(tmp_path, "stocks_daily", complete_through="2026-12-04",
                   symbols={"AAPL": ("2026-12-04", 6)}, stragglers=[],
                   tokens={"state": "a", "adj_refreshed_date": "2026-12-04"}, run_id="r1")
    assert fdsync.moved_tokens(tmp_path, "stocks_daily",
                               {"state": "a", "adj_refreshed_date": "2026-12-04"}) == []
    assert fdsync.moved_tokens(tmp_path, "stocks_daily",
                               {"state": "a", "adj_refreshed_date": "2026-12-05"}) == ["adj_refreshed_date"]
    # Every RECORDED token is compared, so one that has gone missing counts as moved too.
    assert fdsync.moved_tokens(tmp_path, "stocks_daily", {"state": "a"}) == ["adj_refreshed_date"]
    assert fdsync.moved_tokens(tmp_path, "stocks_daily", {"unknown": "x"}) == \
        ["adj_refreshed_date", "state"]


def test_state_token_follows_a_sources_stored_ends(tmp_path):
    _state(tmp_path, "alpaca", {"AAPL": {"1d": {"adjusted": {"end": "2026-12-04", "rows": 5}}}})
    first = fdsync.state_token(tmp_path, "alpaca", timeframe="1d")
    _state(tmp_path, "alpaca", {"AAPL": {"1d": {"adjusted": {"end": "2026-12-05", "rows": 6}}}})
    assert fdsync.state_token(tmp_path, "alpaca", timeframe="1d") != first


# ── the shared adjusted lane belongs to the live prep ────────────────

def test_the_stock_dataset_is_marked_as_a_live_adjusted_lane(tmp_path):
    """A separate updater refreshes adjusted data read by a trading system: a sync-side
    refresh would stamp the day (core._adj_refresh_target) and the live prep would skip its own pass."""
    entries = {entry.name: entry for entry in fdsync.load_list(tmp_path)}
    assert entries["stocks_daily"].live_adjusted_lane is True
    assert entries["crypto_daily"].live_adjusted_lane is False
