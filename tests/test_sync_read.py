"""``fd.get(cutoff=...)``: the opt-in certified read.

What this pins down:
  * ``cutoff=None``, the default, is exactly the read live and paper do today;
  * a request past the cutoff is reported BEFORE it is clamped, so a missed night cannot pass quietly;
  * a straggler, a hole or a moved token the read touches is reported;
  * a certified read never downloads.
"""
import json

import pandas as pd
import pytest

import photondata as fd
from photondata import sync as fdsync
from photondata.storage import ParquetStore

SESSIONS = pd.bdate_range("2026-11-02", "2026-12-04")
CUTOFF = pd.Timestamp("2026-12-04")


def _bars(root, symbol, dates):
    store = ParquetStore(root)
    store.ensure_dirs("alpaca", "1d", True)
    frame = pd.DataFrame({"time": pd.to_datetime(dates), "open": 1.0, "high": 1.0, "low": 1.0,
                          "close": 1.0, "volume": 100.0, "symbol": symbol})
    frame.to_parquet(store._symbol_path("alpaca", "1d", True, symbol), index=False)


@pytest.fixture
def store(tmp_path):
    _bars(tmp_path, "AAPL", SESSIONS)
    _bars(tmp_path, "LATE", [d for d in SESSIONS if d <= pd.Timestamp("2026-12-01")])
    _bars(tmp_path, "GAPPY", [d for d in SESSIONS if d != pd.Timestamp("2026-11-18")])
    state = {s: {"1d": {"adjusted": {"end": "2026-12-04", "rows": len(SESSIONS)}}}
             for s in ("AAPL", "GAPPY")}
    state["LATE"] = {"1d": {"adjusted": {"end": "2026-12-01", "rows": 20}}}
    ParquetStore(tmp_path)._state_path("alpaca").write_text(json.dumps(state))
    (tmp_path / "alpaca" / "meta.json").write_text(json.dumps({"adj_refreshed_date": "2026-12-04"}))
    fdsync.publish(tmp_path, "stocks_daily", complete_through=CUTOFF,
                   symbols={"AAPL": ("2026-12-04", 24), "LATE": ("2026-12-01", 20),
                            "GAPPY": ("2026-12-04", 23)},
                   stragglers=["LATE"], holes=["GAPPY"], retired=[], expected=3,
                   tokens=fdsync._tokens(tmp_path, fdsync.load_list(tmp_path)[0]),
                   run_id="r1", straggler_share=0.5)
    return tmp_path


def _read(root, symbols, **kw):
    kw.setdefault("source", "alpaca")
    kw.setdefault("realtime", False)
    return fd.open(root).get(symbols, start="2026-11-02", **kw)


# ── the default read does not move ───────────────────────────────────

def test_without_a_cutoff_the_read_is_the_one_live_and_paper_do(store):
    plain = _read(store, "AAPL", sync=False, end="2026-12-04")
    assert "photondata_cutoff" not in plain.attrs
    assert plain.index.max() == pd.Timestamp("2026-12-04")


# ── a request past the cutoff is reported before the clamp ───────────

def test_a_request_past_the_cutoff_warns_and_records_the_truncation(store):
    with pytest.warns(UserWarning, match="stocks_daily"):
        df = _read(store, "AAPL", cutoff="stocks_daily", end="2026-12-11")
    note = df.attrs["photondata_cutoff"]
    assert note["truncated"] is True
    assert note["requested_end"].startswith("2026-12-11")
    assert note["effective_end"].startswith("2026-12-04")
    assert df.index.max() == CUTOFF


def test_a_request_past_the_cutoff_can_raise_instead(store):
    with pytest.raises(fd.StaleDataError, match="2026-12-04"):
        _read(store, "AAPL", cutoff="stocks_daily", end="2026-12-11", stale="raise")


def test_an_open_ended_request_is_a_truncation_too(store):
    """A missed night is exactly the case where the caller asked for 'up to now'."""
    with pytest.warns(UserWarning):
        df = _read(store, "AAPL", cutoff="stocks_daily", end=None)
    assert df.attrs["photondata_cutoff"]["truncated"] is True


def test_a_request_inside_the_cutoff_is_not_a_truncation(store):
    df = _read(store, "AAPL", cutoff="stocks_daily", end="2026-12-03")
    note = df.attrs["photondata_cutoff"]
    assert note["truncated"] is False
    assert note["complete_through"].startswith("2026-12-04")
    assert df.index.max() == pd.Timestamp("2026-12-03")


# ── what the read says about the copy it got ─────────────────────────

def test_a_straggler_the_read_touches_is_reported(store):
    with pytest.warns(UserWarning, match="LATE"):
        df = _read(store, ["AAPL", "LATE"], cutoff="stocks_daily", end="2026-12-04")
    assert df.attrs["photondata_cutoff"]["stragglers_touched"] == ["LATE"]


def test_a_straggler_the_read_does_not_touch_is_not_reported(store):
    df = _read(store, "AAPL", cutoff="stocks_daily", end="2026-12-04")
    assert df.attrs["photondata_cutoff"]["stragglers_touched"] == []


def test_a_hole_the_read_touches_is_reported(store):
    with pytest.warns(UserWarning, match="GAPPY"):
        df = _read(store, ["AAPL", "GAPPY"], cutoff="stocks_daily", end="2026-12-04")
    assert df.attrs["photondata_cutoff"]["holes_touched"] == ["GAPPY"]


def test_a_moved_token_is_reported_so_a_restatement_cannot_pass_as_the_certified_copy(store):
    """A vendor restatement rewrites history in place under an unchanged cutoff."""
    (store / "alpaca" / "meta.json").write_text(json.dumps({"adj_refreshed_date": "2026-12-05"}))
    with pytest.warns(UserWarning, match="adj_refreshed_date"):
        df = _read(store, "AAPL", cutoff="stocks_daily", end="2026-12-04")
    assert df.attrs["photondata_cutoff"]["tokens_moved"] == ["adj_refreshed_date"]


# ── guards ───────────────────────────────────────────────────────────

def test_a_certified_read_never_downloads_even_when_asked_to(store, monkeypatch):
    def no_network(*a, **kw):   # pragma: no cover - the point is that it is never reached
        raise AssertionError("a certified read must not touch a connector")

    monkeypatch.setattr("photondata.core.get_connector", no_network)
    df = _read(store, "AAPL", cutoff="stocks_daily", end="2026-12-04", sync=True)
    assert df.index.max() == CUTOFF


def test_a_dataset_with_no_cutoff_cannot_be_read_as_certified(store):
    with pytest.raises(fdsync.NoCutoff, match="crypto_daily"):
        _read(store, "AAPL", cutoff="crypto_daily", end="2026-12-04")


def test_an_unknown_dataset_name_is_rejected(store):
    with pytest.raises(fdsync.SyncListError):
        _read(store, "AAPL", cutoff="nope", end="2026-12-04")


def test_a_plain_read_never_loads_the_sync_machinery(store, tmp_path):
    """The proof that the live and paper read path did not move: with cutoff=None, nothing of
    photondata.sync is even imported. Run in a fresh interpreter, since this test module imports it."""
    import subprocess
    import sys
    from pathlib import Path

    checkout = Path(__file__).resolve().parents[1]
    script = f'''
import importlib.util, sys
from pathlib import Path
wt = Path({str(checkout)!r})
spec = importlib.util.spec_from_file_location("photondata", wt / "__init__.py",
                                              submodule_search_locations=[str(wt)])
pkg = importlib.util.module_from_spec(spec); sys.modules["photondata"] = pkg
spec.loader.exec_module(pkg)
df = pkg.open({str(store)!r}).get("AAPL", start="2026-11-02", end="2026-12-04",
                                  source="alpaca", sync=False, realtime=False)
assert not df.empty
loaded = [name for name in sys.modules if name.startswith("photondata.sync")]
assert loaded == [], loaded
print("clean")
'''
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "clean" in done.stdout
