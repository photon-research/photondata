"""A roster name the store has never held is a NAMED straggler, not a thrown-away night.

REVIEW-1129 2026-12-10 00:17 (2). On 12-09 the crypto night died on exactly this: the venue had
listed contracts the store had never held, ``late_lanes`` called every one of them a fatal problem,
and no cutoff could publish. The nine real ones were filled in by hand, but the next listing would do
it again, and silently: the updater reports a symbol it skipped as a success, because it only tops up
a lane that already exists (``core.py`` ``update_crypto``).

So a name with no lane at all is reported where a person will see it, as a straggler on the dataset's
own list, and the straggler share still bounds how many of them a cutoff tolerates. A name that HAS a
lane and is behind stays fatal: that is the stale 1h lane under a current daily cutoff which
``late_lanes`` exists to catch.
"""
import json

import pandas as pd

from photondata import sync as fdsync
from photondata.storage import ParquetStore
from tests.test_sync_review_1206 import NOW, Recorder, _bars

SOURCE = "binance/crypto"
DAYS = pd.date_range("2026-11-02", "2026-12-04")
HOURS = pd.date_range("2026-11-02", "2026-12-04 23:00", freq="h")
FIVES = pd.date_range("2026-11-02", "2026-12-04 23:55", freq="5min")


def _list(root):
    """The crypto dataset without its catalog tables: this is about lanes, and an empty store has no
    table data at all, so every table would be behind and drown the straggler list."""
    (root / "sync.json").write_text(json.dumps({"datasets": [
        {"name": "crypto_daily", "source": SOURCE, "timeframes": ["1d", "1h", "5m"],
         "market": "crypto"}]}))


def _held(root, *symbols):
    """Symbols with all three advertised lanes current to the cutoff."""
    state = {}
    for symbol in symbols:
        _bars(root, SOURCE, symbol, DAYS, adjusted=False)
        _bars(root, SOURCE, symbol, HOURS, timeframe="1h", adjusted=False)
        _bars(root, SOURCE, symbol, FIVES, timeframe="5m", adjusted=False)
        state[symbol] = {"1d": {"raw": {"end": "2026-12-04"}},
                         "1h": {"raw": {"end": "2026-12-04 23:00:00"}},
                         "5m": {"raw": {"end": "2026-12-04 23:55:00"}}}
    ParquetStore(root)._state_path(SOURCE).write_text(json.dumps(state))


def test_a_newly_listed_name_with_no_lane_is_a_named_straggler(tmp_path):
    _list(tmp_path)
    _held(tmp_path, "BTCUSDT", "ETHUSDT")
    result = fdsync.run(tmp_path, client=Recorder(tmp_path), datasets=["crypto_daily"],
                        listings={"crypto_daily": ["BTCUSDT", "ETHUSDT", "NEWUSDT"]}, now=NOW)

    row = result["crypto_daily"]
    assert row["status"] == "ok", f"a brand new listing must not throw the night away: {row}"
    assert "NEWUSDT" in row["stragglers"], "the new name has to be visible, not silent"
    manifest = fdsync.read_manifest(tmp_path, "crypto_daily")
    assert manifest["stragglers"] == ["NEWUSDT"]
    assert fdsync.straggler_list(tmp_path, "crypto_daily") == ["NEWUSDT"]


def test_too_many_names_with_no_lane_still_stop_the_cutoff(tmp_path):
    """The share is the bound: one new listing is a straggler, a hundred is a broken roster."""
    _list(tmp_path)
    _held(tmp_path, "BTCUSDT")
    listing = ["BTCUSDT"] + [f"NEW{i}USDT" for i in range(20)]
    result = fdsync.run(tmp_path, client=Recorder(tmp_path), datasets=["crypto_daily"],
                        listings={"crypto_daily": listing}, now=NOW)

    assert result["crypto_daily"]["status"] == "error"
    assert fdsync.read_manifest(tmp_path, "crypto_daily") is None


def test_a_lane_that_exists_but_lags_is_still_fatal(tmp_path):
    """Unchanged: a stale 1h lane under a current daily cutoff is a fault, not a straggler."""
    _list(tmp_path)
    _held(tmp_path, "BTCUSDT")
    state = json.loads(ParquetStore(tmp_path)._state_path(SOURCE).read_text())
    state["BTCUSDT"]["1h"]["raw"]["end"] = "2026-12-01 23:00:00"
    ParquetStore(tmp_path)._state_path(SOURCE).write_text(json.dumps(state))

    result = fdsync.run(tmp_path, client=Recorder(tmp_path), datasets=["crypto_daily"],
                        listings={"crypto_daily": ["BTCUSDT"]}, now=NOW)

    assert result["crypto_daily"]["status"] == "error"
    assert "1h" in " ".join(result["crypto_daily"]["problems"])
