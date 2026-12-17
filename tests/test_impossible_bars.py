from unittest.mock import Mock

import pandas as pd
import pytest

from photondata.core import FlexData
from tests.test_batch_b5 import bars


def _vendor(kind):
    df = bars(["2026-12-03", "2026-12-04", "2026-12-07"])
    if kind == "negative":       # 12-07 Alpaca IP adjusted history: bars before the last negative (high >= low here)
        df.loc[:1, ["open", "high", "low", "close"]] = [-10., -9., -11., -10.]
    else:                        # high < low
        df.loc[0, ["high", "low"]] = [9., 11.]
    return df


@pytest.mark.parametrize("kind", ["negative", "inverted"])
def test_red_refresh_keeps_the_stored_file_when_the_vendor_sends_impossible_bars(tmp_path, monkeypatch, caplog, kind):
    db = FlexData(str(tmp_path), show_progress=False)
    source, good, bad = "alpaca", "AAA", "IP"
    times = ["2026-12-03", "2026-12-04"]
    for symbol in (good, bad):
        for adjusted in (False, True):
            db._store.write_symbol(source, symbol, bars(times), "1d", adjusted)
            db._store.apply_state_updates(source, [(symbol, "1d", adjusted, times[0], times[-1])])
    before = db._store.read_symbol(source, bad, "1d", True)
    connector = Mock()
    connector.download_bars = Mock(side_effect=lambda sym, *a: _vendor(kind) if sym == bad
                                   else bars(["2026-12-03", "2026-12-04", "2026-12-07"]))
    monkeypatch.setattr(db, "_get_connector", lambda *a: connector)
    monkeypatch.setattr(db, "_diff_detect_changed_symbols", lambda *a, **k: [good, bad])

    result = db.refresh_adjusted(source, force=True)[source]

    assert result["failed_symbols"] == [bad]                  # warn, and the rest of the refresh goes on
    assert result["refreshed"] == 1
    pd.testing.assert_frame_equal(db._store.read_symbol(source, bad, "1d", True), before)
    assert len(db._store.read_symbol(source, good, "1d", True)) == 3
    assert "Refusing alpaca/IP 1d" in result["failure_reasons"][bad]


def test_red_a_futures_source_may_still_store_negative_prices(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    df = bars(["2020-04-17", "2020-04-20"])
    df.loc[1, ["open", "high", "low", "close"]] = [-10., -5., -40., -37.]   # CL 2020-04-20
    db._store.write_symbol("databento/futures", "CL", df, "1d", False)
    assert db._store.read_symbol("databento/futures", "CL", "1d", False)["close"].iloc[-1] == -37.


def test_red_an_old_stored_bad_row_does_not_block_new_good_bars(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    old = bars(["2026-12-03", "2026-12-04"])
    old.loc[0, ["high", "low"]] = [9., 11.]
    path = db._store._symbol_path("alpaca", "1d", True, "AAA")
    db._store.ensure_dirs("alpaca", "1d", True)
    old.assign(symbol="AAA").to_parquet(path, index=False)          # stored before the guard existed
    db._store.upsert_symbol("alpaca", "AAA", bars(["2026-12-07"]), "1d", True)
    db._store.replace_span("alpaca", "AAA", bars(["2026-12-08"]), "1d", True)
    assert len(db._store.read_symbol("alpaca", "AAA", "1d", True)) == 4
    with pytest.raises(ValueError, match="Refusing alpaca/AAA 1d"):
        bad = bars(["2026-12-09"]); bad.loc[0, "close"] = -1.
        db._store.upsert_symbol("alpaca", "AAA", bad, "1d", True)


@pytest.mark.parametrize("source, timeframe", [("eodhd", "1d"), ("alpaca", "1m")])
def test_red_bond_yields_and_intraday_bars_are_not_checked(tmp_path, source, timeframe):
    db = FlexData(str(tmp_path), show_progress=False)
    df = bars(["2026-12-07 15:00"]); df.loc[0, ["open", "high", "low", "close"]] = [-0.5, -0.4, -0.6, -0.5]
    db._store.write_symbol(source, "DE10Y", df, timeframe, False)
    assert db._store.read_symbol(source, "DE10Y", timeframe, False)["close"].iloc[-1] == -0.5


def test_red_a_full_refresh_carrying_an_already_stored_bad_row_still_writes(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    old = bars(["2023-08-16", "2026-12-04"])
    old.loc[0, ["open", "high", "low", "close"]] = [-10., -9., -11., -10.]   # JTAI: stored like this since July
    path = db._store._symbol_path("alpaca", "1d", True, "JTAI")
    db._store.ensure_dirs("alpaca", "1d", True)
    old.assign(symbol="JTAI").to_parquet(path, index=False)
    full = pd.concat([old, bars(["2026-12-07"])], ignore_index=True)      # vendor resends the old bad row
    db._store.write_symbol("alpaca", "JTAI", full, "1d", True)
    assert len(db._store.read_symbol("alpaca", "JTAI", "1d", True)) == 3


def test_red_a_close_only_stored_file_with_the_same_negative_row_still_writes(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    path = db._store._symbol_path("alpaca", "1d", True, "JTAI")
    db._store.ensure_dirs("alpaca", "1d", True)
    pd.DataFrame({"time": pd.DatetimeIndex(["2023-08-16"]), "close": [-10.], "symbol": "JTAI"}).to_parquet(path, index=False)
    full = bars(["2023-08-16", "2026-12-07"])
    full.loc[0, ["open", "high", "low", "close"]] = [-10., -9., -11., -10.]
    db._store.write_symbol("alpaca", "JTAI", full, "1d", True)
    assert len(db._store.read_symbol("alpaca", "JTAI", "1d", True)) == 2
