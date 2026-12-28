"""Reviewed corrections for steps Alpaca's adjusted history lacks or has wrong (data/alpaca_corrections.json)."""
import pandas as pd
import pytest

from photondata._adjusted_repair import correct_known_steps, known_corrections, repair_store
from tests.test_adjusted_repair_1219 import _connector
from tests.test_connector_alpaca import _make_mock_barset, _make_mock_barset_multi

DAYS = ["2018-08-06", "2018-08-07", "2018-08-08", "2018-08-09"]
IGSB = [103.68, 103.65, 51.77, 51.85]       # its 2:1 split of 2018-08-08, as Alpaca gives it adjusted too


def _rows(closes=IGSB, days=DAYS):
    return [{"timestamp": f"{d}T04:00:00Z", "open": c, "high": c, "low": c, "close": c, "volume": 100.0,
             "trade_count": 1, "vwap": c} for d, c in zip(days, closes)]


def _alpaca():
    return _connector(_make_mock_barset(_rows(), "IGSB"), _make_mock_barset(_rows(), "IGSB"))


def test_a_split_alpaca_lacks_is_taken_out_of_price_and_volume():
    df = _alpaca().download_bars("IGSB", "1d", DAYS[0], DAYS[-1], True)
    assert df["close"].tolist() == df["vwap"].tolist() == pytest.approx([51.84, 51.825, 51.77, 51.85])
    assert df["volume"].tolist() == [200.0, 200.0, 100.0, 100.0]        # money traded stays


def test_raw_bars_stay_as_traded():
    df = _alpaca().download_bars("IGSB", "1d", DAYS[0], DAYS[-1], False)
    assert df["close"].tolist() == IGSB and df["volume"].tolist() == [100.0] * 4


def test_a_batch_and_a_read_that_ends_before_the_day_agree_with_the_full_read():
    c = _connector(_make_mock_barset_multi({"IGSB": _rows()[:2], "AAA": _rows()[:2]}), None)
    df = c.download_bars_multi(["IGSB", "AAA"], "1d", DAYS[0], DAYS[1], True).set_index("symbol")
    assert df.loc["IGSB", "close"].tolist() == pytest.approx([51.84, 51.825])
    assert df.loc["AAA", "close"].tolist() == IGSB[:2] and df.loc["AAA", "volume"].tolist() == [100.0] * 2


def test_intraday_bars_change_at_midnight_new_york():
    times = pd.to_datetime(["2018-08-07 19:59", "2018-08-08 00:30", "2018-08-08 13:30"])   # UTC; the second is still 08-07
    bars = pd.DataFrame({"time": times, "close": [100.0, 100.0, 50.0], "volume": [1.0, 1.0, 2.0]})
    assert correct_known_steps(bars, "IGSB", "1m")["close"].tolist() == [50.0, 50.0, 50.0]


def test_a_spin_off_leaves_volume_alone():
    bars = pd.DataFrame({"time": pd.to_datetime(["2016-10-31", "2016-11-01"]), "close": [86.28, 60.69], "volume": [5, 7]})
    out = correct_known_steps(bars, "YUM", "1d")
    assert out["close"].tolist() == pytest.approx([86.28 * 0.7191, 60.69]) and out["volume"].tolist() == [5, 7]


def test_a_spin_off_filed_as_a_reverse_split_gives_the_volume_back():
    # RTX 2020-04-03 (Otis and Carrier): Alpaca doubled every older price and halved the volume.
    bars = pd.DataFrame({"time": pd.to_datetime(["2020-04-02", "2020-04-03"]), "close": [172.02, 49.93], "volume": [5, 7]})
    out = correct_known_steps(bars, "RTX", "1d")
    assert out["close"].tolist() == pytest.approx([86.01 * 0.5898, 49.93]) and out["volume"].tolist() == [10, 7]


def test_weekly_bars_stay_as_alpaca_gives_them():
    # The week of 2018-08-06 opens before the split and closes after it: no one factor fits it.
    bars = pd.DataFrame({"time": pd.to_datetime(["2018-07-30", "2018-08-06"]), "close": [103.7, 51.8]})
    assert correct_known_steps(bars, "IGSB", "1w")["close"].tolist() == [103.7, 51.8]


def _store(tmp_path, adjusted):
    base = tmp_path / "alpaca" / "bars" / "1d"
    for lane, closes in (("adjusted", adjusted), ("raw", IGSB)):
        (base / lane).mkdir(parents=True)
        pd.DataFrame({"time": pd.to_datetime(DAYS), "symbol": "IGSB", "open": closes, "high": closes, "low": closes,
                      "close": closes, "volume": 100.0, "vwap": closes}).to_parquet(base / lane / "IGSB.parquet", index=False)
    return base / "adjusted" / "IGSB.parquet"


def test_repair_store_corrects_a_stored_file_once(tmp_path):
    path = _store(tmp_path, IGSB)
    assert repair_store(tmp_path) == [{"file": "IGSB.parquet", "rows": 4, "corrected": ["2018-08-08"]}]
    assert pd.read_parquet(path)["close"].tolist() == pytest.approx([51.84, 51.825, 51.77, 51.85])
    assert repair_store(tmp_path) == []


def test_repair_store_names_a_step_that_is_neither_old_nor_right(tmp_path):
    # Alpaca mended its side: the list now corrects twice, so the entry has to go.
    path = _store(tmp_path, [25.92, 25.91, 51.77, 51.85])
    before = path.read_bytes()
    (row,) = repair_store(tmp_path)
    assert row["file"] == "IGSB.parquet" and "2018-08-08" in row["error"] and "0.25" in row["error"]
    assert path.read_bytes() == before


def test_repair_store_names_a_file_it_cannot_check(tmp_path):
    path = _store(tmp_path, IGSB)
    pd.read_parquet(path)[:2].to_parquet(path, index=False)
    (row,) = repair_store(tmp_path)
    assert "end before 2018-08-08" in row["error"]
    (tmp_path / "alpaca" / "bars" / "1d" / "raw" / "IGSB.parquet").unlink()
    (row,) = repair_store(tmp_path)
    assert "no raw file" in row["error"]


def test_every_entry_is_complete_and_changes_something():
    for symbol, entries in known_corrections().items():
        for e in entries:
            assert set(e) == {"date", "given", "right", "volume", "reason"}, symbol
            assert e["given"] > 0 and e["volume"] > 0 and abs(e["right"] / e["given"] - 1) > 0.03, symbol
