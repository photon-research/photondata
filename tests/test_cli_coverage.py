import json

import pandas as pd

from photondata.__main__ import main
from photondata.storage import ParquetStore


def _write_bars(root, source, symbol, dates, adjusted=True):
    store = ParquetStore(root)
    store.ensure_dirs(source, "1d", adjusted)
    frame = pd.DataFrame({"time": pd.to_datetime(dates), "close": 1.0, "symbol": symbol})
    frame.to_parquet(store._symbol_path(source, "1d", adjusted, symbol), index=False)


def _snapshot(root):
    return sorted((p.relative_to(root).as_posix(), p.stat().st_mtime_ns) for p in root.rglob("*"))


def test_coverage_shows_xnys_gap_and_state_missing_ranges(tmp_path, capsys):
    sessions = pd.bdate_range("2024-03-04", "2024-03-15")  # no US holidays in this span
    gappy = [d for d in sessions if d not in (pd.Timestamp("2024-03-07"), pd.Timestamp("2024-03-08"))]
    _write_bars(tmp_path, "alpaca", "AAPL", sessions)
    _write_bars(tmp_path, "alpaca", "MSFT", gappy)
    (tmp_path / "alpaca" / "state.json").write_text(
        json.dumps({"AAPL": {"missing_ranges": [["2024-03-18", "2024-03-20"]]}})
    )
    before = _snapshot(tmp_path)
    out_csv = tmp_path.parent / "coverage.csv"

    assert main(["coverage", "--path", str(tmp_path), "--source", "alpaca", "--csv", str(out_csv)]) == 0

    assert _snapshot(tmp_path) == before  # read only
    text = capsys.readouterr().out
    assert "symbols=2 with_problems=2" in text
    assert "2024-03-07..2024-03-08(2)" in text
    assert "2024-03-18..2024-03-20" in text
    table = pd.read_csv(out_csv)
    # The bigger gap sorts first; both symbols have a problem.
    assert table["symbol"].tolist() == ["MSFT", "AAPL"]
    assert table["missing_days"].tolist() == [2, 0]
    assert table.loc[0, "rows"] == len(gappy)


def test_coverage_futures_ignores_short_gaps_and_flags_long_ones(tmp_path):
    days = pd.bdate_range("2024-01-01", "2024-02-29")
    short = days.drop(pd.DatetimeIndex(["2024-01-15", "2024-01-16"]))  # 2 bdays: not flagged
    long = days[(days < "2024-02-01") | (days > "2024-02-07")]  # 5 bdays missing: flagged
    _write_bars(tmp_path, "databento/futures", "ES", short)
    _write_bars(tmp_path, "databento/futures", "NQ", long)

    from photondata.coverage import coverage_report

    report = coverage_report(tmp_path, sources=["databento/futures"]).set_index("symbol")
    assert not report.loc["ES", "problem"]
    assert report.loc["NQ", "largest_gaps"] == "2024-02-01..2024-02-07(5)"
    assert report.loc["NQ", "gap_rule"] == ">4 bdays"
