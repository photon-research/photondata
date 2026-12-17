"""S&P 500 membership continued from SPY holdings after EODHD: a fake holdings file only."""
import io
import json
import zipfile

import pandas as pd
import pytest

import photondata as fd
from photondata._index_continue import parse_spy_holdings


def xlsx(as_of, tickers):
    """A minimal SPY-holdings-shaped .xlsx (inline strings), as State Street lays it out."""
    def row(n, *cells):
        return f'<row r="{n}">' + "".join(
            f'<c r="{c}{n}" t="inlineStr"><is><t>{v}</t></is></c>' for c, v in zip("ABCD", cells)) + "</row>"
    rows = [row(1, "Fund Name:", "SPDR SP 500 ETF Trust"), row(2, "Holdings:", f"As of {as_of}"),
            row(4, "Name", "Ticker", "Identifier", "Weight")]
    rows += [row(5 + i, f"{t} Inc", t, "X", "0.1") for i, t in enumerate(tickers)]
    rows += [row(5 + len(tickers), "US DOLLAR", "CASH_USD", "", "0.0"), row(6 + len(tickers), "Pending", "2602335D")]
    sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
             + "".join(rows) + "</sheetData></worksheet>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet)
    return buf.getvalue()


BASE = [f"S{i:03d}".replace("0", "A").replace("1", "B").replace("2", "C").replace("3", "D").replace("4", "E")
        .replace("5", "F").replace("6", "G").replace("7", "H").replace("8", "I").replace("9", "J") for i in range(500)]


@pytest.fixture
def db(tmp_path):
    db = fd.open(tmp_path)
    events = pd.DataFrame({"symbol": BASE + ["GONE"], "vendor_code": BASE + ["GONE"],
                           "start_date": pd.Timestamp("2010-01-04"), "end_date": [pd.NaT] * 500 + [pd.Timestamp("2020-01-02")],
                           "name": "", "is_active_now": [1] * 500 + [0], "is_delisted": 0})
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=events)
    return db


def members(db, day):
    return set(db.index_members("GSPC.INDX", as_of=day, refresh=False, cache=True, offline=True))


def test_parse_reads_the_as_of_day_and_stock_tickers_only():
    as_of, held = parse_spy_holdings(xlsx("10-Dec-2026", ["AAPL", "BRK.B", "BF-B"]))
    assert as_of == pd.Timestamp("2026-12-10")
    assert sorted(held) == ["AAPL", "BF.B", "BRK.B"]          # cash and odd codes dropped, CQS form


def test_a_join_starts_the_next_session_and_a_leaver_ends_on_the_holdings_day(db):
    held = BASE[1:] + ["NEWCO"]                                 # BASE[0] leaves, NEWCO joins at the 12-11 close
    out = db.continue_sp500_membership(download=lambda: xlsx("11-Dec-2026", held))
    assert out["added"] == ["NEWCO"] and out["removed"] == [BASE[0]] and out["added_from"] == "2026-12-14"
    assert BASE[0] in members(db, "2026-12-11") and "NEWCO" not in members(db, "2026-12-11")
    assert BASE[0] not in members(db, "2026-12-14") and "NEWCO" in members(db, "2026-12-14")
    assert len(members(db, "2026-12-14")) == 500
    meta = json.loads(db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[1].read_text())
    assert meta["spy_holdings_as_of"] == "2026-12-11" and meta["spy_changes"][0]["added"] == ["NEWCO"]
    again = db.continue_sp500_membership(download=lambda: xlsx("11-Dec-2026", BASE))
    assert again["applied"] is False and "NEWCO" in members(db, "2026-12-14")   # same day: nothing changes


@pytest.mark.parametrize("held", [BASE[:400], BASE[25:] + [f"N{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXY"]])
def test_a_short_list_or_a_mass_change_changes_nothing(db, held):
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    before = path.read_bytes()
    with pytest.raises(ValueError):
        db.continue_sp500_membership(download=lambda: xlsx("11-Dec-2026", held))
    assert path.read_bytes() == before


def add_rows(db, rows):
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    ev = pd.read_parquet(path)
    ev = pd.concat([ev, pd.DataFrame(rows).reindex(columns=ev.columns)], ignore_index=True)
    for c in ("start_date", "end_date"):
        ev[c] = pd.to_datetime(ev[c])
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=ev)


def test_a_vendor_scheduled_rebalance_is_kept_whether_holdings_show_it_early_or_late(db):
    # EODHD's own convention: leavers end on the effective day, joins start on it (2026-12-21).
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    ev = pd.read_parquet(path)
    ev.loc[ev.symbol.isin(BASE[:2]), ["end_date", "is_active_now"]] = [pd.Timestamp("2026-12-21"), 0]
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=ev)
    add_rows(db, [{"symbol": s, "vendor_code": s, "start_date": "2026-12-21", "end_date": pd.NaT,
                   "is_active_now": 1, "is_delisted": 0} for s in ("LNG", "ROIV")])
    late = db.continue_sp500_membership(download=lambda: xlsx("18-Dec-2026", BASE))      # pre-trade holdings
    assert late["added"] == [] and late["removed"] == [] and late["unresolved"] == []
    early = db.continue_sp500_membership(download=lambda: xlsx("19-Dec-2026", BASE[2:] + ["LNG", "ROIV"]))
    assert early["added"] == [] and early["removed"] == BASE[:2]                       # leavers end on D
    assert members(db, "2026-12-21") == set(BASE[2:]) | {"LNG", "ROIV"}
    rows = pd.read_parquet(path)
    assert (rows.symbol == "LNG").sum() == 1                                           # no duplicate join


def test_a_retry_after_a_partial_write_adds_nothing_twice(db, monkeypatch):
    import photondata._index_continue as ic
    calls = []
    real = ic.atomic_replace

    def fail_on_meta(path):
        calls.append(path)
        if str(path).endswith(".meta.json"):
            raise OSError("disk full")
        return real(path)
    monkeypatch.setattr(ic, "atomic_replace", fail_on_meta)
    with pytest.raises(OSError):
        db.continue_sp500_membership(download=lambda: xlsx("11-Dec-2026", BASE + ["NEWCO"]))
    monkeypatch.setattr(ic, "atomic_replace", real)
    again = db.continue_sp500_membership(download=lambda: xlsx("11-Dec-2026", BASE + ["NEWCO"]))
    assert again["added"] == [] and again["unresolved"] == []
    rows = pd.read_parquet(db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0])
    assert (rows.symbol == "NEWCO").sum() == 1


def test_a_stored_correction_that_keeps_a_leaver_open_is_reported_unresolved(db):
    add_rows(db, [{"symbol": "SKYD", "vendor_code": "SKYD", "start_date": "2026-10-06", "end_date": pd.NaT,
                   "is_active_now": 1, "is_delisted": 0}])
    held = BASE[:-1]                                       # SKYD's override keeps it open; BASE[-1] leaves cleanly
    out = db.continue_sp500_membership(download=lambda: xlsx("11-Dec-2026", held))
    assert "SKYD" in out["unresolved"] and BASE[-1] not in members(db, "2026-12-14")
    again = db.continue_sp500_membership(download=lambda: xlsx("11-Dec-2026", held))
    assert again["applied"] is False and again["unresolved"] == out["unresolved"]   # a rerun still reports it
