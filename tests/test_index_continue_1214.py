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
        .replace("5", "F").replace("6", "G").replace("7", "H").replace("8", "I").replace("9", "J") for i in range(503)]   # 503 tickers, as the real index


@pytest.fixture
def db(tmp_path):
    db = fd.open(tmp_path)
    events = pd.DataFrame({"symbol": BASE + ["GONE"], "vendor_code": BASE + ["GONE"],
                           "start_date": pd.Timestamp("2010-01-04"), "end_date": [pd.NaT] * len(BASE) + [pd.Timestamp("2020-01-02")],
                           "name": "", "is_active_now": [1] * len(BASE) + [0], "is_delisted": 0})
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
    out = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", held))
    assert out["added"] == ["NEWCO"] and out["removed"] == [BASE[0]] and out["added_from"] == "2026-12-14"
    assert BASE[0] in members(db, "2026-12-11") and "NEWCO" not in members(db, "2026-12-11")
    assert BASE[0] not in members(db, "2026-12-14") and "NEWCO" in members(db, "2026-12-14")
    assert len(members(db, "2026-12-14")) == 503
    meta = json.loads(db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[1].read_text())
    assert meta["spy_holdings_as_of"] == "2026-12-11" and meta["spy_changes"][0]["added"] == ["NEWCO"]
    again = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE))
    assert again["applied"] is False and "NEWCO" in members(db, "2026-12-14")   # same day: nothing changes


@pytest.mark.parametrize("held", [BASE[:400], BASE[25:] + [f"N{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXY"]])
def test_a_short_list_or_a_mass_change_changes_nothing(db, held):
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    before = path.read_bytes()
    with pytest.raises(ValueError):
        db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", held))
    assert path.read_bytes() == before


def add_rows(db, rows):
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    ev = pd.read_parquet(path)
    ev = pd.concat([ev, pd.DataFrame(rows).reindex(columns=ev.columns)], ignore_index=True)
    for c in ("start_date", "end_date"):
        ev[c] = pd.to_datetime(ev[c])
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=ev)


def test_a_vendor_scheduled_rebalance_is_kept_whether_holdings_show_it_early_or_late(db):
    # Stored convention: leavers end on their last member day (vendor effective day 2026-12-21 -> 12-20), joins
    # start on the effective day.
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    ev = pd.read_parquet(path)
    ev.loc[ev.symbol.isin(BASE[:2]), ["end_date", "is_active_now"]] = [pd.Timestamp("2026-12-20"), 0]
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=ev)
    add_rows(db, [{"symbol": s, "vendor_code": s, "start_date": "2026-12-21", "end_date": pd.NaT,
                   "is_active_now": 1, "is_delisted": 0} for s in ("LNG", "ROIV")])
    late = db.continue_sp500_membership(today="2026-12-21", download=lambda: xlsx("17-Dec-2026", BASE))      # pre-trade holdings
    assert late["added"] == [] and late["removed"] == [] and late["unresolved"] == []
    before = pd.read_parquet(path)
    early = db.continue_sp500_membership(today="2026-12-21", download=lambda: xlsx("18-Dec-2026", BASE[2:] + ["LNG", "ROIV"]))
    assert early["added"] == [] and early["removed"] == [] and early["unresolved"] == []
    pd.testing.assert_frame_equal(pd.read_parquet(path), before)                       # the vendor's 12-21 dates stay
    assert members(db, "2026-12-18") == set(BASE)                                      # last member session
    assert members(db, "2026-12-21") == set(BASE[2:]) | {"LNG", "ROIV"}                # the effective day: 503
    assert members(db, "2026-12-22") == set(BASE[2:]) | {"LNG", "ROIV"}
    rows = pd.read_parquet(path)
    assert (rows.symbol == "LNG").sum() == 1                                           # no duplicate join


def test_a_weekday_exit_already_dated_is_not_added_back_from_late_holdings(db):
    # An exit effective Wednesday 2026-12-23 is stored with last member day Tuesday 12-22; Tuesday's holdings may
    # still list the name (a day late). It must not be added back from Wednesday.
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    ev = pd.read_parquet(path)
    ev.loc[ev.symbol == BASE[0], ["end_date", "is_active_now"]] = [pd.Timestamp("2026-12-22"), 0]
    db._write_index_cache(provider="eodhd", index="GSPC.INDX", df=ev)
    out = db.continue_sp500_membership(today="2026-12-23", download=lambda: xlsx("22-Dec-2026", BASE))
    assert out["added"] == [] and out["removed"] == [] and out["unresolved"] == []
    assert BASE[0] in members(db, "2026-12-22") and BASE[0] not in members(db, "2026-12-23")


def test_a_run_keeps_the_end_date_mark(db):
    import pyarrow.parquet as pq
    from photondata._index_end_dates import is_marked
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    assert is_marked(pq.read_schema(path))
    db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE[1:] + ["NEWCO"]))
    assert is_marked(pq.read_schema(path))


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
        db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE + ["NEWCO"]))
    monkeypatch.setattr(ic, "atomic_replace", real)
    again = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE + ["NEWCO"]))
    assert again["added"] == [] and again["unresolved"] == []
    rows = pd.read_parquet(db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0])
    assert (rows.symbol == "NEWCO").sum() == 1


def path_and_bytes(db):
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    return path, path.read_bytes()


def test_a_stored_correction_that_keeps_a_leaver_open_refuses_the_run(db):
    add_rows(db, [{"symbol": "SKYD", "vendor_code": "SKYD", "start_date": "2026-10-06", "end_date": pd.NaT,
                   "is_active_now": 1, "is_delisted": 0}])
    path, before = path_and_bytes(db)
    held = BASE[:-1] + ["NEWCO"]                           # SKYD's override keeps it open; BASE[-1] is replaced
    with pytest.raises(ValueError, match="SKYD"):          # checked before writing: the live file keeps its list
        db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", held))
    assert path.read_bytes() == before


def test_the_file_a_run_before_the_open_sees_is_accepted(db):
    # Monday before the open: Thursday's holdings are the newest State Street has posted
    out = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("10-Dec-2026", BASE + ["NEWCO"]))
    assert out["applied"] is True and out["added_from"] == "2026-12-11"


@pytest.mark.parametrize("as_of,today", [("09-Dec-2026", "2026-12-14"),     # Wednesday's file on Monday: stale
                                         ("15-Dec-2026", "2026-12-14"),     # a file dated after today
                                         ("14-Dec-2026", "2026-12-14"),     # today: its close has not happened
                                         ("19-Dec-2026", "2026-12-21")])    # a Saturday: no session
def test_stale_or_future_holdings_change_nothing(db, as_of, today):
    path, before = path_and_bytes(db)
    with pytest.raises(ValueError, match="stale, future"):
        db.continue_sp500_membership(today=today, download=lambda: xlsx(as_of, BASE + ["NEWCO"]))
    assert path.read_bytes() == before


@pytest.mark.parametrize("short", [3, 20])
def test_a_partial_holdings_file_changes_nothing(db, short):
    # names missing without an index event: within the change limit, but below the fixed 501 floor
    path, before = path_and_bytes(db)
    with pytest.raises(ValueError, match="stocks; not applied"):
        db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE[short:]))
    assert path.read_bytes() == before


def test_the_stored_file_keeps_its_exact_column_types_and_open_end(db):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    ev = pd.read_parquet(path)
    ev["end_date"] = ev["end_date"].fillna(db._INDEX_OPEN_END)
    schema = pa.schema([("symbol", pa.large_string()), ("vendor_code", pa.large_string()),
                        ("start_date", pa.timestamp("us")), ("end_date", pa.timestamp("us")),
                        ("name", pa.large_string()), ("is_active_now", pa.int64()), ("is_delisted", pa.int64())])
    pq.write_table(pa.Table.from_pandas(ev[schema.names], schema=schema, preserve_index=False), path)  # the form an older reader stores
    out = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE + ["NEWCO"]))
    assert out["added"] == ["NEWCO"]
    assert pq.read_schema(path).equals(schema)
    rows = pd.read_parquet(path)
    assert rows.loc[rows.symbol == "NEWCO", "end_date"].tolist() == [db._INDEX_OPEN_END]
    pd.testing.assert_frame_equal(rows.iloc[:len(ev)].reset_index(drop=True), ev[schema.names].reset_index(drop=True),
                                  check_dtype=False)           # the stored rows keep their values
    assert "NEWCO" in members(db, "2026-12-14") and len(members(db, "2026-12-14")) == 504


def test_a_lone_leaver_is_a_real_event_and_is_applied(db):
    # a spin-off leaving without a replacement, or a merger replaced a day later
    out = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE[1:]))
    assert out["removed"] == [BASE[0]] and out["added"] == []
    assert BASE[0] not in members(db, "2026-12-14") and len(members(db, "2026-12-14")) == 502


def test_a_ticker_rename_moves_the_member_in_both_views(db):
    # FB -> META on 12-11: the stored events still say FB, the holdings and the rename map say META
    add_rows(db, [{"symbol": "FB", "vendor_code": "FB", "start_date": "2013-12-23", "end_date": pd.NaT,
                   "is_active_now": 1, "is_delisted": 0}])
    renames = db.path / "alpaca" / "symbol_renames.json"
    renames.parent.mkdir(parents=True, exist_ok=True)
    renames.write_text(json.dumps({"META": [{"ticker": "FB", "start": None, "end": "2026-12-10", "origin": "alpaca"},
                                            {"ticker": "META", "start": "2026-12-11", "end": None, "origin": "alpaca"}]}))
    out = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE + ["META"]))
    assert out["added"] == ["META"] and out["removed"] == ["FB"] and out["unresolved"] == []
    assert "META" in members(db, "2026-12-14") and "FB" not in members(db, "2026-12-14")
    again = db.continue_sp500_membership(today="2026-12-15", download=lambda: xlsx("14-Dec-2026", BASE + ["META"]))
    assert again["applied"] is True and again["added"] == [] and again["removed"] == []   # not frozen the next day


def test_an_applied_removal_logs_one_warning_naming_it(db, caplog):
    with caplog.at_level("WARNING", logger="photondata._index_continue"):
        db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE[1:]))
    warned = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warned) == 1 and BASE[0] in warned[0].getMessage()


def test_the_removal_warning_comes_once_the_file_is_published_even_if_meta_fails(db, monkeypatch, caplog):
    import photondata._index_continue as ic
    real = ic.atomic_replace

    def fail_on_meta(path):
        if str(path).endswith(".meta.json"):
            raise OSError("disk full")
        return real(path)
    monkeypatch.setattr(ic, "atomic_replace", fail_on_meta)
    with caplog.at_level("WARNING", logger="photondata._index_continue"), pytest.raises(OSError):
        db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE[1:]))
    assert BASE[0] not in members(db, "2026-12-14")
    assert any(BASE[0] in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_a_rename_onto_a_reused_ticker_does_not_overflow_the_open_end(db):
    # AAPL -> CERN on 12-11, CERN an older company's ticker: the corrected view merges an open row
    add_rows(db, [{"symbol": "AAPL", "vendor_code": "AAPL", "start_date": "1990-01-02", "end_date": pd.NaT,
                   "is_active_now": 1, "is_delisted": 0},
                  {"symbol": "CERN", "vendor_code": "CERN", "start_date": "2001-01-02", "end_date": "2022-06-08",
                   "is_active_now": 0, "is_delisted": 0}])
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
    table = pq.read_table(path)                            # nanosecond dates, as some stores hold them
    for col in ("start_date", "end_date"):
        table = table.set_column(table.schema.get_field_index(col), col, table[col].cast(pa.timestamp("ns")))
    pq.write_table(table, path)
    renames = db.path / "alpaca" / "symbol_renames.json"
    renames.parent.mkdir(parents=True, exist_ok=True)
    renames.write_text(json.dumps({"CERN": [{"ticker": "AAPL", "start": None, "end": "2026-12-10", "origin": "alpaca"},
                                            {"ticker": "CERN", "start": "2026-12-11", "end": None, "origin": "alpaca"}]}))
    out = db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE + ["CERN"]))
    assert out["added"] == ["CERN"] and out["removed"] == ["AAPL"]
    again = db.continue_sp500_membership(today="2026-12-15", download=lambda: xlsx("14-Dec-2026", BASE + ["CERN"]))
    assert again["applied"] is True and again["added"] == [] and again["removed"] == []


def test_a_bad_day_never_leaves_the_next_good_one_refused(db):
    pad = ["CASH", "USD", "TOTAL", "XA", "XB", "XC", "XD"]
    db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", BASE[2:]))   # 501: short
    db.continue_sp500_membership(today="2026-12-15", download=lambda: xlsx("14-Dec-2026", BASE + pad))  # 510: padded
    back = db.continue_sp500_membership(today="2026-12-16", download=lambda: xlsx("15-Dec-2026", BASE))  # correct
    assert back["added"] == [] and sorted(back["removed"]) == sorted(pad)
    assert members(db, "2026-12-16") == set(BASE)


@pytest.mark.parametrize("held", [BASE[3:], BASE + [f"P{c}" for c in "ABCDEFGH"]])   # 500 and 511
def test_a_count_outside_the_fixed_bounds_changes_nothing(db, held):
    path, before = path_and_bytes(db)
    with pytest.raises(ValueError, match="stocks; not applied"):
        db.continue_sp500_membership(today="2026-12-14", download=lambda: xlsx("11-Dec-2026", held))
    assert path.read_bytes() == before
