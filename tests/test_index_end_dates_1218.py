"""Stored index end dates are the last member day: vendor (EODHD) ends are the first day out (S&P fix 12-18)."""
import pandas as pd
import pyarrow.parquet as pq
import pytest

from photondata._index_end_dates import convert_file, convert_store, is_marked, to_last_day_in
from photondata.core import FlexData

OPEN = pd.Timestamp("2262-04-11")


def vendor_events():
    rows = [  # symbol, start, end (vendor: first day out), active
        ("ARE", "2017-03-20", "2026-12-21", 0), ("MOS", "2011-09-23", "2026-12-21", 0),
        ("LNG", "2026-12-21", OPEN, 1), ("ROIV", "2026-12-21", OPEN, 1), ("KEEP", "2000-01-03", OPEN, 1),
        ("DD", "2026-12-16", pd.NaT, 1),
        ("HNZ", "1990-01-02", "2013-06-07", 0), ("PGN", "1990-01-02", "2012-07-02", 0),
        ("PEAK", "2008-03-31", "2024-03-01", 0), ("DOC", "2024-03-01", OPEN, 1),
        ("XRX", "2000-01-03", "2018-05-01", 0), ("XRX", "2018-05-01", "2020-01-02", 0),   # same-day re-entry
    ]
    return pd.DataFrame({"symbol": [r[0] for r in rows], "vendor_code": [r[0] for r in rows],
                         "start_date": pd.to_datetime([r[1] for r in rows]),
                         "end_date": pd.to_datetime([r[2] for r in rows]),
                         "name": "", "is_active_now": [r[3] for r in rows], "is_delisted": 0})


def members(ev, day):
    day = pd.Timestamp(day)
    end = ev["end_date"].fillna(OPEN)
    return set(ev.loc[(ev["start_date"] <= day) & (end >= day), "symbol"])


def test_a_leaver_ends_the_day_before_the_effective_day_and_joins_are_kept():
    out = to_last_day_in(vendor_events())
    assert {"ARE", "MOS"} <= members(out, "2026-12-18")                  # Friday: last member session
    assert not {"ARE", "MOS"} & members(out, "2026-12-21")              # effective day: out
    assert {"LNG", "ROIV"} <= members(out, "2026-12-21")
    by = out.set_index("symbol")
    assert by.loc["ARE", "end_date"] == pd.Timestamp("2026-12-20")
    assert by.loc["KEEP", "end_date"] == OPEN and pd.isna(by.loc["DD", "end_date"])   # open ends as they were


def test_merger_leavers_follow_the_rule_and_peak_hands_doc_over_on_monday():
    out = to_last_day_in(vendor_events())
    by = out.groupby("symbol").first()
    assert by.loc["HNZ", "end_date"] == pd.Timestamp("2013-06-06")      # S&P replaced it after 06-06 (GM)
    assert by.loc["PGN", "end_date"] == pd.Timestamp("2012-07-01")      # after Friday 06-29 (STX)
    assert by.loc["PEAK", "end_date"] == pd.Timestamp("2024-03-03")      # no gap before DOC
    assert by.loc["DOC", "start_date"] == pd.Timestamp("2024-03-04")
    assert members(out, "2024-03-01") & {"PEAK", "DOC"} == {"PEAK"}
    assert members(out, "2024-03-04") & {"PEAK", "DOC"} == {"DOC"}


def test_a_same_day_re_entry_stays_continuous():
    out = to_last_day_in(vendor_events())
    for day in ("2018-04-30", "2018-05-01", "2018-05-02"):
        assert "XRX" in members(out, day)
    assert "XRX" not in members(out, "2020-01-02")


def write(path, df):
    df.to_parquet(path, index=False)
    return path


def test_a_file_is_converted_once_with_the_mark_inside_the_parquet(tmp_path):
    p = write(tmp_path / "GSPC.INDX.parquet", vendor_events())
    schema = pq.read_schema(p)
    out = convert_file(p)
    assert out["ends_moved"] == 7                                        # ARE, MOS, HNZ, PGN, PEAK, both XRX
    assert is_marked(pq.read_schema(p))
    assert pq.read_schema(p).remove_metadata().equals(schema.remove_metadata())   # column types kept
    before = p.read_bytes()
    with pytest.raises(ValueError, match="already"):
        convert_file(p)
    assert p.read_bytes() == before


def test_an_interrupted_conversion_leaves_the_file_unchanged_and_a_retry_moves_each_end_once(tmp_path, monkeypatch):
    p = write(tmp_path / "GSPC.INDX.parquet", vendor_events())
    before = p.read_bytes()

    def broken(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr("photondata.storage.os.replace", broken)   # fails at the publication step
    with pytest.raises(OSError):
        convert_file(p)
    assert p.read_bytes() == before
    monkeypatch.undo()
    convert_file(p)
    assert pd.read_parquet(p).set_index("symbol").loc["ARE", "end_date"] == pd.Timestamp("2026-12-20")


def test_convert_store_converts_each_eodhd_file_and_skips_converted_ones(tmp_path):
    d = tmp_path / "indices" / "eodhd"
    d.mkdir(parents=True)
    write(d / "GSPC.INDX.parquet", vendor_events())
    write(d / "GSPC.parquet", vendor_events())
    first = convert_store(tmp_path)
    assert [x["ends_moved"] for x in first] == [7, 7]
    assert all("skipped" in x for x in convert_store(tmp_path))


@pytest.mark.parametrize("cache", [True, False])
def test_a_vendor_refresh_returns_and_stores_last_member_days(tmp_path, monkeypatch, cache):
    db = FlexData(str(tmp_path), show_progress=False)
    c = db._get_connector("eodhd")
    monkeypatch.setattr(c, "get_constituents_history", lambda **_: [
        {"Code": "ARE", "StartDate": "2017-03-20", "EndDate": "2026-12-21", "IsActiveNow": 0, "IsDelisted": 0},
        {"Code": "LNG", "StartDate": "2026-12-21", "EndDate": None, "IsActiveNow": 1, "IsDelisted": 0},
    ])
    ev = db.index_constituent_events("GSPC.INDX", refresh=True, cache=cache)
    assert ev.set_index("symbol").loc["ARE", "end_date"] == pd.Timestamp("2026-12-20")
    if cache:
        path = db._index_cache_paths(provider="eodhd", index="GSPC.INDX")[0]
        assert is_marked(pq.read_schema(path))
        assert db.index_members("GSPC.INDX", as_of="2026-12-21", offline=True) == ["LNG"]
        assert db.index_members("GSPC.INDX", as_of="2026-12-18", offline=True) == ["ARE"]


def test_removals_our_continuation_wrote_are_not_moved_again(tmp_path):
    import json
    ev = vendor_events()
    ev.loc[ev.symbol.isin(["ARE", "MOS"]), "end_date"] = pd.Timestamp("2026-12-18")   # continuation: last day in
    p = write(tmp_path / "GSPC.INDX.parquet", ev)
    (tmp_path / "GSPC.INDX.meta.json").write_text(json.dumps(
        {"spy_changes": [{"as_of": "2026-12-18", "added": [], "removed": ["ARE", "MOS"]}]}))
    convert_file(p)
    by = pd.read_parquet(p).set_index("symbol")
    assert by.loc["ARE", "end_date"] == pd.Timestamp("2026-12-18") == by.loc["MOS", "end_date"]
