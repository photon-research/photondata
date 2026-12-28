"""One store's rename map copied into another store; a broken or much smaller map refuses."""
import json

import pytest

from photondata._rename_copy import copy_rename_map

SEG = {"AMR": [{"ticker": "CTRA", "start": None, "end": "2021-02-03", "origin": "alpaca"},
               {"ticker": "AMR", "start": "2021-02-04", "end": None, "origin": "alpaca"}]}
NEW = {"META": [{"ticker": "FB", "start": None, "end": "2022-06-08", "origin": "alpaca"},
                {"ticker": "META", "start": "2022-06-09", "end": None, "origin": "alpaca"}]}


def put(root, data):
    p = root / "alpaca" / "symbol_renames.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data) if isinstance(data, dict) else data)
    return p


def test_a_grown_map_is_copied(tmp_path):
    put(tmp_path / "src", {**SEG, **NEW})
    dst = put(tmp_path / "dst", SEG)
    out = copy_rename_map(tmp_path / "src", tmp_path / "dst")
    assert out == {"copied": True, "entries": 2, "added": ["META"], "dropped": [], "changed": []}
    assert json.loads(dst.read_text()) == {**SEG, **NEW}
    assert copy_rename_map(tmp_path / "src", tmp_path / "dst")["copied"] is False   # equal: nothing written


def test_a_routine_rekey_or_drop_is_copied_with_one_warning(tmp_path, caplog):
    # VIAC -> PARA: the writer rebuilds its entries, so the old key goes and a new one comes
    viac = {"VIAC": [{"ticker": "CBS", "start": None, "end": "2019-12-04", "origin": "alpaca"},
                     {"ticker": "VIAC", "start": "2019-12-05", "end": None, "origin": "alpaca"}]}
    para = {"PARA": [{"ticker": "VIAC", "start": None, "end": "2022-02-15", "origin": "alpaca"},
                     {"ticker": "PARA", "start": "2022-02-16", "end": None, "origin": "alpaca"}]}
    put(tmp_path / "src", {**SEG, **para, **NEW})
    dst = put(tmp_path / "dst", {**SEG, **viac})
    with caplog.at_level("WARNING", logger="photondata._rename_copy"):
        out = copy_rename_map(tmp_path / "src", tmp_path / "dst")
    assert out["copied"] is True and out["dropped"] == ["VIAC"] and sorted(out["added"]) == ["META", "PARA"]
    assert json.loads(dst.read_text()) == {**SEG, **para, **NEW}
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "VIAC" in caplog.records[0].getMessage()


def many(n):
    return {f"K{i:02d}": [{"ticker": f"K{i:02d}", "start": "2020-01-02", "end": None, "origin": "alpaca"}]
            for i in range(n)}


def changed(n):   # the first n of 10 entries get another history
    out = many(10)
    for k in list(out)[:n]:
        out[k] = [{"ticker": k, "start": "2021-01-04", "end": None, "origin": "alpaca"}]
    return out


def broken_segment(seg, next_start="2020-01-02"):   # a historical segment of K00's chain, then its current one
    out = many(10)
    out["K00"] = [{"ticker": "J00", "start": None, "end": "2019-12-31", "origin": "alpaca", **seg},
                  {"ticker": "K00", "start": next_start, "end": None, "origin": "alpaca"}]
    return out


@pytest.mark.parametrize("src", [{}, many(3), "{not json", {"AMR": "bad"}, changed(6),
                                 broken_segment({"start": "2019-10-06", "end": "2019-10-05"}),
                                 broken_segment({"start": "2019-10-06", "end": "2019-9-30"}),    # reversed, not lexical
                                 broken_segment({"end": "2019-11-31"}, next_start=None),        # no such day
                                 broken_segment({"end": ""}), broken_segment({"end": "NaT"}),
                                 broken_segment({"ticker": ["J00"]})])
def test_a_broken_or_much_smaller_map_changes_nothing(tmp_path, src):
    put(tmp_path / "src", src)
    dst = put(tmp_path / "dst", many(10))
    before = dst.read_bytes()
    with pytest.raises(ValueError):
        copy_rename_map(tmp_path / "src", tmp_path / "dst")
    assert dst.read_bytes() == before
