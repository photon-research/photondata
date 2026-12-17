"""One listed futures contract's 1m bars (raw_symbol), stored apart from the root's continuous file."""
import types

import pandas as pd
import pytest

from photondata.connectors.databento import DatabentoConnector
from photondata.core import FlexData

COLS = ["time", "open", "high", "low", "close", "volume", "contract"]


def bars(contract, times, close=1.0):
    t = pd.to_datetime(times)
    return pd.DataFrame({"time": t, "open": close, "high": close, "low": close, "close": close,
                         "volume": 1.0, "contract": contract})[COLS]


class FakeDatabento:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def download_contract_1min(self, contract, start, end):
        self.calls.append((contract, start, end))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def store(tmp_path, *answers):
    db = FlexData(str(tmp_path), show_progress=False)
    db._connectors["databento"] = fake = FakeDatabento(answers)
    return db, fake


def test_a_roll_week_minute_of_the_new_contract_is_stored_apart_from_the_root(tmp_path):
    # Z6 -> H7 roll week: the live overlay traded MNQH7 at 2026-12-16 21:02 UTC; the root's continuous file holds Z6
    db, fake = store(tmp_path, bars("MNQH7", ["2026-12-16 21:01", "2026-12-16 21:02"]))
    out = db.sync_futures_contract("MNQH7", "2026-12-11", "2026-12-17")
    assert out == {"contract": "MNQH7", "rows": 2, "downloaded": 2, "end": "2026-12-17T00:00:00",
                   "newest": "2026-12-16T21:02:00"}
    assert fake.calls == [("MNQH7", "2026-12-11T00:00:00", "2026-12-17T00:00:00")]
    got = db.read_futures_contract("MNQH7", "2026-12-16 21:02", "2026-12-16 21:03")
    assert list(got.columns) == COLS and got["time"].tolist() == [pd.Timestamp("2026-12-16 21:02")]
    path = db.path / "databento" / "futures" / "contracts" / "1m" / "MNQH7.parquet"
    assert path.exists()
    assert not (db.path / "databento" / "futures" / "bars").exists()          # the root files are not touched
    assert db._store.read_state("databento/futures") == {}


def test_a_rerun_fills_a_minute_published_late_and_keeps_rows_outside_the_window(tmp_path):
    db, _ = store(tmp_path,
                  bars("MNQH7", ["2026-12-15 15:00", "2026-12-16 21:01"]),
                  bars("MNQH7", ["2026-12-16 21:01", "2026-12-16 21:02"], close=2.0))
    db.sync_futures_contract("MNQH7", "2026-12-15", "2026-12-17")
    out = db.sync_futures_contract("MNQH7", "2026-12-16", "2026-12-17")          # 21:02 was late the first time
    got = db.read_futures_contract("MNQH7")
    assert got["time"].tolist() == pd.to_datetime(["2026-12-15 15:00", "2026-12-16 21:01", "2026-12-16 21:02"]).tolist()
    assert got["close"].tolist() == [1.0, 2.0, 2.0] and out["newest"] == "2026-12-16T21:02:00"


def test_an_empty_answer_keeps_what_is_stored(tmp_path):
    db, _ = store(tmp_path, bars("MESH7", ["2026-12-15 15:00"]), bars("MESH7", []))
    db.sync_futures_contract("MESH7", "2026-12-15", "2026-12-16")
    out = db.sync_futures_contract("MESH7", "2026-12-16", "2026-12-17")
    assert out["rows"] == 1 and out["downloaded"] == 0 and len(db.read_futures_contract("MESH7")) == 1
    db2, _ = store(tmp_path / "b", bars("MESH7", []))
    assert db2.sync_futures_contract("MESH7", "2026-12-16", "2026-12-17")["newest"] is None
    assert db2.read_futures_contract("MESH7").empty


def test_aware_times_are_converted_to_utc(tmp_path):
    db, fake = store(tmp_path, bars("MNQH7", ["2026-12-16 21:02"]))
    db.sync_futures_contract("MNQH7", pd.Timestamp("2026-12-16 09:30", tz="America/New_York"),
                             pd.Timestamp("2026-12-16 17:00", tz="America/New_York"))
    assert fake.calls[0][1:] == ("2026-12-16T14:30:00", "2026-12-16T22:00:00")


@pytest.mark.parametrize("bad", ["MNQ", "MNQ.n.0", "../x", "mnqh7", "", "MNQH"])
def test_only_a_listed_contract_name_is_accepted(tmp_path, bad):
    db, fake = store(tmp_path)
    with pytest.raises(ValueError):
        db.sync_futures_contract(bad, "2026-12-16", "2026-12-17")
    with pytest.raises(ValueError):
        db.read_futures_contract(bad)
    assert fake.calls == []


def test_the_connector_asks_databento_for_the_raw_symbol(monkeypatch):
    seen = {}
    raw = pd.DataFrame({"ts_event": pd.to_datetime(["2026-12-16 21:02"], utc=True), "open": [1.0], "high": [2.0],
                        "low": [0.5], "close": [1.5], "volume": [3]}).set_index("ts_event")

    def get_range(**kw):
        seen.update(kw)
        return types.SimpleNamespace(to_df=lambda: raw)

    fake_db = types.SimpleNamespace(Historical=lambda key: types.SimpleNamespace(
        timeseries=types.SimpleNamespace(get_range=get_range)))
    monkeypatch.setattr("photondata.connectors.databento._import_databento", lambda: fake_db)
    out = DatabentoConnector(api_key="test").download_contract_1min("MNQH7", "2026-12-16", "2026-12-17")
    assert seen["stype_in"] == "raw_symbol" and seen["symbols"] == ["MNQH7"] and seen["schema"] == "ohlcv-1m"
    assert seen["dataset"] == "GLBX.MDP3"
    assert out.to_dict("records") == [{"time": pd.Timestamp("2026-12-16 21:02"), "open": 1.0, "high": 2.0,
                                       "low": 0.5, "close": 1.5, "volume": 3, "contract": "MNQH7"}]


def test_a_window_rerun_drops_a_minute_no_longer_served_and_keeps_the_end_row(tmp_path):
    db, _ = store(tmp_path,
                  bars("MNQH7", ["2026-12-16 20:59", "2026-12-16 21:00", "2026-12-16 21:01"]),
                  bars("MNQH7", ["2026-12-16 20:59"], close=3.0))
    db.sync_futures_contract("MNQH7", "2026-12-16 20:00", "2026-12-16 21:02")
    db.sync_futures_contract("MNQH7", "2026-12-16 20:59", "2026-12-16 21:01")   # 21:01 is the exclusive end
    got = db.read_futures_contract("MNQH7")
    assert got["time"].tolist() == pd.to_datetime(["2026-12-16 20:59", "2026-12-16 21:01"]).tolist()
    assert got["close"].tolist() == [3.0, 1.0]


PUBLICATION_LAG = RuntimeError("422 data_end_after_available_end\nThe dataset GLBX.MDP3 has data available up to "
                               "'2026-12-16T22:30:00.000000000Z'.")
LICENCE_LAG = RuntimeError("422 dataset_unavailable_range\nPart or all of your request for dataset 'GLBX.MDP3' requires "
                           "a subscription and/or license to access. Try again with an end time before "
                           "2026-12-16T22:30:00.000000000Z.")


def test_an_evening_refresh_ahead_of_publication_stores_up_to_the_available_end(tmp_path):
    for err in (PUBLICATION_LAG, LICENCE_LAG):
        db, fake = store(tmp_path / type(err).__name__ / str(id(err)), err, bars("MNQH7", ["2026-12-16 21:02"]))
        db.sync_futures_contract("MNQH7", "2026-12-16 21:00", "2026-12-17 00:00")
        assert fake.calls[1] == ("MNQH7", "2026-12-16T21:00:00", "2026-12-16T22:29:00")   # one finished bar behind
        assert db.read_futures_contract("MNQH7")["time"].tolist() == [pd.Timestamp("2026-12-16 21:02")]


def test_a_licence_cut_at_a_day_edge_stores_the_days_before(tmp_path):
    db, fake = store(tmp_path, LICENCE_LAG, LICENCE_LAG, bars("MNQH7", ["2026-12-15 21:02"]))
    out = db.sync_futures_contract("MNQH7", "2026-12-15 00:00", "2026-12-17 00:00")
    assert fake.calls[2] == ("MNQH7", "2026-12-15T00:00:00", "2026-12-16T00:00:00")
    assert out["end"] == "2026-12-16T00:00:00" and out["newest"] == "2026-12-15T21:02:00"


def test_nothing_newer_available_replaces_nothing_and_other_errors_raise(tmp_path):
    db, _ = store(tmp_path, bars("MNQH7", ["2026-12-16 22:40"]), PUBLICATION_LAG, RuntimeError("500 boom"))
    db.sync_futures_contract("MNQH7", "2026-12-16 22:00", "2026-12-17 00:00")
    path = db.path / "databento" / "futures" / "contracts" / "1m" / "MNQH7.parquet"
    before = path.read_bytes()
    out = db.sync_futures_contract("MNQH7", "2026-12-16 22:30", "2026-12-17 00:00")   # available end 22:30
    assert path.read_bytes() == before and out["newest"] == "2026-12-16T22:40:00"
    assert out["downloaded"] == 0 and db.read_futures_contract("MNQH7")["time"].tolist() == [pd.Timestamp("2026-12-16 22:40")]
    with pytest.raises(RuntimeError, match="boom"):
        db.sync_futures_contract("MNQH7", "2026-12-16 22:00", "2026-12-17 00:00")
    assert len(db.read_futures_contract("MNQH7")) == 1
