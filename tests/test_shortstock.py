"""Synthetic IBKR-format sample; all download tests use a fake FTP transport."""
from pathlib import Path

import pandas as pd
import pytest

import photondata as fd


SAMPLE = (Path(__file__).parent / "fixtures/ibkr_shortstock/synthetic_usa.txt").read_bytes()


def test_public_api_exists():
    assert hasattr(fd, "download_shortstock")
    assert hasattr(fd, "shortstock")


def parse(payload=SAMPLE):
    from photondata._shortstock import parse_shortstock
    return parse_shortstock(payload, downloaded_at="2026-10-13T13:27:46Z")


class FakeFTP:
    payload = SAMPLE

    def __init__(self, host, timeout):
        assert host == "ftp2.interactivebrokers.com"
        assert timeout > 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def login(self, user, passwd):
        assert (user, passwd) == ("shortstock", "")

    def retrbinary(self, command, callback):
        assert command == "RETR usa.txt"
        callback(self.payload[:100])
        callback(self.payload[100:])


@pytest.fixture
def db(tmp_path, monkeypatch):
    from photondata import _shortstock as shortstock
    monkeypatch.setattr(shortstock, "FTP", FakeFTP)
    monkeypatch.setattr(shortstock, "_now", lambda: pd.Timestamp("2026-10-13T13:27:46Z"))
    monkeypatch.setattr(FakeFTP, "payload", SAMPLE)
    return fd.open(tmp_path)


def test_parse_lossless_text_and_numbers():
    rows = parse()
    assert len(rows) == 4
    assert rows.raw_line.tolist() == SAMPLE.decode().splitlines()[2:-1]
    assert rows.loc[0, "raw_SYM"] == "TESTBOND"
    assert rows.loc[0, "raw_REBATERATE"] == "3.5000"
    assert rows.loc[1, "raw_AVAILABLE"] == ">10000000"
    assert rows.loc[1, "available_shares"] == 10000000
    assert bool(rows.loc[1, "available_at_least"])
    assert not bool(rows.loc[0, "available_at_least"])
    assert rows.loc[1, "rebate_rate"] == -0.75
    assert pd.isna(rows.loc[2, "fee_rate"])
    assert rows.loc[2, "raw_FEERATE"] == "NA"
    assert rows.loc[2, "raw_FIGI"] == ""
    assert rows.loc[0, "conid"] == 900001
    assert rows.loc[0, "isin"] == "XXTEST000001"
    assert (rows.file_timestamp == pd.Timestamp("2026-10-13T13:25:21Z")).all()
    assert (rows.downloaded_at == pd.Timestamp("2026-10-13T13:27:46Z")).all()
    assert rows.attrs["source_header"] == "#BOF|2026.10.13|09:25:21"
    assert rows.attrs["source_footer"] == "#EOF|4"


@pytest.mark.parametrize("payload", [
    b"", SAMPLE.rsplit(b"#EOF", 1)[0],
    SAMPLE.replace(b"#BOF", b"#BAD"),
    SAMPLE.replace(b"#EOF|4", b"#EOF|5"),
    SAMPLE.replace(b"#EOF|4", b"#EOF|no"),
    SAMPLE.replace(b"2026.10.13", b"2026.99.13"),
    SAMPLE.replace(b"2026.10.13|09:25:21", b"2026.11.01|01:25:21"),
    SAMPLE.replace(b"2026.10.13|09:25:21", b"2026.03.08|02:25:21"),
    SAMPLE.replace(b"|CON|", b"|BAD|"),
    SAMPLE.replace(b"900001", b"bad"),
    SAMPLE.replace(b">10000000", b">bad"),
    SAMPLE.replace(b"3.5000", b"garbage"),
    SAMPLE.replace(b"3.5000", b"inf"),
    SAMPLE.replace(b"|BBGTEST00001|", b"|"),
    SAMPLE + b"trailing data\n",
    SAMPLE.replace(b"\nAABB", b"\n\nAABB"),
])
def test_malformed_rejected(payload):
    with pytest.raises(ValueError, match="IBKR shortstock"):
        parse(payload)


def test_unknown_source_columns_preserved():
    lines = SAMPLE.decode().splitlines()
    lines[1] += "EXTRA|"
    lines[2:-1] = [line + "  original value  |" for line in lines[2:-1]]
    rows = parse("\n".join(lines).encode())
    assert (rows.raw_EXTRA == "  original value  ").all()


def test_header_dst_is_new_york():
    rows = parse(SAMPLE.replace(b"2026.10.13", b"2026.12.13"))
    assert rows.file_timestamp.iloc[0] == pd.Timestamp("2026-12-13T14:25:21Z")


def test_download_parquet_roundtrip_and_repeat(db):
    first = db.download_shortstock()
    second = db.download_shortstock()
    assert first != second
    assert len(list(db.path.rglob("*.parquet"))) == 2
    assert first.parent == db.path / "ibkr/shortstock/2026-10-13"
    saved = pd.read_parquet(first)
    assert saved.raw_line.tolist() == parse().raw_line.tolist()
    assert saved.loc[2, "raw_FEERATE"] == "NA"
    assert saved.loc[2, "raw_FIGI"] == ""


def test_invalid_download_stores_nothing(db, monkeypatch):
    monkeypatch.setattr(FakeFTP, "payload", SAMPLE.rsplit(b"#EOF", 1)[0])
    with pytest.raises(ValueError, match="IBKR shortstock"):
        db.download_shortstock()
    assert not list(db.path.rglob("*.parquet"))


def test_transfer_failure_stores_nothing(db, monkeypatch):
    def fail(self, command, callback):
        callback(SAMPLE[:100])
        raise OSError("interrupted transfer")
    monkeypatch.setattr(FakeFTP, "retrbinary", fail)
    with pytest.raises(OSError, match="interrupted"):
        db.download_shortstock()
    assert not list(db.path.rglob("*.parquet"))


def test_asof_uses_file_time_not_download_or_filename(db, monkeypatch):
    db.download_shortstock()
    # Download an older source file later. Sorting archive filenames is wrong.
    monkeypatch.setattr(FakeFTP, "payload", SAMPLE.replace(b"09:25:21", b"09:00:00"))
    older = db.download_shortstock()
    early = db.shortstock(asof="2026-10-13T13:10Z")
    assert early.attrs["snapshot_path"] == str(older)
    assert early.attrs["file_timestamp"] == "2026-10-13T13:00:00+00:00"
    exact = db.shortstock(asof="2026-10-13T13:25:21Z")
    assert exact.file_timestamp.iloc[0] == pd.Timestamp("2026-10-13T13:25:21Z")
    assert not exact.attrs["stale"]
    naive = db.shortstock(asof="2026-10-13 09:25:21")
    assert naive.attrs["file_timestamp"] == exact.attrs["file_timestamp"]
    stale = db.shortstock(asof="2026-10-14T13:25:22Z")
    assert stale.attrs["stale"]
    assert stale.attrs["reason"] == "stale"
    assert not stale.empty
    assert not db.shortstock(asof="2026-10-14T13:25:22Z", max_age="2D").attrs["stale"]


def test_empty_and_before_first_snapshot(db):
    empty = db.shortstock()
    assert empty.empty
    assert empty.attrs["reason"] == "no_snapshots"
    assert empty.attrs["stale"]
    db.download_shortstock()
    empty = db.shortstock(asof="2026-10-13T13:25:20Z")
    assert empty.empty
    assert empty.attrs["reason"] == "no_snapshot_at_or_before_asof"


def test_zero_row_file_is_valid_and_readable(db, monkeypatch):
    lines = SAMPLE.decode().splitlines()
    monkeypatch.setattr(FakeFTP, "payload", ("\n".join(lines[:2]+["#EOF|0"]) + "\n").encode())
    db.download_shortstock()
    result = db.shortstock()
    assert result.empty
    assert result.attrs["reason"] == "empty_snapshot"
    assert result.attrs["row_count"] == 0


def test_module_wrappers(db, monkeypatch):
    monkeypatch.setattr(fd, "_default", db)
    assert fd.download_shortstock().is_file()
    assert len(fd.shortstock()) == 4


def test_invalid_asof_and_age(db):
    for opts in ({"asof": "NaT"}, {"max_age": "NaT"}, {"max_age": "-1D"}):
        with pytest.raises(ValueError):
            db.shortstock(**opts)


def test_bar_clear_preserves_shortstock_archive(tmp_path):
    archive = tmp_path / "ibkr/shortstock/2026-10-13/example.parquet"
    archive.parent.mkdir(parents=True)
    pd.DataFrame({"raw_SYM": ["AAPL"]}).to_parquet(archive)
    fd.open(tmp_path).clear(confirm=True)
    assert archive.exists()
