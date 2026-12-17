"""Tests for FundamentalsStore (Layer 1 raw cache + Layer 2 statements + state)
and for bar-clear / rebuild_state / update state isolation (spec §10 item 2).

Statement DataFrames are built by hand with the spec §3 long schema; fields.py
is intentionally not imported (sibling task).
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photondata.storage import ParquetStore
from photondata._fundamentals.store import FundamentalsStore, STATEMENT_COLUMNS


# ── helpers ───────────────────────────────────────────────────────────

def _stmt_rows(rows: list[dict]) -> pd.DataFrame:
    """Build a canonical long statements DataFrame from partial dicts.

    Missing columns default to NaT (dates) / None. `first_seen` is set by the
    store on upsert, so callers omit it.
    """
    df = pd.DataFrame(rows)
    for col in STATEMENT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NaT if col in (
                "period_end", "vendor_filing_date", "available_date", "first_seen"
            ) else None
    for c in ("period_end", "vendor_filing_date", "available_date"):
        df[c] = pd.to_datetime(df[c])
    return df[[c for c in STATEMENT_COLUMNS if c != "first_seen"]]


def _payload(rev: dict) -> dict:
    return {"General": {"Code": "AAPL"}, "Financials": rev}


@pytest.fixture
def store(tmp_path):
    return FundamentalsStore(tmp_path, source="eodhd")


# ── raw payload cache (Layer 1) ───────────────────────────────────────

class TestSavePayload:
    def test_first_fetch_writes_raw_and_reports_changed(self, store):
        res = store.save_payload("AAPL", _payload({"v": 1}),
                                 fetch_date="2026-01-01")
        assert res["changed"] is True
        assert store._raw_path("AAPL").exists()
        # state not yet written by save_payload
        assert store.get_state("AAPL") is None

    def test_identical_refetch_no_archive_no_change(self, store):
        payload = _payload({"v": 1})
        r1 = store.save_payload("AAPL", payload, fetch_date="2026-01-01")
        store.set_state("AAPL", {"last_fetched": "2026-01-01",
                                 "payload_digest": r1["digest"]})
        r2 = store.save_payload("AAPL", payload, fetch_date="2026-01-02")
        assert r2["changed"] is False
        assert not store._archive_dir("AAPL").exists()

    def test_archive_only_on_digest_change(self, store):
        p1 = _payload({"v": 1})
        r1 = store.save_payload("AAPL", p1, fetch_date="2026-01-01")
        store.set_state("AAPL", {"last_fetched": "2026-01-01",
                                 "payload_digest": r1["digest"]})
        # unchanged -> no archive
        store.save_payload("AAPL", p1, fetch_date="2026-01-02")
        assert not store._archive_dir("AAPL").exists()
        # changed -> archive previous, write new
        r2 = store.save_payload("AAPL", _payload({"v": 2}), fetch_date="2026-01-03")
        assert r2["changed"] is True
        archives = list(store._archive_dir("AAPL").glob("*.json.gz"))
        assert len(archives) == 1
        # archived payload is the PREVIOUS one
        with gzip.open(archives[0], "rt") as f:
            assert json.load(f)["Financials"] == {"v": 1}

    def test_three_same_day_payloads_produce_three_archives(self, store):
        # Three distinct payloads fetched on the same day must not overwrite
        # each other in raw_archive (collision-safe {date}_{digest8} naming).
        digests = []
        for v in (1, 2, 3):
            r = store.save_payload("AAPL", _payload({"v": v}), fetch_date="2026-01-01")
            store.set_state("AAPL", {"last_fetched": "2026-01-01",
                                     "payload_digest": r["digest"]})
            digests.append(r["digest"])
        # v=1 and v=2 got archived (v=3 is current raw); both same-day.
        archives = sorted(store._archive_dir("AAPL").glob("*.json.gz"))
        assert len(archives) == 2
        names = [a.name for a in archives]
        assert all(n.startswith("2026-01-01_") for n in names)
        assert len(set(names)) == 2  # no overwrite

    def test_digest_is_order_independent(self, store):
        d1 = store._digest({"a": 1, "b": 2})
        d2 = store._digest({"b": 2, "a": 1})
        assert d1 == d2


class TestArchiveSequencing:
    def test_archive_names_carry_seq_and_digest(self, store):
        # Same-day fetches gain a monotone {date}_{seq:03d}_{digest8} name.
        for v in (1, 2, 3):
            r = store.save_payload("AAPL", _payload({"v": v}), fetch_date="2026-01-01")
            store.set_state("AAPL", {"last_fetched": "2026-01-01",
                                     "payload_digest": r["digest"]})
        archives = sorted(store._archive_dir("AAPL").glob("*.json.gz"))
        names = [a.name for a in archives]
        assert len(names) == 2  # v=1, v=2 archived (v=3 current)
        # seq token present and zero-padded to 3 digits, in the middle position.
        for n in names:
            parts = n[: -len(".json.gz")].split("_")
            assert parts[0] == "2026-01-01"
            assert parts[1].isdigit() and len(parts[1]) == 3
        assert {n.split("_")[1] for n in names} == {"000", "001"}

    def test_rebuild_order_follows_seq_not_digest_lexical(self, store):
        # Craft same-day payloads whose payload_digest lexical order CONTRADICTS
        # fetch order, so a digest-only sort would rebuild them backwards. The
        # (date, seq) rebuild order must still follow fetch order.
        payloads = [_payload({"net_income": v}) for v in (100, 110, 120)]
        # Confirm the digests do NOT sort in fetch order (else the test is moot).
        digests8 = [store._digest(p)[:8] for p in payloads]
        assert digests8 != sorted(digests8), "fixture must have contradicting digest order"

        def stmt_for(val):
            return _stmt_rows([{
                "field": "net_income", "freq": "q", "period_end": "2025-12-31",
                "vendor_filing_date": "2026-02-10", "available_date": "2026-02-10",
                "available_basis": "vendor_filing", "value": val, "currency": "USD",
            }])

        for p in payloads:
            r = store.save_payload("AAPL", p, fetch_date="2026-01-01")
            store.upsert_statements(
                "AAPL", stmt_for(p["Financials"]["net_income"]),
                first_seen="2026-01-01")
            store.set_state("AAPL", {"last_fetched": "2026-01-01",
                                     "payload_digest": r["digest"]})

        # Snapshots rebuild in fetch order (100, 110, 120), by (date, seq).
        vals = [s[1]["Financials"]["net_income"]
                for s in store.iter_raw_snapshots("AAPL")]
        assert vals == [100, 110, 120]

    def test_unique_tmp_names_differ_per_call(self, store):
        from photondata.storage import atomic_replace

        p = store._raw_path("AAPL")
        with atomic_replace(p) as t1, atomic_replace(p) as t2:
            assert t1 != t2
            assert t1.name.endswith(".tmp") and t2.name.endswith(".tmp")
            t1.write_bytes(b"{}")
            t2.write_bytes(b"{}")
        # No leftover temp files after a normal write.
        store._write_json_gz(p, {"x": 1})
        assert not list(p.parent.glob("*.tmp"))


class TestIterRawSnapshots:
    def test_chronological_and_rebuild(self, store):
        # Three versions over three days; each changes a hand-built statement.
        def payload_for(val):
            return _payload({"net_income": val})

        def stmt_for(val, filing="2026-02-10"):
            return _stmt_rows([{
                "field": "net_income", "freq": "q",
                "period_end": "2025-12-31", "vendor_filing_date": filing,
                "available_date": filing, "available_basis": "vendor_filing",
                "value": val, "currency": "USD",
            }])

        # day 1
        r = store.save_payload("AAPL", payload_for(100), fetch_date="2026-01-05")
        store.upsert_statements("AAPL", stmt_for(100), first_seen="2026-01-05")
        store.set_state("AAPL", {"last_fetched": "2026-01-05",
                                 "payload_digest": r["digest"]})
        # day 2 (value revised)
        r = store.save_payload("AAPL", payload_for(110), fetch_date="2026-01-06")
        store.upsert_statements("AAPL", stmt_for(110), first_seen="2026-01-06")
        store.set_state("AAPL", {"last_fetched": "2026-01-06",
                                 "payload_digest": r["digest"]})
        # day 3 (value revised again)
        r = store.save_payload("AAPL", payload_for(120), fetch_date="2026-01-07")
        store.upsert_statements("AAPL", stmt_for(120), first_seen="2026-01-07")
        store.set_state("AAPL", {"last_fetched": "2026-01-07",
                                 "payload_digest": r["digest"]})

        snaps = list(store.iter_raw_snapshots("AAPL"))
        # two archived + one current, chronological
        assert len(snaps) == 3
        dates = [s[0] for s in snaps]
        assert dates == sorted(dates)
        vals = [s[1]["Financials"]["net_income"] for s in snaps]
        assert vals == [100, 110, 120]

        # Rebuild Layer 2 from snapshots into a FRESH store and compare to the
        # incrementally-upserted result.
        rebuilt = FundamentalsStore(store.root / "rebuild", source="eodhd")
        for ts, pl in store.iter_raw_snapshots("AAPL"):
            fs = ts.date().isoformat()
            rebuilt.upsert_statements("AAPL", stmt_for(pl["Financials"]["net_income"]),
                                      first_seen=fs)
        orig = store.read_statements(["AAPL"])["AAPL"].sort_values(
            "first_seen").reset_index(drop=True)
        rb = rebuilt.read_statements(["AAPL"])["AAPL"].sort_values(
            "first_seen").reset_index(drop=True)
        pd.testing.assert_frame_equal(
            orig[["field", "freq", "period_end", "value", "available_basis"]],
            rb[["field", "freq", "period_end", "value", "available_basis"]],
        )


# ── statements versioning (Layer 2) ───────────────────────────────────

class TestUpsertVersioning:
    def _base(self):
        return _stmt_rows([{
            "field": "revenue", "freq": "q", "period_end": "2025-12-31",
            "vendor_filing_date": "2026-02-01", "available_date": "2026-02-01",
            "available_basis": "vendor_filing", "value": 1000.0, "currency": "USD",
        }])

    def test_roundtrip(self, store):
        n = store.upsert_statements("AAPL", self._base(), first_seen="2026-02-05")
        assert n == 1
        out = store.read_statements(["AAPL"])["AAPL"]
        assert len(out) == 1
        r = out.iloc[0]
        assert r["field"] == "revenue"
        assert r["value"] == 1000.0
        assert r["currency"] == "USD"
        assert r["available_basis"] == "vendor_filing"
        assert pd.Timestamp(r["first_seen"]) == pd.Timestamp("2026-02-05")

    def test_identical_refetch_appends_nothing(self, store):
        store.upsert_statements("AAPL", self._base(), first_seen="2026-02-05")
        n = store.upsert_statements("AAPL", self._base(), first_seen="2026-03-05")
        assert n == 0
        assert len(store.read_statements(["AAPL"])["AAPL"]) == 1

    def test_value_change_appends_observed_version(self, store):
        store.upsert_statements("AAPL", self._base(), first_seen="2026-02-05")
        revised = self._base()
        revised.loc[0, "value"] = 1100.0
        n = store.upsert_statements("AAPL", revised, first_seen="2026-05-05")
        assert n == 1
        out = store.read_statements(["AAPL"])["AAPL"].sort_values("first_seen")
        assert len(out) == 2
        newest = out.iloc[-1]
        assert newest["value"] == 1100.0
        assert newest["available_basis"] == "observed"
        assert pd.Timestamp(newest["available_date"]) == pd.Timestamp("2026-05-05")
        assert pd.Timestamp(newest["first_seen"]) == pd.Timestamp("2026-05-05")

    def test_filing_date_change_appends_version(self, store):
        store.upsert_statements("AAPL", self._base(), first_seen="2026-02-05")
        revised = self._base()
        revised.loc[0, "vendor_filing_date"] = pd.Timestamp("2026-02-03")
        n = store.upsert_statements("AAPL", revised, first_seen="2026-05-05")
        assert n == 1
        out = store.read_statements(["AAPL"])["AAPL"]
        assert len(out) == 2

    def test_currency_change_appends_version(self, store):
        store.upsert_statements("AAPL", self._base(), first_seen="2026-02-05")
        revised = self._base()
        revised.loc[0, "currency"] = "EUR"
        n = store.upsert_statements("AAPL", revised, first_seen="2026-05-05")
        assert n == 1
        out = store.read_statements(["AAPL"])["AAPL"].sort_values("first_seen")
        assert out.iloc[-1]["available_basis"] == "observed"

    def test_new_period_keeps_parse_basis(self, store):
        store.upsert_statements("AAPL", self._base(), first_seen="2026-02-05")
        new_period = _stmt_rows([{
            "field": "revenue", "freq": "q", "period_end": "2026-03-31",
            "vendor_filing_date": "2026-05-01", "available_date": "2026-05-01",
            "available_basis": "vendor_filing", "value": 1200.0, "currency": "USD",
        }])
        n = store.upsert_statements("AAPL", new_period, first_seen="2026-05-05")
        assert n == 1
        out = store.read_statements(["AAPL"])["AAPL"]
        newest = out.sort_values("period_end").iloc[-1]
        # brand-new key -> parse basis retained, not "observed"
        assert newest["available_basis"] == "vendor_filing"

    def test_list_symbols(self, store):
        store.upsert_statements("AAPL", self._base(), first_seen="2026-02-05")
        store.upsert_statements("MSFT", self._base(), first_seen="2026-02-05")
        assert store.list_symbols() == ["AAPL", "MSFT"]


class TestSplitsProfileState:
    def test_splits_roundtrip(self, store):
        df = pd.DataFrame({"date": pd.to_datetime(["2020-08-31"]), "ratio": [4.0]})
        store.write_splits("AAPL", df)
        out = store.read_splits("AAPL")
        assert len(out) == 1
        assert out.iloc[0]["ratio"] == 4.0

    def test_profile_roundtrip(self, store):
        df = pd.DataFrame([{"symbol": "AAPL", "sector": "Tech",
                            "currency_code": "USD", "is_delisted": False}])
        store.write_profile("AAPL", df)
        out = store.read_profiles(["AAPL"])
        assert out.iloc[0]["sector"] == "Tech"

    def test_state_set_get(self, store):
        store.set_state("AAPL", {"last_fetched": "2026-01-01", "status": "ok"})
        assert store.get_state("AAPL")["status"] == "ok"
        assert "AAPL" in store.read_state()

    def test_clear_symbol(self, store):
        store.upsert_statements("AAPL", _stmt_rows([{
            "field": "revenue", "freq": "q", "period_end": "2025-12-31",
            "value": 1.0, "currency": "USD", "available_basis": "vendor_filing",
        }]), first_seen="2026-02-05")
        store.set_state("AAPL", {"status": "ok"})
        store.clear(["AAPL"])
        assert not store._statements_path("AAPL").exists()
        assert store.get_state("AAPL") is None


# ── state isolation vs bar operations (spec §10 item 2) ───────────────

def _hash_tree(root: Path) -> dict[str, str]:
    """Map of relative path -> sha256 for every file under root."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _seed_bar_store(root: Path, source="polygon"):
    """Write a tiny synthetic bar store via ParquetStore, plus its state.json."""
    pq = ParquetStore(root)
    dates = pd.bdate_range("2020-01-01", periods=10)
    df = pd.DataFrame({
        "time": dates, "symbol": "AAPL",
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "volume": 1000.0,
    })
    pq.write_symbol(source, "AAPL", df, "1d", True)
    pq.write_state(source, {"AAPL": {"1d": {"adjusted": {
        "last_updated": "2020-01-15", "start": "2020-01-01", "end": "2020-01-14"}}}})
    return pq


def _seed_fundamentals(root: Path, source="polygon"):
    fs = FundamentalsStore(root, source=source)
    stmt = _stmt_rows([{
        "field": "revenue", "freq": "q", "period_end": "2025-12-31",
        "vendor_filing_date": "2026-02-01", "available_date": "2026-02-01",
        "available_basis": "vendor_filing", "value": 1000.0, "currency": "USD",
    }])
    fs.upsert_statements("AAPL", stmt, first_seen="2026-02-05")
    fs.write_splits("AAPL", pd.DataFrame({"date": pd.to_datetime(["2020-08-31"]),
                                          "ratio": [4.0]}))
    fs.write_profile("AAPL", pd.DataFrame([{"symbol": "AAPL", "currency_code": "USD"}]))
    fs.set_state("AAPL", {"last_fetched": "2026-02-05", "status": "ok"})
    return fs


def _fund_files(root: Path, source="polygon") -> dict[str, str]:
    """Hashes of every fundamentals file + the fundamentals_state.json."""
    src = root / source
    tracked = {}
    fdir = src / "fundamentals"
    if fdir.exists():
        tracked.update(_hash_tree(fdir))
    st = src / "fundamentals_state.json"
    if st.exists():
        tracked["fundamentals_state.json"] = hashlib.sha256(st.read_bytes()).hexdigest()
    return tracked


@pytest.fixture
def fd(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXDATA_PATH", str(tmp_path))
    from photondata.core import FlexData
    return FlexData(str(tmp_path))


class TestBarStateIsolation:
    def test_fundamentals_untouched_by_update(self, fd, tmp_path):
        _seed_bar_store(tmp_path)
        _seed_fundamentals(tmp_path)
        before = _fund_files(tmp_path)
        assert before  # sanity: we actually seeded something
        # update with no connector work possible offline; the state enumeration
        # is what matters. Force zero symbols to avoid network by clearing state
        # is wrong; instead update a symbol set that yields no work quickly.
        try:
            fd.update(symbols=[], source="polygon")
        except Exception:
            pass
        after = _fund_files(tmp_path)
        assert before == after
        # fundamentals must never leak into bar state.json
        assert "fundamentals" not in fd._store.read_state("polygon")

    def test_fundamentals_untouched_by_rebuild_state(self, fd, tmp_path):
        _seed_bar_store(tmp_path)
        _seed_fundamentals(tmp_path)
        before = _fund_files(tmp_path)
        state = fd.rebuild_state(source="polygon", write=True)
        after = _fund_files(tmp_path)
        assert before == after
        assert "fundamentals" not in state
        assert "fundamentals" not in fd._store.read_state("polygon")

    def test_fundamentals_untouched_by_clear_symbol(self, fd, tmp_path):
        _seed_bar_store(tmp_path)
        _seed_fundamentals(tmp_path)
        before = _fund_files(tmp_path)
        fd.clear(symbols=["AAPL"], source="polygon")
        after = _fund_files(tmp_path)
        assert before == after

    def test_fundamentals_untouched_by_clear_timeframe(self, fd, tmp_path):
        _seed_bar_store(tmp_path)
        _seed_fundamentals(tmp_path)
        before = _fund_files(tmp_path)
        fd.clear(timeframe="1d", source="polygon")
        after = _fund_files(tmp_path)
        assert before == after

    def test_fundamentals_untouched_by_clear_source(self, fd, tmp_path):
        _seed_bar_store(tmp_path)
        _seed_fundamentals(tmp_path)
        before = _fund_files(tmp_path)
        # source-wide clear used to shutil.rmtree the whole source dir.
        fd.clear(source="polygon", confirm=True)
        after = _fund_files(tmp_path)
        assert before == after
        # bar data really was removed
        assert not (tmp_path / "polygon" / "bars").exists()
        # fundamentals subtree survives
        assert (tmp_path / "polygon" / "fundamentals").exists()

    def test_fundamentals_untouched_by_clear_global(self, fd, tmp_path):
        _seed_bar_store(tmp_path)
        _seed_fundamentals(tmp_path)
        before = _fund_files(tmp_path)
        fd.clear(confirm=True)  # global
        after = _fund_files(tmp_path)
        assert before == after
        assert not (tmp_path / "polygon" / "bars").exists()
        assert (tmp_path / "polygon" / "fundamentals").exists()
