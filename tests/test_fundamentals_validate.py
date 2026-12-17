"""Tests for fundamentals/validate.py (plan T7).

Synthetic statements are written through the public ``FundamentalsStore`` and
the utilities are exercised for: perfect quarterly/annual reconciliation,
a broken fiscal year (mismatch flagged), missing quarters (excluded, not
false-flagged), ``available_basis`` distribution correctness, and a coverage
report including a zero-row symbol.
"""
import numpy as np
import pandas as pd
import pytest

from photondata._fundamentals.store import FundamentalsStore, STATEMENT_COLUMNS
from photondata._fundamentals import validate as V


# ── helpers ───────────────────────────────────────────────────────────

def _rows(records: list[dict]) -> pd.DataFrame:
    """Build a canonical long statements frame from partial dicts (first_seen is
    supplied by the store on upsert, so callers omit it)."""
    df = pd.DataFrame(records)
    for col in STATEMENT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NaT if col in (
                "period_end", "vendor_filing_date", "available_date", "first_seen"
            ) else None
    for c in ("period_end", "vendor_filing_date", "available_date"):
        df[c] = pd.to_datetime(df[c])
    return df[[c for c in STATEMENT_COLUMNS if c != "first_seen"]]


def _quarter_ends(fy_end: str) -> list[pd.Timestamp]:
    """Four ~91-day-spaced quarter-ends ending at the fiscal-year close."""
    end = pd.Timestamp(fy_end)
    return [end - pd.Timedelta(days=d) for d in (273, 182, 91, 0)]


def _annual_and_quarters(field: str, fy_end: str, q_values, y_value,
                         *, basis="vendor_filing", freq_q_dates=None) -> list[dict]:
    """Build one annual row + its four quarterly rows for ``field``."""
    ends = freq_q_dates if freq_q_dates is not None else _quarter_ends(fy_end)
    recs = []
    for pe, v in zip(ends, q_values):
        recs.append({
            "field": field, "freq": "q", "period_end": pe,
            "vendor_filing_date": pe + pd.Timedelta(days=40),
            "available_date": pe + pd.Timedelta(days=40),
            "available_basis": basis, "value": float(v), "currency": "USD",
        })
    a_end = pd.Timestamp(fy_end)
    recs.append({
        "field": field, "freq": "y", "period_end": a_end,
        "vendor_filing_date": a_end + pd.Timedelta(days=60),
        "available_date": a_end + pd.Timedelta(days=60),
        "available_basis": basis, "value": float(y_value), "currency": "USD",
    })
    return recs


@pytest.fixture
def store(tmp_path):
    return FundamentalsStore(tmp_path, source="eodhd")


# ── reconciliation ─────────────────────────────────────────────────────

class TestReconciliation:
    def test_perfect_year_is_ok(self, store):
        recs = _annual_and_quarters("revenue", "2023-12-31",
                                    [10, 20, 30, 40], 100)
        store.upsert_statements("AAA", _rows(recs), first_seen="2024-03-01")
        df = V.reconcile_quarterly_vs_annual(store, ["AAA"], fields=("revenue",))
        assert len(df) == 1
        row = df.iloc[0]
        assert row["symbol"] == "AAA"
        assert row["fiscal_year"] == 2023
        assert row["n_quarters"] == 4
        assert row["quarterly_sum"] == pytest.approx(100.0)
        assert row["annual_value"] == pytest.approx(100.0)
        assert abs(row["rel_diff"]) < 1e-9
        assert bool(row["ok"]) is True

    def test_broken_year_is_flagged(self, store):
        # Quarters sum to 100 but annual reports 130 -> 23% off -> not ok.
        recs = _annual_and_quarters("net_income", "2023-12-31",
                                    [25, 25, 25, 25], 130)
        store.upsert_statements("BBB", _rows(recs), first_seen="2024-03-01")
        df = V.reconcile_quarterly_vs_annual(store, ["BBB"],
                                             fields=("net_income",))
        assert len(df) == 1
        row = df.iloc[0]
        assert bool(row["ok"]) is False
        assert row["rel_diff"] == pytest.approx((100 - 130) / 130)

    def test_missing_quarter_excluded_not_flagged(self, store):
        # Only three quarters present -> the year is excluded entirely.
        ends = _quarter_ends("2023-12-31")
        recs = []
        for pe, v in zip(ends[:3], [10, 20, 30]):
            recs.append({
                "field": "revenue", "freq": "q", "period_end": pe,
                "vendor_filing_date": pe + pd.Timedelta(days=40),
                "available_date": pe + pd.Timedelta(days=40),
                "available_basis": "vendor_filing", "value": float(v),
                "currency": "USD",
            })
        recs.append({
            "field": "revenue", "freq": "y",
            "period_end": pd.Timestamp("2023-12-31"),
            "vendor_filing_date": pd.Timestamp("2024-02-28"),
            "available_date": pd.Timestamp("2024-02-28"),
            "available_basis": "vendor_filing", "value": 100.0,
            "currency": "USD",
        })
        store.upsert_statements("CCC", _rows(recs), first_seen="2024-03-01")
        df = V.reconcile_quarterly_vs_annual(store, ["CCC"], fields=("revenue",))
        assert df.empty  # incomplete year is not emitted at all

    def test_non_consecutive_quarters_excluded(self, store):
        # Four quarters but one is spaced far off the fiscal grid (gap > 100d).
        ends = [pd.Timestamp(d) for d in
                ("2023-03-31", "2023-06-30", "2023-09-30", "2024-06-30")]
        recs = _annual_and_quarters("revenue", "2023-12-31", [10, 20, 30, 40],
                                    100, freq_q_dates=ends)
        # Drop the annual mismatch confound by keeping the sum right; the point
        # is the spacing rule excludes the year.
        store.upsert_statements("DDD", _rows(recs), first_seen="2024-03-01")
        df = V.reconcile_quarterly_vs_annual(store, ["DDD"], fields=("revenue",))
        assert df.empty

    def test_zero_annual_value_flagged_nan(self, store):
        recs = _annual_and_quarters("net_income", "2023-12-31",
                                    [1, 2, 3, 4], 0)
        store.upsert_statements("EEE", _rows(recs), first_seen="2024-03-01")
        df = V.reconcile_quarterly_vs_annual(store, ["EEE"],
                                             fields=("net_income",))
        assert len(df) == 1
        row = df.iloc[0]
        assert np.isnan(row["rel_diff"])
        assert bool(row["ok"]) is False

    def test_latest_version_used(self, store):
        # First filing has a wrong annual; a later revision corrects it.
        recs = _annual_and_quarters("revenue", "2023-12-31",
                                    [10, 20, 30, 40], 999)
        store.upsert_statements("FFF", _rows(recs), first_seen="2024-03-01")
        # Restate the annual to 100 (matches the quarters).
        revised = _rows([{
            "field": "revenue", "freq": "y",
            "period_end": pd.Timestamp("2023-12-31"),
            "vendor_filing_date": pd.Timestamp("2024-06-01"),
            "available_date": pd.Timestamp("2024-06-01"),
            "available_basis": "vendor_filing", "value": 100.0,
            "currency": "USD",
        }])
        store.upsert_statements("FFF", revised, first_seen="2024-06-15")
        df = V.reconcile_quarterly_vs_annual(store, ["FFF"], fields=("revenue",))
        assert len(df) == 1
        assert df.iloc[0]["annual_value"] == pytest.approx(100.0)
        assert bool(df.iloc[0]["ok"]) is True

    def test_summarize_reconciliation(self, store):
        store.upsert_statements(
            "AAA", _rows(_annual_and_quarters("revenue", "2023-12-31",
                                              [10, 20, 30, 40], 100)),
            first_seen="2024-03-01")
        store.upsert_statements(
            "BBB", _rows(_annual_and_quarters("revenue", "2023-12-31",
                                              [10, 20, 30, 40], 200)),
            first_seen="2024-03-01")
        df = V.reconcile_quarterly_vs_annual(store, ["AAA", "BBB"],
                                             fields=("revenue",))
        summ = V.summarize_reconciliation(df)
        assert len(summ) == 1
        row = summ.iloc[0]
        assert row["field"] == "revenue"
        assert row["n_years"] == 2
        assert row["n_ok"] == 1
        assert row["n_mismatch"] == 1
        assert row["mismatch_rate"] == pytest.approx(0.5)

    def test_summarize_empty(self):
        out = V.summarize_reconciliation(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == [
            "field", "n_years", "n_ok", "n_mismatch", "mismatch_rate",
            "median_abs_rel_diff"]


# ── filing-date / basis distribution ───────────────────────────────────

class TestFilingReport:
    def test_basis_distribution_and_lag(self, store):
        pe = pd.Timestamp("2023-03-31")
        recs = [
            # plausible vendor filing (lag 40d)
            {"field": "revenue", "freq": "q", "period_end": pe,
             "vendor_filing_date": pe + pd.Timedelta(days=40),
             "available_date": pe + pd.Timedelta(days=40),
             "available_basis": "vendor_filing", "value": 1.0, "currency": "USD"},
            # earnings report basis (lag 30d)
            {"field": "eps_actual", "freq": "q", "period_end": pe,
             "vendor_filing_date": pe + pd.Timedelta(days=30),
             "available_date": pe + pd.Timedelta(days=30),
             "available_basis": "vendor_report", "value": 0.5, "currency": "USD"},
            # imputed with a vendor date present (implausible: filing == period_end)
            {"field": "net_income", "freq": "q", "period_end": pe,
             "vendor_filing_date": pe,
             "available_date": pe + pd.Timedelta(days=45),
             "available_basis": "imputed_lag", "value": 2.0, "currency": "USD"},
            # imputed with NO vendor date (does not count as implausible)
            {"field": "capex", "freq": "q", "period_end": pe,
             "vendor_filing_date": pd.NaT,
             "available_date": pe + pd.Timedelta(days=45),
             "available_basis": "imputed_lag", "value": 3.0, "currency": "USD"},
        ]
        store.upsert_statements("AAA", _rows(recs), first_seen="2023-06-01")
        rep = V.filing_date_report(store, ["AAA"])
        assert len(rep) == 1
        r = rep.iloc[0]
        assert r["n_rows"] == 4
        assert r["vendor_filing"] == 1
        assert r["vendor_report"] == 1
        assert r["imputed_lag"] == 2
        assert r["observed"] == 0
        # median lag over the two vendor rows (40 and 30) = 35
        assert r["median_filing_lag_days"] == pytest.approx(35.0)
        # one of four rows is imputed-with-date -> 0.25
        assert r["share_implausible_vendor"] == pytest.approx(0.25)

    def test_zero_row_symbol(self, store):
        rep = V.filing_date_report(store, ["NONE"])
        assert len(rep) == 1
        r = rep.iloc[0]
        assert r["n_rows"] == 0
        assert np.isnan(r["median_filing_lag_days"])


# ── coverage report ────────────────────────────────────────────────────

class TestCoverageReport:
    def test_coverage_with_profile_and_splits(self, store):
        recs = _annual_and_quarters("revenue", "2023-12-31",
                                    [10, 20, 30, 40], 100)
        store.upsert_statements("AAA", _rows(recs), first_seen="2024-03-01")
        store.write_profile("AAA", pd.DataFrame([{
            "symbol": "AAA", "sector": "Tech", "industry": "SW",
            "gic_sector": None, "ipo_date": pd.Timestamp("2000-01-01"),
            "is_delisted": False, "currency_code": "USD",
            "vendor_updated_at": pd.Timestamp("2024-06-01"),
        }]))
        store.write_splits("AAA", pd.DataFrame(
            {"date": [pd.Timestamp("2020-08-31")], "ratio": [4.0]}))
        cov = V.coverage_report(store, ["AAA"])
        assert len(cov) == 1
        r = cov.iloc[0]
        assert r["n_rows"] == 5
        assert bool(r["has_profile"]) is True
        assert bool(r["has_splits"]) is True
        assert bool(r["zero_rows"]) is False
        assert r["last_period_end"] == pd.Timestamp("2023-12-31")
        # first quarter end is 2023-12-31 - 273d
        assert r["first_period_end"] == pd.Timestamp("2023-12-31") - pd.Timedelta(days=273)

    def test_coverage_zero_row_symbol(self, store):
        # Symbol with statements alongside a symbol with none.
        store.upsert_statements(
            "AAA", _rows(_annual_and_quarters("revenue", "2023-12-31",
                                              [10, 20, 30, 40], 100)),
            first_seen="2024-03-01")
        cov = V.coverage_report(store, ["AAA", "ZERO"])
        z = cov[cov["symbol"] == "ZERO"].iloc[0]
        assert z["n_rows"] == 0
        assert bool(z["zero_rows"]) is True
        assert bool(z["has_profile"]) is False
        assert bool(z["has_splits"]) is False
        assert pd.isna(z["first_period_end"])

    def test_symbols_none_uses_store_listing(self, store):
        store.upsert_statements(
            "AAA", _rows(_annual_and_quarters("revenue", "2023-12-31",
                                              [10, 20, 30, 40], 100)),
            first_seen="2024-03-01")
        cov = V.coverage_report(store, None)
        assert set(cov["symbol"]) == {"AAA"}
