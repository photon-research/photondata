"""Tests for photondata._fundamentals.fields (spec §5 mapping, §4 PIT rules).

Covers: mapping completeness, dtypes, currency, fallback chains (debt totals,
free_cash_flow = ocf - capex), plausibility windows and available_basis
assignment, eps_actual reportDate sourcing, splits parsing, profile parsing.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photondata._fundamentals.fields import (
    EODHD_FIELD_MAP,
    parse_eodhd_payload,
    parse_eodhd_profile,
    parse_eodhd_splits,
)

FIXTURES = Path(__file__).parent / "fixtures" / "fundamentals"


def _load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(scope="module")
def company():
    return _load("synthetic_company.json")


@pytest.fixture(scope="module")
def edge():
    return _load("synthetic_edge.json")


@pytest.fixture(scope="module")
def split():
    return _load("synthetic_split.json")


@pytest.fixture(scope="module")
def company_stmts(company):
    return parse_eodhd_payload(company, symbol="ACME")


# ── dtypes and schema ────────────────────────────────────────────────────────

def test_statement_columns_and_dtypes(company_stmts):
    expected = ["field", "freq", "period_end", "vendor_filing_date",
                "available_date", "available_basis", "value", "currency"]
    assert list(company_stmts.columns) == expected
    assert company_stmts["value"].dtype == np.float64
    for col in ("period_end", "vendor_filing_date", "available_date"):
        assert np.issubdtype(company_stmts[col].dtype, np.datetime64)
    # tz-naive
    assert company_stmts["period_end"].dt.tz is None


def test_no_null_values(company_stmts):
    assert company_stmts["value"].notna().all()
    assert not company_stmts.empty


def test_freq_domain(company_stmts):
    assert set(company_stmts["freq"].unique()) <= {"q", "y"}


# ── mapping completeness (spec §5) ───────────────────────────────────────────

def test_mapping_completeness_from_company(company, company_stmts):
    """Every canonical name whose vendor field exists in the synthetic company fixture must
    yield at least one parsed row."""
    fin = company["Financials"]
    produced = set(company_stmts["field"].unique())
    for canonical, (section, keys) in EODHD_FIELD_MAP.items():
        block = fin.get(section, {})
        present = False
        for freq_key in ("quarterly", "yearly"):
            for row in block.get(freq_key, {}).values():
                if any(row.get(k) is not None for k in keys):
                    present = True
                    break
                if canonical == "free_cash_flow" and (
                    row.get("totalCashFromOperatingActivities") is not None
                    and row.get("capitalExpenditures") is not None
                ):
                    present = True
                    break
            if present:
                break
        if present:
            assert canonical in produced, f"{canonical} present in vendor but not parsed"


def test_key_fields_present(company_stmts):
    # NB: The company sample omits goodWill, so goodwill is
    # exercised via the synthetic_edge fixture (test_receivables_and_goodwill_edge).
    for f in ("revenue", "net_income", "total_assets", "total_equity",
              "operating_cash_flow", "capex", "shares_outstanding",
              "receivables", "eps_actual"):
        assert f in set(company_stmts["field"].unique())


def test_receivables_vendor_key_company(company, company_stmts):
    """receivables <- netReceivables (verified vendor key)."""
    bs = company["Financials"]["Balance_Sheet"]["quarterly"]
    for pk, row in bs.items():
        if row.get("netReceivables") is not None:
            pe = pd.Timestamp(row["date"])
            rec = company_stmts[(company_stmts.field == "receivables") &
                             (company_stmts.period_end == pe) & (company_stmts.freq == "q")]
            assert float(rec["value"].iloc[0]) == float(row["netReceivables"])
            return
    pytest.skip("no ACME period with receivables")


def test_goodwill_vendor_key_edge(edge):
    """goodwill <- goodWill (verified vendor key)."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    gw = df[(df.field == "goodwill") & (df.period_end == pd.Timestamp("2021-03-31")) & (df.freq == "q")]
    assert float(gw["value"].iloc[0]) == 20.0


# ── currency ─────────────────────────────────────────────────────────────────

def test_currency_carried(company_stmts):
    assert (company_stmts["currency"] == "USD").all()


def test_currency_eur_edge(edge):
    df = parse_eodhd_payload(edge, symbol="EDGE")
    fin_rows = df[df.field != "eps_actual"]
    assert (fin_rows["currency"] == "EUR").all()


# ── fallback chains ──────────────────────────────────────────────────────────

def test_short_long_debt_fallback(edge):
    """Total debt is not a short-term leg; shortTermDebt remains usable.
    long_term_debt<-longTermDebtTotal fallback longTermDebt."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    # 2021-03-31 uses the primary keys
    r = df[(df.field == "short_term_debt") & (df.period_end == pd.Timestamp("2021-03-31")) & (df.freq == "q")]
    assert r.empty  # only total debt supplied; do not count it as short-term debt
    l = df[(df.field == "long_term_debt") & (df.period_end == pd.Timestamp("2021-03-31")) & (df.freq == "q")]
    assert float(l["value"].iloc[0]) == 300.0  # longTermDebtTotal
    # 2021-09-30 has only the fallback keys shortTermDebt / longTermDebt
    r2 = df[(df.field == "short_term_debt") & (df.period_end == pd.Timestamp("2021-09-30")) & (df.freq == "q")]
    assert float(r2["value"].iloc[0]) == 130.0  # shortTermDebt fallback
    l2 = df[(df.field == "long_term_debt") & (df.period_end == pd.Timestamp("2021-09-30")) & (df.freq == "q")]
    assert float(l2["value"].iloc[0]) == 310.0  # longTermDebt fallback


def test_free_cash_flow_fallback(edge):
    """free_cash_flow = ocf - capex when vendor freeCashFlow null."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    # 2021-03-31: no freeCashFlow, ocf=200 capex=50 -> 150
    r = df[(df.field == "free_cash_flow") & (df.period_end == pd.Timestamp("2021-03-31")) & (df.freq == "q")]
    assert float(r["value"].iloc[0]) == 150.0
    # 2021-09-30: freeCashFlow present directly = 170
    r2 = df[(df.field == "free_cash_flow") & (df.period_end == pd.Timestamp("2021-09-30")) & (df.freq == "q")]
    assert float(r2["value"].iloc[0]) == 170.0


# ── plausibility windows & available_basis (spec §4) ─────────────────────────

def test_plausible_vendor_filing(edge):
    """Plausible filing_date -> available_basis='vendor_filing',
    available_date == filing_date."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    # 2022-02-28 filed 2022-05-10 (71 days later) -> plausible
    r = df[(df.field == "total_assets") & (df.period_end == pd.Timestamp("2022-02-28")) & (df.freq == "q")]
    assert r["available_basis"].iloc[0] == "vendor_filing"
    assert r["available_date"].iloc[0] == pd.Timestamp("2022-05-10")


def test_missing_filing_date_imputes_lag(edge):
    """Missing filing_date -> imputed_lag at period_end + 45d (quarterly)."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    r = df[(df.field == "total_assets") & (df.period_end == pd.Timestamp("2021-03-31")) & (df.freq == "q")]
    assert r["available_basis"].iloc[0] == "imputed_lag"
    assert pd.isna(r["vendor_filing_date"].iloc[0])
    assert r["available_date"].iloc[0] == pd.Timestamp("2021-03-31") + pd.Timedelta(days=45)


def test_filing_equals_period_end_imputes(edge):
    """filing_date == period_end is implausible -> imputed_lag."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    r = df[(df.field == "total_assets") & (df.period_end == pd.Timestamp("2021-09-30")) & (df.freq == "q")]
    assert r["available_basis"].iloc[0] == "imputed_lag"
    assert r["available_date"].iloc[0] == pd.Timestamp("2021-09-30") + pd.Timedelta(days=45)


def test_filing_too_late_imputes(edge):
    """filing_date > period_end + 180d is implausible -> imputed_lag."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    r = df[(df.field == "total_assets") & (df.period_end == pd.Timestamp("2021-12-31")) & (df.freq == "q")]
    assert r["available_basis"].iloc[0] == "imputed_lag"
    assert r["available_date"].iloc[0] == pd.Timestamp("2021-12-31") + pd.Timedelta(days=45)


def test_yearly_imputed_lag_90d():
    """Yearly imputed lag defaults to 90 days when the vendor date is implausible."""
    payload = {"Financials": {"Income_Statement": {"yearly": {
        # filing_date == period_end -> implausible -> imputed_lag at +90d
        "2020-12-31": {"date": "2020-12-31", "filing_date": "2020-12-31",
                       "currency_symbol": "USD", "totalRevenue": 1000},
    }}}}
    df = parse_eodhd_payload(payload, symbol="X")
    r = df[(df.field == "revenue") & (df.freq == "y")]
    assert r["available_basis"].iloc[0] == "imputed_lag"
    assert r["available_date"].iloc[0] == pd.Timestamp("2020-12-31") + pd.Timedelta(days=90)


def test_yearly_plausible_vendor_filing(edge):
    """revenue yearly 2021-12-31 filed 2022-03-15 (74d) -> plausible."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    r = df[(df.field == "revenue") & (df.freq == "y") & (df.period_end == pd.Timestamp("2021-12-31"))]
    assert r["available_basis"].iloc[0] == "vendor_filing"


def test_report_lag_override(edge):
    df = parse_eodhd_payload(edge, symbol="EDGE", report_lag_q=60)
    r = df[(df.field == "total_assets") & (df.period_end == pd.Timestamp("2021-03-31")) & (df.freq == "q")]
    assert r["available_date"].iloc[0] == pd.Timestamp("2021-03-31") + pd.Timedelta(days=60)


def test_company_1985_implausible_filing(company):
    """Old ACME rows carry filing_date == period_end; must be imputed_lag."""
    df = parse_eodhd_payload(company, symbol="ACME")
    r = df[(df.period_end == pd.Timestamp("1985-09-30")) & (df.freq == "q")]
    assert not r.empty
    assert (r["available_basis"] == "imputed_lag").all()


# ── eps_actual from Earnings::History ────────────────────────────────────────

def test_eps_actual_report_date_sourcing(edge):
    """eps_actual: plausible reportDate -> vendor_report; implausible -> imputed_lag."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    eps = df[df.field == "eps_actual"]
    assert set(eps["freq"].unique()) == {"q"}
    # 2021-09-30 reported 2021-11-05 (plausible) -> vendor_report
    r = eps[eps.period_end == pd.Timestamp("2021-09-30")]
    assert r["available_basis"].iloc[0] == "vendor_report"
    assert r["available_date"].iloc[0] == pd.Timestamp("2021-11-05")
    assert float(r["value"].iloc[0]) == 0.62
    # 2021-03-31 reportDate == period_end (implausible) -> imputed_lag
    r2 = eps[eps.period_end == pd.Timestamp("2021-03-31")]
    assert r2["available_basis"].iloc[0] == "imputed_lag"


def test_eps_actual_company_implausible_1993(company):
    """ACME 1993 earnings row has reportDate == period_end -> imputed_lag."""
    df = parse_eodhd_payload(company, symbol="ACME")
    r = df[(df.field == "eps_actual") & (df.period_end == pd.Timestamp("1993-12-31"))]
    assert not r.empty
    assert r["available_basis"].iloc[0] == "imputed_lag"


# ── annual-only reporter & gap tolerance ─────────────────────────────────────

def test_annual_only_income_statement(edge):
    """Income_Statement has only yearly rows; revenue must appear as freq='y' only."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    rev = df[df.field == "revenue"]
    assert not rev.empty
    assert set(rev["freq"].unique()) == {"y"}


def test_quarter_gap_tolerated(edge):
    """A missing quarter (2021-06-30) simply produces no rows for it, no error."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    ta = df[(df.field == "total_assets") & (df.freq == "q")]
    ends = set(ta["period_end"])
    assert pd.Timestamp("2021-06-30") not in ends
    assert pd.Timestamp("2021-03-31") in ends and pd.Timestamp("2021-09-30") in ends


def test_fiscal_shift_period_end(edge):
    """A non-calendar period end (2022-02-28) is parsed as-is."""
    df = parse_eodhd_payload(edge, symbol="EDGE")
    assert (df["period_end"] == pd.Timestamp("2022-02-28")).any()


# ── tolerance of missing sections ────────────────────────────────────────────

def test_empty_payload_returns_empty_frame():
    df = parse_eodhd_payload({}, symbol="X")
    assert df.empty
    assert list(df.columns) == ["field", "freq", "period_end", "vendor_filing_date",
                                "available_date", "available_basis", "value", "currency"]


def test_missing_sections_no_raise():
    payload = {"General": {"Code": "X"}}  # no Financials, no Earnings
    df = parse_eodhd_payload(payload, symbol="X")
    assert df.empty


def test_partial_financials_no_raise():
    payload = {"Financials": {"Balance_Sheet": {"quarterly": {
        "2020-03-31": {"date": "2020-03-31", "filing_date": "2020-05-01", "totalAssets": 100}
    }}}}
    df = parse_eodhd_payload(payload, symbol="X")
    assert (df.field == "total_assets").any()


# ── splits parsing ───────────────────────────────────────────────────────────

def test_splits_ratio_formats(split):
    data = split["_splits_fixture"]
    df = parse_eodhd_splits(data, symbol="SPLT")
    assert list(df.columns) == ["date", "ratio"]
    assert np.issubdtype(df["date"].dtype, np.datetime64)
    assert df["ratio"].dtype == np.float64
    m = dict(zip(df["date"], df["ratio"]))
    assert m[pd.Timestamp("2021-08-31")] == 4.0   # "4.000000/1.000000"
    assert m[pd.Timestamp("2015-06-09")] == 7.0   # "7:1"


def test_splits_sorted(split):
    df = parse_eodhd_splits(split["_splits_fixture"], symbol="SPLT")
    assert df["date"].is_monotonic_increasing


def test_splits_empty_and_malformed():
    assert parse_eodhd_splits([], symbol="X").empty
    assert parse_eodhd_splits(None, symbol="X").empty
    df = parse_eodhd_splits([{"date": "bad", "split": "4:1"},
                             {"date": "2020-01-01", "split": "oops"},
                             {"date": "2020-02-02", "split": "2:1"}], symbol="X")
    assert len(df) == 1
    assert df["ratio"].iloc[0] == 2.0


# ── profile parsing ──────────────────────────────────────────────────────────

def test_profile_company(company):
    p = parse_eodhd_profile(company, symbol="ACME")
    assert len(p) == 1
    row = p.iloc[0]
    assert row["symbol"] == "ACME"
    assert row["sector"] == "Industrials"
    assert row["industry"] == "Machinery"
    assert row["gic_sector"] == "Industrials"
    assert row["currency_code"] == "USD"
    assert row["is_delisted"] is False
    assert row["ipo_date"] == pd.Timestamp("1984-05-01")
    assert row["vendor_updated_at"] == pd.Timestamp("2025-08-15")


def test_profile_columns_and_dtypes(company):
    p = parse_eodhd_profile(company, symbol="ACME")
    assert list(p.columns) == ["symbol", "sector", "industry", "gic_sector",
                               "ipo_date", "is_delisted", "currency_code",
                               "vendor_updated_at"]
    assert np.issubdtype(p["ipo_date"].dtype, np.datetime64)
    assert np.issubdtype(p["vendor_updated_at"].dtype, np.datetime64)


def test_profile_missing_general_no_raise():
    p = parse_eodhd_profile({}, symbol="ZZZ")
    assert len(p) == 1
    assert p.iloc[0]["symbol"] == "ZZZ"
    assert p.iloc[0]["sector"] is None
    assert pd.isna(p.iloc[0]["ipo_date"])
