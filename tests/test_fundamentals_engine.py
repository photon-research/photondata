"""Tests for the PIT engine (spec §4 + §6, plan T5).

Covers the frozen algorithm: next-session visibility, revision-from-first_seen,
the Codex-#8 regression (Q2 visible / Q1 revised later), the TTM consecutive
rule + gap NaN + annual fallback, YoY / TTM-YoY tolerance, staleness, the
report_lag knob, split-corrected market_cap, the currency guard incl.
warn-once, reuse_start masking, unknown-field / profile-field rejection, and one
end-to-end sanity run through the store on the synthetic company fixture.

Statements are built through ``store.upsert_statements`` (the real interface) so
first_seen / observed-basis semantics are exercised end-to-end.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photondata._fundamentals.store import FundamentalsStore, STATEMENT_COLUMNS
from photondata._fundamentals import fields as F
from photondata._fundamentals import engine as E
from photondata._fundamentals.engine import compute_for_index

FIXTURES = Path(__file__).parent / "fixtures" / "fundamentals"


# ── helpers ───────────────────────────────────────────────────────────

def _stmt(rows):
    """Build a parsed statements frame (pre-store schema, no first_seen)."""
    df = pd.DataFrame(rows)
    for col in STATEMENT_COLUMNS:
        if col == "first_seen":
            continue
        if col not in df.columns:
            df[col] = pd.NaT if col in (
                "period_end", "vendor_filing_date", "available_date") else None
    for c in ("period_end", "vendor_filing_date", "available_date"):
        df[c] = pd.to_datetime(df[c])
    return df[[c for c in STATEMENT_COLUMNS if c != "first_seen"]]


def _q(field, period_end, value, filing=None, freq="q", basis="vendor_filing",
       avail=None, currency="USD"):
    return {
        "field": field, "freq": freq, "period_end": period_end,
        "vendor_filing_date": filing, "available_date": avail or filing,
        "available_basis": basis, "value": float(value), "currency": currency,
    }


def _index(dates, symbol):
    dates = pd.to_datetime(list(dates))
    return pd.MultiIndex.from_product([dates, [symbol]], names=["Date", "symbol"])


def _grid(start, end, symbol):
    """Business-day grid MultiIndex for one symbol."""
    d = pd.bdate_range(start, end)
    return _index(d, symbol)


@pytest.fixture
def store(tmp_path):
    return FundamentalsStore(tmp_path, source="eodhd")


def _series(df, symbol, field):
    """Extract a single symbol/field column as a date-indexed Series."""
    s = df[field].copy()
    s.index = df.index.get_level_values("Date")
    return s


# ── next-session visibility ────────────────────────────────────────────

def test_next_session_visibility(store):
    # A quarterly value with knowledge date (filing) 2021-05-10 is invisible on
    # 2021-05-10 and first usable on the next trading day.
    store.upsert_statements("AAA", _stmt([
        _q("revenue", "2021-03-31", 100.0, filing="2021-05-10"),
    ]), first_seen="2021-05-10")

    dates = pd.to_datetime(["2021-05-07", "2021-05-10", "2021-05-11"])
    idx = _index(dates, "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue"], store=store,
                            close_raw=None, trading_currency={"AAA": "USD"})
    s = _series(out, "AAA", "revenue")
    assert np.isnan(s.loc["2021-05-07"])      # before filing
    assert np.isnan(s.loc["2021-05-10"])      # same day -> strict inequality
    assert s.loc["2021-05-11"] == 100.0       # next day visible


# ── revision visible only from first_seen ──────────────────────────────

def test_revision_visible_from_first_seen(store):
    # Original value observed 2021-05-10; a restatement fetched 2021-09-01
    # (value change) is only visible from its first_seen.
    store.upsert_statements("AAA", _stmt([
        _q("revenue", "2021-03-31", 100.0, filing="2021-05-10"),
    ]), first_seen="2021-05-10")
    store.upsert_statements("AAA", _stmt([
        _q("revenue", "2021-03-31", 130.0, filing="2021-05-10"),
    ]), first_seen="2021-09-01")

    dates = pd.to_datetime(["2021-06-01", "2021-09-01", "2021-09-02"])
    idx = _index(dates, "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue"], store=store,
                            close_raw=None, trading_currency={"AAA": "USD"})
    s = _series(out, "AAA", "revenue")
    assert s.loc["2021-06-01"] == 100.0       # original
    assert s.loc["2021-09-01"] == 100.0       # revision known today, not usable
    assert s.loc["2021-09-02"] == 130.0       # revision now visible


# ── THE FROZEN REGRESSION (Codex #8) ───────────────────────────────────

def test_codex8_q1_revision_does_not_move_mrq(store):
    # Q1 (03-31) and Q2 (06-30) both filed. Later, Q1 is revised. MRQ must stay
    # Q2 throughout; only the TTM (which sums Q1) changes at the revision date.
    store.upsert_statements("AAA", _stmt([
        _q("revenue", "2020-09-30", 90.0, filing="2020-11-05"),
        _q("revenue", "2020-12-31", 95.0, filing="2021-02-05"),
        _q("revenue", "2021-03-31", 100.0, filing="2021-05-05"),
        _q("revenue", "2021-06-30", 110.0, filing="2021-08-05"),
    ]), first_seen="2021-08-05")
    # Q1 revised up 100 -> 140, observed 2021-10-01.
    store.upsert_statements("AAA", _stmt([
        _q("revenue", "2021-03-31", 140.0, filing="2021-05-05"),
    ]), first_seen="2021-10-01")

    idx = _grid("2021-08-10", "2021-11-01", "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue", "revenue_ttm"],
                            store=store, close_raw=None,
                            trading_currency={"AAA": "USD"})
    mrq = _series(out, "AAA", "revenue")
    ttm = _series(out, "AAA", "revenue_ttm")

    # MRQ is Q2 = 110 across the whole window (Q1 revision never moves it).
    assert (mrq.dropna() == 110.0).all()

    # TTM before revision = 90+95+100+110 = 395; after (visible next day) =
    # 90+95+140+110 = 435. Transition occurs strictly after 2021-10-01.
    assert ttm.loc["2021-09-15"] == 395.0
    assert ttm.loc["2021-10-01"] == 395.0     # revision known, not yet usable
    assert ttm.loc["2021-10-04"] == 435.0     # next trading day


# ── TTM consecutive-quarter rule + gap + annual fallback ───────────────

def test_ttm_consecutive_and_gap(store):
    # Four consecutive quarters -> TTM sums; a gap -> NaN.
    good = _stmt([
        _q("revenue", "2020-09-30", 90.0, filing="2020-11-05"),
        _q("revenue", "2020-12-31", 95.0, filing="2021-02-05"),
        _q("revenue", "2021-03-31", 100.0, filing="2021-05-05"),
        _q("revenue", "2021-06-30", 110.0, filing="2021-08-05"),
    ])
    store.upsert_statements("AAA", good, first_seen="2021-08-05")
    idx = _grid("2021-08-10", "2021-08-20", "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue_ttm"], store=store,
                            close_raw=None, trading_currency={"AAA": "USD"})
    assert _series(out, "AAA", "revenue_ttm").dropna().iloc[-1] == 395.0

    # Gapped reporter: missing 2020-12-31 -> newest 4 have a ~180d jump -> NaN.
    store.upsert_statements("BBB", _stmt([
        _q("revenue", "2020-06-30", 80.0, filing="2020-08-05"),
        _q("revenue", "2020-09-30", 90.0, filing="2020-11-05"),
        _q("revenue", "2021-03-31", 100.0, filing="2021-05-05"),
        _q("revenue", "2021-06-30", 110.0, filing="2021-08-05"),
    ]), first_seen="2021-08-05")
    idx_b = _grid("2021-08-10", "2021-08-20", "BBB")
    out_b = compute_for_index(row_index=idx_b, fields=["revenue_ttm"],
                              store=store, close_raw=None,
                              trading_currency={"BBB": "USD"})
    assert _series(out_b, "BBB", "revenue_ttm").isna().all()


def test_ttm_annual_fallback(store):
    # Annual-only reporter: no consecutive quarters -> quarterly TTM NaN.
    store.upsert_statements("YYY", _stmt([
        _q("revenue", "2020-12-31", 400.0, filing="2021-03-15", freq="y"),
    ]), first_seen="2021-03-15")
    idx = _grid("2021-04-01", "2021-04-10", "YYY")

    off = compute_for_index(row_index=idx, fields=["revenue_ttm"], store=store,
                            close_raw=None, trading_currency={"YYY": "USD"})
    assert _series(off, "YYY", "revenue_ttm").isna().all()

    on = compute_for_index(row_index=idx, fields=["revenue_ttm"], store=store,
                           close_raw=None, trading_currency={"YYY": "USD"},
                           ttm_fallback_annual=True)
    assert (_series(on, "YYY", "revenue_ttm").dropna() == 400.0).all()


# ── YoY / TTM-YoY ──────────────────────────────────────────────────────

def test_yoy_tolerance(store):
    store.upsert_statements("AAA", _stmt([
        _q("revenue", "2020-06-30", 80.0, filing="2020-08-05"),
        _q("revenue", "2021-06-30", 110.0, filing="2021-08-05"),
    ]), first_seen="2021-08-05")
    idx = _grid("2021-08-10", "2021-08-20", "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue_yoy",
                                                   "revenue_growth_yoy"],
                            store=store, close_raw=None,
                            trading_currency={"AAA": "USD"})
    # revenue_yoy is the prior-year same-quarter *value* = 80.
    assert (_series(out, "AAA", "revenue_yoy").dropna() == 80.0).all()
    # growth = (110-80)/80 = 0.375
    g = _series(out, "AAA", "revenue_growth_yoy").dropna()
    assert np.allclose(g, 0.375)


def test_ttm_yoy(store):
    # 8 consecutive quarters; TTM now vs TTM one year earlier.
    rows = []
    q_ends = pd.date_range("2019-12-31", periods=8, freq="QE")
    filings = [pe + pd.Timedelta(days=40) for pe in q_ends]
    for i, (pe, fl) in enumerate(zip(q_ends, filings)):
        rows.append(_q("revenue", pe.strftime("%Y-%m-%d"), 100.0 + i,
                       filing=fl.strftime("%Y-%m-%d")))
    store.upsert_statements("AAA", _stmt(rows),
                            first_seen=filings[-1].strftime("%Y-%m-%d"))
    start = filings[-1] + pd.Timedelta(days=2)
    idx = _grid(start, start + pd.Timedelta(days=10), "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue_ttm",
                                                   "revenue_ttm_yoy"],
                            store=store, close_raw=None,
                            trading_currency={"AAA": "USD"})
    ttm = _series(out, "AAA", "revenue_ttm").dropna().iloc[-1]
    ttm_yoy = _series(out, "AAA", "revenue_ttm_yoy").dropna().iloc[-1]
    # newest 4 = 104+105+106+107 = 422; prior-year 4 = 100+101+102+103 = 406
    assert ttm == 422.0
    assert ttm_yoy == 406.0


# ── staleness ──────────────────────────────────────────────────────────

def test_staleness_annual_alive_dead_symbol_dies(store):
    # Annual reporter (fallback on): value at 2020-12-31 stays alive under 455d
    # after period_end, then goes NaN.
    store.upsert_statements("YYY", _stmt([
        _q("revenue", "2020-12-31", 400.0, filing="2021-03-15", freq="y"),
    ]), first_seen="2021-03-15")
    # 400 days after period_end (< 455): alive; 500 days: dead.
    d_alive = pd.Timestamp("2020-12-31") + pd.Timedelta(days=400)
    d_dead = pd.Timestamp("2020-12-31") + pd.Timedelta(days=500)
    idx = _index([d_alive, d_dead], "YYY")
    out = compute_for_index(row_index=idx, fields=["revenue_ttm"], store=store,
                            close_raw=None, trading_currency={"YYY": "USD"},
                            ttm_fallback_annual=True)
    s = _series(out, "YYY", "revenue_ttm")
    assert s.loc[d_alive] == 400.0
    assert np.isnan(s.loc[d_dead])


# ── report_lag knob recomputes imputed_lag only ────────────────────────

def test_report_lag_recomputes_imputed_only(store):
    # One imputed_lag row (no plausible filing) and one vendor_filing row.
    store.upsert_statements("AAA", _stmt([
        # imputed: filing missing -> basis imputed_lag, avail=period_end+45 default
        {"field": "revenue", "freq": "q", "period_end": pd.Timestamp("2021-03-31"),
         "vendor_filing_date": pd.NaT, "available_date": pd.Timestamp("2021-05-15"),
         "available_basis": "imputed_lag", "value": 100.0, "currency": "USD"},
        # vendor_filing row for a different field.
        _q("net_income", "2021-03-31", 20.0, filing="2021-05-10",
           basis="vendor_filing"),
    ]), first_seen="2021-05-15")

    # With report_lag=(10, 90): imputed knowledge = period_end + 10 = 2021-04-10.
    idx = _index(pd.to_datetime(["2021-04-11", "2021-05-11"]), "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue", "net_income"],
                            store=store, close_raw=None,
                            trading_currency={"AAA": "USD"},
                            report_lag=(10, 90))
    rev = _series(out, "AAA", "revenue")
    ni = _series(out, "AAA", "net_income")
    # imputed revenue now visible on 04-11 (knowledge 04-10).
    assert rev.loc["2021-04-11"] == 100.0
    # vendor_filing net_income unchanged: filing 05-10 -> not visible on 04-11.
    assert np.isnan(ni.loc["2021-04-11"])
    assert ni.loc["2021-05-11"] == 20.0


# ── market_cap split correction ────────────────────────────────────────

def test_market_cap_split_continuity(store):
    # F1 regression (new model). Stored shares are CURRENT-basis (snapshot
    # split-adjusted), i.e. the vendor value reflects every split up to the
    # version's first_seen. Q2 2021-06-30 is observed on a snapshot date AFTER a
    # 4:1 split (2021-08-31), so its stored shares are 40,000,000 (current
    # basis), NOT the 10,000,000 as-filed. To value it BEFORE the split the
    # engine must UNDO the splits in (D, first_seen], dividing the count back to
    # 10,000,000. The UNADJUSTED close drops 4x across the split (100 -> 25).
    #   before split (D=08-27): factor 1/4 -> shares 40M/4 = 10M -> 100*10M = 1B
    #   after  split (D=09-03): factor 1   -> shares 40M       ->  25*40M = 1B
    # so there is NO 4x jump in either direction and continuity holds.
    store.upsert_statements("SPLT", _stmt([
        _q("shares_outstanding", "2021-06-30", 40_000_000.0, filing="2021-08-01"),
        _q("total_equity", "2021-06-30", 1000.0, filing="2021-08-01"),
    ]), first_seen="2021-11-01")
    store.write_splits("SPLT", pd.DataFrame({
        "date": pd.to_datetime(["2021-08-31"]), "ratio": [4.0]}))

    dates = pd.bdate_range("2021-08-05", "2021-11-05")
    px = pd.Series(100.0, index=dates)
    px[dates >= pd.Timestamp("2021-08-31")] = 25.0   # unadjusted split drop
    close = pd.DataFrame({"SPLT": px})
    idx = _index(dates, "SPLT")
    out = compute_for_index(row_index=idx, fields=["market_cap"], store=store,
                            close_raw=close, trading_currency={"SPLT": "USD"})
    mc = _series(out, "SPLT", "market_cap")

    before = mc.loc["2021-08-27"]     # before split, factor 1/4 -> 10M-equiv
    after = mc.loc["2021-09-03"]      # after split, factor 1 -> 40M
    # Pre-split market cap equals raw_price x de-adjusted (10M-equivalent) shares.
    assert before == pytest.approx(100.0 * 10_000_000)
    # No 4x step at the split: continuous market_cap across the split date.
    assert after == pytest.approx(before)


def test_market_cap_is_flat_over_splits_before_and_after_the_observation(store):
    # 10M shares observed on 05-04 already carry the 3:1 of 04-15 (between period end and filing). The 2:1 of 06-10
    # and the 5:1 of 07-15 come after it, so they scale the count from their own day; the next filing (08-03) brings
    # the new count itself and is not scaled again.
    store.upsert_statements("SPLT", _stmt([
        _q("shares_outstanding", "2026-03-31", 10_000_000.0, filing="2026-05-01")]), first_seen="2026-05-04")
    store.upsert_statements("SPLT", _stmt([
        _q("shares_outstanding", "2026-06-30", 100_000_000.0, filing="2026-08-03")]), first_seen="2026-08-03")
    store.write_splits("SPLT", pd.DataFrame({
        "date": pd.to_datetime(["2026-04-15", "2026-06-10", "2026-07-15"]), "ratio": [3.0, 2.0, 5.0]}))
    dates = pd.bdate_range("2026-05-05", "2026-08-14")
    px = pd.Series(100.0, index=dates)
    px[dates >= "2026-06-10"] = 50.0
    px[dates >= "2026-07-15"] = 10.0
    out = compute_for_index(row_index=_index(dates, "SPLT"), fields=["market_cap"], store=store,
                            close_raw=pd.DataFrame({"SPLT": px}), trading_currency={"SPLT": "USD"})
    assert _series(out, "SPLT", "market_cap").tolist() == pytest.approx([1e9] * len(dates))


@pytest.mark.parametrize("ratio,shares", [
    (1.5, 15.0), (1.333, 13.33), (2.002, 20.02), (1.05, 10.5), (1.014, 10.14), (0.05, 0.5),   # splits, stock dividends
    (1.324, 10.0), (6.665, 10.0), (1.054, 10.0)])                                             # spin-offs (T, CTVA, PFE)
def test_a_later_spin_off_in_the_split_list_leaves_the_share_count(store, ratio, shares):
    store.upsert_statements("SPLT", _stmt([
        _q("shares_outstanding", "2026-03-31", 10.0, filing="2026-05-01")]), first_seen="2026-05-04")
    store.write_splits("SPLT", pd.DataFrame({"date": pd.to_datetime(["2026-06-10"]), "ratio": [ratio]}))
    dates = pd.bdate_range("2026-06-09", "2026-06-10")
    out = compute_for_index(row_index=_index(dates, "SPLT"), fields=["market_cap"], store=store,
                            close_raw=pd.DataFrame({"SPLT": 1.0}, index=dates), trading_currency={"SPLT": "USD"})
    assert _series(out, "SPLT", "market_cap").tolist() == pytest.approx([10.0, shares])


@pytest.mark.parametrize("ratio,shares", [
    (4.0, 2.5), (0.05, 200.0),       # a split and a reverse split are in the stored count: undone
    (1.324, 10.0), (1.281, 10.0)])   # spin-offs (T, GE) never were
def test_an_earlier_day_undoes_splits_but_no_spin_off(store, ratio, shares):
    store.upsert_statements("SPLT", _stmt([
        _q("shares_outstanding", "2021-09-30", 10.0, filing="2021-11-01")]), first_seen="2026-05-04")
    store.write_splits("SPLT", pd.DataFrame({"date": pd.to_datetime(["2022-04-11"]), "ratio": [ratio]}))
    dates = pd.bdate_range("2022-04-08", "2022-04-11")
    out = compute_for_index(row_index=_index(dates, "SPLT"), fields=["market_cap"], store=store,
                            close_raw=pd.DataFrame({"SPLT": 1.0}, index=dates), trading_currency={"SPLT": "USD"})
    assert _series(out, "SPLT", "market_cap").tolist() == pytest.approx([shares, 10.0])


def test_market_cap_no_split_step_across_split_date(store):
    # Continuity property across the split date on consecutive trading days:
    # the last pre-split day and the first post-split day must not jump.
    store.upsert_statements("SPLT", _stmt([
        _q("shares_outstanding", "2021-06-30", 40_000_000.0, filing="2021-08-01"),
    ]), first_seen="2021-11-01")
    store.write_splits("SPLT", pd.DataFrame({
        "date": pd.to_datetime(["2021-08-31"]), "ratio": [4.0]}))
    dates = pd.bdate_range("2021-08-05", "2021-09-30")
    px = pd.Series(100.0, index=dates)
    px[dates >= pd.Timestamp("2021-08-31")] = 25.0
    close = pd.DataFrame({"SPLT": px})
    idx = _index(dates, "SPLT")
    out = compute_for_index(row_index=idx, fields=["market_cap"], store=store,
                            close_raw=close, trading_currency={"SPLT": "USD"})
    mc = _series(out, "SPLT", "market_cap").dropna()
    # Every day resolves to the same 1B market cap: no 4x step anywhere.
    assert np.allclose(mc.to_numpy(), 100.0 * 10_000_000)


# ── currency guard ─────────────────────────────────────────────────────

def test_currency_guard_eur_statement_usd_trading(store, caplog):
    payload = json.loads((FIXTURES / "synthetic_edge.json").read_text())
    parsed = F.parse_eodhd_payload(payload, symbol="EDGE")
    store.upsert_statements("EDGE", parsed, first_seen="2022-06-01")

    dates = pd.bdate_range("2022-06-01", "2022-06-10")
    close = pd.DataFrame({"EDGE": 10.0}, index=dates)
    idx = _index(dates, "EDGE")
    with caplog.at_level(logging.WARNING, logger="flexdata"):
        out = compute_for_index(
            row_index=idx, fields=["pb", "current_ratio"], store=store,
            close_raw=close, trading_currency={"EDGE": "USD"})
    # pb touches market_cap -> NaN under mismatch; current_ratio does not.
    assert _series(out, "EDGE", "pb").isna().all()
    assert _series(out, "EDGE", "current_ratio").notna().any()
    # warn-once: exactly one mismatch summary line, not per-row spam.
    msgs = [r.message for r in caplog.records if "currency guard" in r.getMessage()]
    mismatch = [m for m in caplog.records if "failed valuation ratios" in m.getMessage()]
    assert len(mismatch) == 1


def test_currency_symbol_normalizes_no_false_nan(store):
    # synthetic_split statements carry currency "$"; trading currency "USD"
    # must normalize and NOT trip the guard.
    payload = json.loads((FIXTURES / "synthetic_split.json").read_text())
    parsed = F.parse_eodhd_payload(payload, symbol="SPLT")
    store.upsert_statements("SPLT", parsed, first_seen="2021-08-01")
    store.write_splits("SPLT", F.parse_eodhd_splits(
        payload["_splits_fixture"], symbol="SPLT"))

    dates = pd.bdate_range("2021-11-05", "2021-11-15")
    close = pd.DataFrame({"SPLT": 50.0}, index=dates)
    idx = _index(dates, "SPLT")
    out = compute_for_index(row_index=idx, fields=["pb"], store=store,
                            close_raw=close, trading_currency={"SPLT": "USD"})
    # Q3 total_equity=1050, shares=40M post-split; pb finite, not NaN'd.
    assert _series(out, "SPLT", "pb").notna().any()


def test_f2_multi_currency_fails_closed_pit_no_future_leak(store, caplog):
    # F2 Codex-repro: a symbol whose statement rows carry MORE THAN ONE distinct
    # currency must fail ALL valuation ratios closed for the ENTIRE window, with
    # no future USD row flipping a historical EUR pb from NaN to a value.
    # Early period reported in EUR; a later period reported in USD.
    store.upsert_statements("MIX", _stmt([
        _q("total_equity", "2021-03-31", 1000.0, filing="2021-05-10", currency="EUR"),
        _q("shares_outstanding", "2021-03-31", 100.0, filing="2021-05-10", currency="EUR"),
    ]), first_seen="2021-05-10")
    store.upsert_statements("MIX", _stmt([
        _q("total_equity", "2022-03-31", 1200.0, filing="2022-05-10", currency="USD"),
        _q("shares_outstanding", "2022-03-31", 100.0, filing="2022-05-10", currency="USD"),
    ]), first_seen="2022-05-10")

    # A window that spans BOTH the EUR-only historical era and the later USD era.
    dates = pd.bdate_range("2021-06-01", "2022-07-01")
    close = pd.DataFrame({"MIX": 10.0}, index=dates)
    idx = _index(dates, "MIX")
    with caplog.at_level(logging.WARNING, logger="flexdata"):
        out = compute_for_index(
            row_index=idx, fields=["pb", "current_ratio"], store=store,
            close_raw=close, trading_currency={"MIX": "EUR"})
    # pb (touches market_cap) is NaN for the WHOLE window, including the early
    # EUR-only era: the future USD row does not leak a value into the past.
    assert _series(out, "MIX", "pb").isna().all()
    # A mixed-currency summary warning fires exactly once.
    mixed = [m for m in caplog.records if "MIXED statement currencies" in m.getMessage()]
    assert len(mixed) == 1


def test_f10_missing_shares_warns_once(store, caplog):
    # F10: market_cap requested but no shares_outstanding available -> one
    # summary warning naming the count of such symbols.
    store.upsert_statements("NOSH", _stmt([
        _q("total_equity", "2021-03-31", 1000.0, filing="2021-05-10"),
    ]), first_seen="2021-05-10")
    dates = pd.bdate_range("2021-06-01", "2021-06-15")
    close = pd.DataFrame({"NOSH": 10.0}, index=dates)
    idx = _index(dates, "NOSH")
    with caplog.at_level(logging.WARNING, logger="flexdata"):
        out = compute_for_index(row_index=idx, fields=["market_cap"], store=store,
                                close_raw=close, trading_currency={"NOSH": "USD"})
    assert _series(out, "NOSH", "market_cap").isna().all()
    missing = [m for m in caplog.records
               if "no shares_outstanding available" in m.getMessage()]
    assert len(missing) == 1


def test_currency_missing_trading_warns_once_assumes_match(store, caplog):
    payload = json.loads((FIXTURES / "synthetic_split.json").read_text())
    parsed = F.parse_eodhd_payload(payload, symbol="SPLT")
    store.upsert_statements("SPLT", parsed, first_seen="2021-08-01")
    store.write_splits("SPLT", F.parse_eodhd_splits(
        payload["_splits_fixture"], symbol="SPLT"))

    dates = pd.bdate_range("2021-11-05", "2021-11-15")
    close = pd.DataFrame({"SPLT": 50.0}, index=dates)
    idx = _index(dates, "SPLT")
    with caplog.at_level(logging.WARNING, logger="flexdata"):
        out = compute_for_index(row_index=idx, fields=["pb"], store=store,
                                close_raw=close, trading_currency=None)
    # Missing trading currency -> assume match; pb computed, one assumed warning.
    assert _series(out, "SPLT", "pb").notna().any()
    assumed = [m for m in caplog.records if "assumed currency match" in m.getMessage()]
    assert len(assumed) == 1


# ── reuse_start masking ────────────────────────────────────────────────

def test_reuse_start_masks_before_entity_start(store):
    store.upsert_statements("AAA", _stmt([
        _q("revenue", "2021-03-31", 100.0, filing="2021-05-10"),
    ]), first_seen="2021-05-10")
    dates = pd.to_datetime(["2021-05-11", "2021-06-11"])
    idx = _index(dates, "AAA")
    out = compute_for_index(row_index=idx, fields=["revenue"], store=store,
                            close_raw=None, trading_currency={"AAA": "USD"},
                            reuse_start={"AAA": pd.Timestamp("2021-06-01")})
    s = _series(out, "AAA", "revenue")
    assert np.isnan(s.loc["2021-05-11"])   # before entity start -> masked
    assert s.loc["2021-06-11"] == 100.0    # after start


# ── field grammar errors ───────────────────────────────────────────────

def test_unknown_field_raises(store):
    idx = _grid("2021-01-01", "2021-01-05", "AAA")
    with pytest.raises(ValueError, match="unknown fundamental field"):
        compute_for_index(row_index=idx, fields=["not_a_field"], store=store,
                          close_raw=None, trading_currency={"AAA": "USD"})


def test_profile_field_refused(store):
    idx = _grid("2021-01-01", "2021-01-05", "AAA")
    with pytest.raises(ValueError, match="profile field"):
        compute_for_index(row_index=idx, fields=["sector"], store=store,
                          close_raw=None, trading_currency={"AAA": "USD"})


# ── end-to-end sanity on the synthetic company fixture ──────────────────────

def test_end_to_end_synthetic_company(store):
    payload = json.loads((FIXTURES / "synthetic_company.json").read_text())
    parsed = F.parse_eodhd_payload(payload, symbol="ACME")
    assert not parsed.empty
    store.upsert_statements("ACME", parsed, first_seen="2026-07-28")

    # Recent daily grid with a constant close.
    dates = pd.bdate_range("2025-06-02", "2025-09-30")
    close = pd.DataFrame({"ACME": 200.0}, index=dates)
    idx = _index(dates, "ACME")
    out = compute_for_index(
        row_index=idx,
        fields=["pe_ttm", "revenue_ttm", "debt_to_equity"],
        store=store, close_raw=close, trading_currency={"ACME": "USD"})

    assert list(out.columns) == ["pe_ttm", "revenue_ttm", "debt_to_equity"]
    assert out.index.equals(idx)

    rev_ttm = _series(out, "ACME", "revenue_ttm")
    pe = _series(out, "ACME", "pe_ttm")
    # Recent era: revenue_ttm and pe_ttm are finite for ACME.
    assert rev_ttm.notna().any()
    assert pe.notna().any()
    # pe_ttm only changes on knowledge dates (step function): few distinct
    # values across a ~4-month window.
    assert pe.dropna().nunique() <= 6
