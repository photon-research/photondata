# flexdata — Fundamentals (v1, EODHD)

Local-first, cached **point-in-time (PIT)** fundamental data and derived ratios,
with the same ergonomics as price data. Backtests and live strategies read
ratios that were knowable *before* each trading day's close, joined onto the
daily bar panel. Provider v1 is EODHD; equities only, daily grid, stacked.

```python
import photondata as fd

df = fd.get(universe="sp500", start="2010", membership="column",
            fundamentals=["pe_ttm", "roe_ttm", "debt_to_equity"])
# -> daily MultiIndex(Date, symbol) panel: OHLCV + is_in_universe +
#    pe_ttm/roe_ttm/debt_to_equity, each value computed only from data
#    knowable BEFORE that date's close (next-session visibility).
```

---

## 1. Concepts

### The three layers

| Layer | What | Where |
|-------|------|-------|
| 1 — raw vendor cache | latest full vendor payload + digest-gated archive of prior payloads | `eodhd/fundamentals/raw/`, `raw_archive/` |
| 2 — canonical PIT store | one long table per symbol; every value carries its period, the vendor's dates, when we first saw it, and how its knowledge date was derived | `eodhd/fundamentals/statements/{SYM}.parquet` |
| 3 — derived ratios | small declarative formulas computed on read from Layer 2 + daily bars; nothing derived is written to disk in v1 | `fundamentals/ratios.py` |

Layer 1 lets Layer 2 be rebuilt after a parser/mapping fix without
re-downloading. Layer 2 is the heart. Layer 3 is a registry of pure functions.

### The point-in-time contract

**Visibility rule: a value is usable on trading day D iff its knowledge date is
strictly before D (next-session visibility).** Earnings are frequently released
after the close and EODHD dates are date-only, so same-day use would leak.
Shifting all knowledge to the next session is the conservative one-rule answer.

Each stored row version carries an `available_basis` telling you *how* its
knowledge date was set:

| `available_basis` | knowledge date is… | meaning |
|-------------------|--------------------|---------|
| `vendor_filing` | the vendor filing date | plausible filing date (period_end + 5d .. 180d) from a statement |
| `vendor_report` | the earnings report date | plausible report date from earnings history (EPS) |
| `imputed_lag` | period_end + report_lag | vendor date missing or implausible; lag imputed (45d quarterly / 90d yearly by default) |
| `observed` | our `first_seen` date | a later *revision* of a row we had already seen; restatements never rewrite the past |

At read time, per `(field, freq, period_end)` the engine takes the latest
version whose knowledge date is `< D`, picks the greatest visible `period_end`,
and drops values older than `staleness_days` (default 455 ≈ 15 months).

### The honesty contract

**Backfilled history is filing-aligned, revision-contaminated PIT.** Vendor
restatements made *before our collection began* are indistinguishable from the
originals in a single-snapshot vendor feed. True *observed* PIT accrues only
from the day regular updates start (those rows carry `available_basis =
observed`).

The `available_basis` column makes the two regimes queryable
(`observed`/`imputed_lag` vs `vendor_*`). **Do not claim Portfolio123-equivalent
PIT for the backfilled era.** This is an inherent limit of a single-snapshot
vendor, not a fixable bug — we state it instead of pretending otherwise. Daily
snapshots narrow the contaminated window from day one.

---

## 2. Quickstart

```python
import photondata as fd

# Download + parse + store fundamentals for a symbol set. Exactly one of
# symbols=/universe=. Universe resolves to historical members (survivorship-safe).
status = fd.download_fundamentals(symbols=["AAPL", "MSFT"])
# -> DataFrame[symbol, status, changed, n_rows]

# Refresh: earnings-calendar reporters since last fetch ∪ age-expired symbols.
fd.update_fundamentals(symbols=["AAPL", "MSFT"], max_age_days=30)

# Standalone PIT panel of fields/ratios (daily stacked MultiIndex(Date, symbol)).
panel = fd.fundamentals(symbols=["AAPL", "MSFT"], start="2015",
                        fields=["pe_ttm", "roe_ttm", "revenue_ttm"])
# -> index (Date, symbol); columns pe_ttm, roe_ttm, revenue_ttm
# Trading days and raw prices: Polygon or the source fd.get uses (Alpaca), whichever
# holds more of the symbols; bar_source= names one.

# Join onto a bar/universe panel (the headline path).
df = fd.get(universe="sp500", start="2010", membership="column",
            fundamentals=["earnings_yield_ttm", "roe_ttm"])
# -> OHLCV + is_in_universe + earnings_yield_ttm + roe_ttm

# Current-only reference (never PIT-joined; deliberately a separate call).
prof = fd.fundamental_profile(symbols=["AAPL"])
# -> symbol, sector, industry, gic_sector, ipo_date, is_delisted,
#    currency_code, vendor_updated_at

# Discovery: every canonical field + registered ratio.
fields = fd.fundamental_fields()
# -> name, kind('base'|'ratio'|'engine'), inputs, positive_denominator,
#    needs_currency_match

# Delete (the ONLY path that removes fundamentals; fd.clear() preserves them).
fd.clear_fundamentals(symbols=["AAPL"])
```

`sync=True` (default) on reads downloads **missing** symbols only; it never
auto-refreshes stale ones (use `update_fundamentals`). `sync=False` is fully
offline.

---

## 3. Formula contract

### Field grammar

Every **base field** below can be requested directly (MRQ, ending balance) or
with a view suffix:

- `<field>` — most recent visible quarterly value (MRQ; ending balances for
  stocks, not averages).
- `<field>_ttm` — sum of the 4 most recent visible quarters that form a
  **consecutive** fiscal sequence (adjacent spacing 80–100 days). Fewer than 4
  consecutive → NaN. `ttm_fallback_annual=True` substitutes the latest annual.
- `<field>_yoy` — same-quarter prior-year value (prior period_end within
  365 ± 20 days), both PIT-visible.
- `<field>_ttm_yoy` — the prior-year TTM (the four quarters one year earlier).

Balance-sheet stocks use the **MRQ ending balance**; income/cash-flow flows are
summed over the TTM window. `market_cap` and every valuation ratio are
market-cap level (never per-share), so adjusted/unadjusted price confusion
cannot enter.

**Base fields:**
`revenue`, `cost_of_revenue`, `gross_profit`, `operating_income`, `ebitda`,
`ebit`, `net_income`, `interest_expense`, `income_tax_expense`,
`pretax_income`, `rnd_expense`, `total_assets`, `total_liabilities`,
`total_equity`, `current_assets`, `current_liabilities`, `cash`,
`cash_and_short_term_investments`, `short_term_investments`, `inventory`,
`receivables`, `short_term_debt`, `long_term_debt`, `net_debt`,
`shares_outstanding`, `goodwill`, `intangibles`, `operating_cash_flow`,
`capex`, `free_cash_flow`, `dividends_paid`, `depreciation`, `eps_actual`.

`short_term_debt` maps to `shortTermDebt`, falling back to `shortLongTermDebt`;
`shortLongTermDebtTotal` is total debt and is not a short-term leg.

### Ratios (generated from `ratios.REGISTRY`)

`positive_denominator` = returns NaN when the denominator ≤ 0.
`needs_currency_match` = returns NaN when statement currency ≠ trading currency
(the valuation ratios fail closed on a mismatch, with a summary warning).

| name | inputs | positive_denominator | needs_currency_match | notes |
|------|--------|:---:|:---:|-------|
| `market_cap` | `close_raw`, `shares_outstanding` |  | yes | Engine-computed: `close_raw(D) x shares_outstanding(MRQ) x split_factor`, `split_factor` takes the vendor's share count from the split basis of `first_seen` to that of D (section 5). |
| `ev` | `market_cap`, `short_term_debt`, `long_term_debt`, `cash_and_short_term_investments`, `net_debt` |  | yes | A missing debt leg counts as 0 only when the other leg is known; both null means unknown debt. Missing cash counts as 0. Falls back to `market_cap + net_debt` only when both debt legs and cash are null. |
| `pe_ttm` | `market_cap`, `net_income_ttm` | yes | yes |  |
| `earnings_yield_ttm` | `net_income_ttm`, `market_cap` | yes | yes |  |
| `pb` | `market_cap`, `total_equity` | yes | yes |  |
| `ps_ttm` | `market_cap`, `revenue_ttm` | yes | yes |  |
| `pcf_ttm` | `market_cap`, `operating_cash_flow_ttm` | yes | yes |  |
| `pfcf_ttm` | `market_cap`, `free_cash_flow_ttm` | yes | yes |  |
| `ev_ebitda_ttm` | `ev`, `ebitda_ttm` | yes | yes |  |
| `ev_sales_ttm` | `ev`, `revenue_ttm` | yes | yes |  |
| `ev_fcf_ttm` | `ev`, `free_cash_flow_ttm` | yes | yes |  |
| `dividend_yield_ttm` | `dividends_paid_ttm`, `market_cap` | yes | yes | Uses abs(dividends_paid)_ttm (vendor sign removed). |
| `payout_ratio_ttm` | `dividends_paid_ttm`, `net_income_ttm` | yes |  | Uses abs(dividends_paid)_ttm. |
| `gross_margin_ttm` | `gross_profit_ttm`, `revenue_ttm` | yes |  |  |
| `operating_margin_ttm` | `operating_income_ttm`, `revenue_ttm` | yes |  |  |
| `net_margin_ttm` | `net_income_ttm`, `revenue_ttm` | yes |  |  |
| `fcf_margin_ttm` | `free_cash_flow_ttm`, `revenue_ttm` | yes |  |  |
| `roe_ttm` | `net_income_ttm`, `total_equity` | yes |  |  |
| `roa_ttm` | `net_income_ttm`, `total_assets` | yes |  |  |
| `roic_ttm` | `ebit_ttm`, `income_tax_expense_ttm`, `pretax_income_ttm`, `total_equity`, `short_term_debt`, `long_term_debt`, `cash` | yes |  | Approximation: `ebit_ttm x (1 - tax_rate)` over invested capital `(total_equity + short_term_debt + long_term_debt - cash)`; `tax_rate` clamped to [0, 0.5]. |
| `revenue_growth_yoy` | `revenue`, `revenue_yoy` |  |  |  |
| `eps_growth_yoy` | `eps_actual`, `eps_actual_yoy` |  |  | Uses `eps_actual` (vendor-reported, typically non-GAAP). |
| `net_income_growth_yoy` | `net_income`, `net_income_yoy` |  |  |  |
| `revenue_growth_ttm_yoy` | `revenue_ttm`, `revenue_ttm_yoy` |  |  |  |
| `debt_to_equity` | `short_term_debt`, `long_term_debt`, `total_equity` | yes |  |  |
| `net_debt_to_ebitda_ttm` | `net_debt`, `ebitda_ttm` | yes |  |  |
| `current_ratio` | `current_assets`, `current_liabilities` | yes |  |  |
| `quick_ratio` | `current_assets`, `inventory`, `current_liabilities` | yes |  |  |
| `interest_coverage_ttm` | `ebit_ttm`, `interest_expense_ttm` | yes |  | Uses abs(interest_expense)_ttm. |
| `eps_ttm` | `eps_actual_ttm` |  |  | Uses `eps_actual` (vendor-reported, typically non-GAAP). |
| `book_value_per_share` | `total_equity`, `shares_outstanding` | yes |  | Per-share on the date-D share basis, using the market-cap split factor. |
| `sales_per_share_ttm` | `revenue_ttm`, `shares_outstanding` | yes |  | Per-share on the date-D share basis. |
| `fcf_per_share_ttm` | `free_cash_flow_ttm`, `shares_outstanding` | yes |  | Per-share on the date-D share basis. |
| `asset_turnover_ttm` | `revenue_ttm`, `total_assets` | yes |  |  |

`fd.fundamental_fields()` returns this set as a DataFrame at runtime (source of
truth; the table above is generated from the same registry).

---

## 4. Update model

- **`sync=True`** on reads downloads **missing** symbols only. It never
  refreshes existing data — that is explicit via `update_fundamentals`.
- **`download_fundamentals`** skips symbols fetched within `min_age_days`
  (default 1) unless `force=True`; per fetch it digest-gates the raw save,
  archives the prior payload only when the digest changed, parses, and appends
  new row versions (versioning on value / filing-date / currency change; an
  identical re-fetch appends nothing).
- **`update_fundamentals`** selection = (earnings-calendar reporters since the
  earliest last-fetch ∩ requested) ∪ symbols older than `max_age_days` ∪
  never-fetched requested symbols. No duplicate fetches.
- **API credit cost:** each fundamentals call costs **10 EODHD credits**. On a
  100k/day plan that is a ceiling of roughly **10k symbols/day**. Plan
  universe refreshes accordingly.

---

## 5. Limitations & knobs

Read-time knobs (policy stays out of the stored bytes, so a change never needs
re-ingestion; `observed` rows always use `first_seen` regardless):

| knob | default | effect |
|------|---------|--------|
| `report_lag` | (45, 90) | days added to `period_end` for `imputed_lag` rows (quarterly, yearly). Recomputed at read. |
| `staleness_days` | 455 | drop a selected value once `D - period_end` exceeds this (≈ 15 months; long enough for annual-only reporters). |
| `ttm_fallback_annual` | False | when a consecutive 4-quarter TTM is unavailable, substitute the latest annual value. |

Other accepted limits:

- **Currency guard.** Valuation ratios (anything touching `market_cap`/`ev`)
  return NaN where statement currency ≠ the symbol's trading currency
  (profile `currency_code`); a single summary warning logs the affected count.
  A missing trading currency assumes a match and warns once. v1 does no FX
  conversion.
- **Split-corrected `market_cap`.** `close_raw(D) x shares_outstanding(MRQ) x
  split_factor`. EODHD's vendor shares are snapshot-basis split-adjusted (to the
  version's `first_seen`), so splits in `(D, first_seen]` are undone, and splits
  in `(first_seen, D]` are applied until a newer count is known. Spin-offs that
  EODHD lists as splits (T 2022-04-11, 1.324) are left out of both steps, told
  by the form of their ratio: one with a whole percent (1.25) still counts as a
  split; a 9:8 or 10:9 split or a small bank's 1.354 (LSBK) does not, and its
  market cap is off by that ratio.
  Residual limits: it depends on EODHD's splits series being complete and
  correctly dated (nothing after the last fetch is known), and for a few names
  EODHD has rescaled the old counts for a spin-off itself, so market cap before
  it is then too large;
  per-share fields (`*_per_share*`) use the same **date-D share basis**. The
  directly requested `shares_outstanding` field retains its vendor snapshot basis.
  IBKR's raw prices are already split-adjusted as of their download, so the same
  split list first puts them back to as-traded prices (`close_raw` too). A download on
  the evening before a split can count that split a day early.
- **`eps_actual` is vendor-reported** (typically non-GAAP). It is confined to
  the `eps_*` / `pe_ttm` family, where "as-reported EPS" is the industry norm.
- **Ticker reuse.** Fundamentals are stored per current-entity ticker (what
  EODHD serves). At read, symbols in the existing `symbol_reuse.json` map get
  fundamentals masked before the current entity's start date.
- **Delisted coverage.** Delisted tickers that EODHD still serves work
  normally. Symbols that yield zero statement rows are logged as one summary
  warning (never silent all-NaN columns).
- **Non-US caveat.** v1 symbol normalization targets US listings; the currency
  guard fails valuation ratios closed on non-USD statements. Non-US coverage is
  not a v1 goal.

### Validating cached data

`fundamentals/validate.py` re-checks a cached tree against real data:

```python
from photondata._fundamentals.store import FundamentalsStore
from photondata._fundamentals import validate as V

store = FundamentalsStore(fd.path, source="eodhd")

recon = V.reconcile_quarterly_vs_annual(store, symbols=["AAPL", "MSFT"])
V.summarize_reconciliation(recon)   # per-field mismatch rates
V.filing_date_report(store)         # available_basis distribution + filing lag
V.coverage_report(store)            # rows, span, has_profile/splits, zero_rows
```

A vendor switch to cumulative/YTD quarterly reporting would surface as a spike
in the reconciliation mismatch rate rather than being silently assumed away.
Run as a script too:

```bash
python -m photondata._fundamentals.validate reconcile AAPL MSFT --path "$FLEXDATA_PATH"
```

---

## 6. Portfolio123-style screen (end-to-end)

Rank the S&P 500 by a composite value + quality score, hold the top decile,
equal-weight. Copy-paste runnable once fundamentals are downloaded.

```python
import numpy as np
import pandas as pd
import photondata as fd

# 1. Historical-member panel with the two factor inputs, PIT-joined.
df = fd.get(universe="sp500", start="2010", membership="column",
            fundamentals=["earnings_yield_ttm", "roe_ttm"])

# 2. Keep only in-universe rows with both factors present.
panel = df[df["is_in_universe"]].copy()
panel = panel.dropna(subset=["earnings_yield_ttm", "roe_ttm"])

# 3. Cross-sectional z-scores per date, then a composite (higher = better).
def _zscore(s):
    std = s.std()
    return (s - s.mean()) / std if std and np.isfinite(std) else s * 0.0

by_date = panel.groupby(level="Date")
panel["z_value"] = by_date["earnings_yield_ttm"].transform(_zscore)
panel["z_quality"] = by_date["roe_ttm"].transform(_zscore)
panel["composite"] = panel["z_value"] + panel["z_quality"]

# 4. Top decile per date, equal-weighted.
def _top_decile(g):
    cutoff = g["composite"].quantile(0.9)
    top = g[g["composite"] >= cutoff]
    return pd.Series(1.0 / len(top), index=top.index) if len(top) else pd.Series(dtype=float)

weights = panel.groupby(level="Date", group_keys=False).apply(_top_decile)
weights.name = "weight"

# 5. weights is a (Date, symbol) Series summing to ~1.0 per date; feed it to a
#    backtester or inspect the latest selection.
latest = weights.index.get_level_values("Date").max()
print(weights.loc[latest].sort_values(ascending=False).head(10))
```

The join is PIT by construction: `earnings_yield_ttm` and `roe_ttm` on date D
use only data whose knowledge date is `< D`, so the screen has no lookahead.

Validation CLI: `python -m photondata._fundamentals.validate reconcile --path STORE`
prints excluded fiscal years and exits 1 if any comparable year exceeds the
2% relative mismatch tolerance. Excluded years are not passes.
