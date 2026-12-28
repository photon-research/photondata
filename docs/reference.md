# PhotonData API Reference

Detailed API documentation, data semantics, and provider configuration.
For a high-level overview, features, and quick examples, see the [README](../README.md).

## Contents

- [Core Design](#core-design)
- [Requirements](#requirements)
- [Point-in-time universes](#point-in-time-universes-indices)
- [Ranked-universe cache design](#ranked-universe-cache-design)
- [Futures](#futures-databento-continuous-front-month)
- [Crypto](#crypto-binance-vision--ccxt)
- [Datasets](#datasets)
- [EODHD](#eodhd-alternative-equities-source)
- [Auto-aggregate intraday](#auto-aggregate-intraday-timeframes)
- [Grouped daily updates](#equities-update-performance-grouped-daily)
- [Ticker rename stitching](#ticker-rename-stitching)
- [Ticker reuse](#ticker-reuse-entity-aware-reads)
- [Ticker changes and reuse (automatic + overrides)](#ticker-changes-and-reuse)
- [Enhanced daily candles](#enhanced-daily-candles)
- [IBKR short-stock snapshots](#ibkr-short-stock-snapshots)
- [IBKR price bars](#ibkr-price-bars)
- [Alpaca true auction open/close](#alpaca-true-auction-openclose)
- [Stocks vs ETFs](#stocks-vs-etfs)
- [Missing data behavior](#missing-data-behavior)
- [SQL examples](#sql-examples)
- [Instance usage](#instance-usage)
- [Timestamp conventions](#timestamp-conventions)
- [Migration note](#migration-note-legacy-equities-intraday)
- [Main API summary](#main-api-summary)
- [Coverage CLI](#coverage-cli)
- [Benchmark helper](#benchmark-helper)

## Core Design

- Storage: parquet (`zstd`) per symbol, partitioned by source/timeframe/adjustment.
- Daily data: store both adjusted and raw.
- Intraday data: store raw; compute adjusted prices (`vwap` included) on-the-fly from daily ratio. `volume` stays as
  traded, also before a split, while adjusted daily bars carry the vendor's split-adjusted volume.
- Query engine: DuckDB for universe filters/ranking and SQL analytics.
- Fault tolerance: batch ops log per-symbol warnings and continue.
- Downloads never remove stored bars. `download()` replaces bars only over the span the provider
  returned and keeps stored bars outside it. A daily window is widened to cover the whole stored
  span, so the adjusted lane stays on one adjustment basis; an intraday window is stretched only
  far enough to meet the stored bars, so no gap appears. A first download requests exactly its window.
- US-equity daily syncs never store the bar of a session that has not closed yet (16:00 New York,
  13:00 on XNYS early-close days). Sync state ends on the last closed session, so the first sync
  after the close fetches that day. `realtime=True` reads still show the forming bar, unstored.
- Bars keep all available Polygon aggregate fields by default (core OHLCV + optional extras like `vwap`, `cnt`, `otc`).

## Requirements

Install PhotonData with Python 3.10 or later. See the [provider table](../README.md#providers)
for API keys and optional packages.

To keep provider keys in a JSON file, set `FLEXDATA_CONFIG_FILE` to its path.
PhotonData also checks for `credentials.local.json` in the installed package
and at `~/.config/flexdata/credentials.local.json`. The first valid file wins.
Use keys such as `polygon_api_key`, `eodhd_api_key`, `databento_api_key`,
`alpaca_api_key`, and `alpaca_secret_key`. Keep credentials outside Git.

## IBKR short-stock snapshots

```python
import photondata as fd

path = fd.download_shortstock(timeout=30)  # one public FTP download, returns Path
rows = fd.shortstock(asof="2026-10-13T09:30:00-04:00", max_age="1D")
print(rows.attrs["reason"], rows.attrs["stale"])
```

Both functions are also available on `fd.open(path)`. The download uses
`ftp2.interactivebrokers.com:21`, public user `shortstock`, an empty password,
passive FTP, and `RETR usa.txt`. This endpoint was verified on 2026-10-13;
`ftp3.interactivebrokers.com` timed out from all four tested machines. There is
no broker connection, credential configuration, retry loop, or automatic download
on reads. Transport failures propagate; invalid content raises `ValueError`
with an `IBKR shortstock` prefix before any archive file is written.

Observed format:

```text
#BOF|2026.10.13|09:25:21
#SYM|CUR|NAME|CON|ISIN|REBATERATE|FEERATE|AVAILABLE|FIGI|
...pipe-delimited rows, each ending in |...
#EOF|19717
```

The source clock was observed to be New York local time (09:25 EDT at a
13:27 UTC download); the header contains no timezone identifier. FlexData uses
`America/New_York`, including DST, and stores `file_timestamp` and
`downloaded_at` as UTC-aware timestamps. `downloaded_at` is transfer completion
time. This is a source timezone interpretation from the live observation,
not an IBKR-documented timezone guarantee. Ambiguous/nonexistent DST times
are rejected rather than guessed.

Each row keeps all original values as **text** in `raw_SYM`, `raw_CUR`,
`raw_NAME`, `raw_CON`, `raw_ISIN`, `raw_REBATERATE`, `raw_FEERATE`,
`raw_AVAILABLE`, and `raw_FIGI`, plus `raw_line` with its original trailing
delimiter. Additional named source columns are kept as `raw_<name>`.
Whitespace, leading zeros, `NA`, and empty fields are preserved. Parsed columns:

| Column | Meaning |
|---|---|
| `symbol`, `currency`, `name`, `isin` | Source identity text; no ticker normalization |
| `conid` | Integer IBKR contract ID |
| `available_shares` | Integer shares; `>10000000` becomes `10000000` |
| `available_at_least` | True for `>` lower bounds; the exact count is unknown |
| `fee_rate`, `rebate_rate` | Numeric percentage points, not fractions; `NA` becomes NaN |
| `file_timestamp`, `downloaded_at` | UTC-aware timestamps |

The BOF header, schema header, EOF footer, row count, source host/file/timezone,
and timestamps are stored in the parquet schema metadata and exposed in
`rows.attrs`. Header/footer/schema, row widths, numeric fields, and declared
row count are validated. A valid zero-row file is stored with its metadata.

Storage is parquet only, zstd compressed and atomically installed:

```text
<FLEXDATA_PATH>/ibkr/shortstock/<UTC-download-YYYY-MM-DD>/<HHMMSSffffff>_<uuid>.parquet
```

Every successful call writes a new snapshot, even when the source has not
changed. UUID filenames prevent repeated downloads from overwriting history.
There is no state JSON, raw text archive, or manifest. Bar `clear()` preserves
the independent `shortstock` archive, following the fundamentals convention.

`shortstock()` reads only local files. It selects the maximum **file timestamp
at or before `asof`**, regardless of filename/download order; a tie chooses
the latest download. With no `asof`, the cutoff is current UTC. Naive `asof`
values mean New York time; date-only values mean midnight, not end of day.
This is vendor-time selection: a snapshot archived later can answer an earlier
`asof` if its header qualifies. `downloaded_at` remains available for studies
that must also enforce historical local receipt time.

`rows.attrs` includes `snapshot_path`, `asof`, `file_timestamp`, `downloaded_at`,
`age` (a pandas Timedelta), `stale`, and `reason`. Staleness means
`asof - file_timestamp > max_age`, default 24 elapsed hours (not trading days).
Stale rows are returned with `reason="stale"`; fresh nonempty rows use `"ok"`.
A valid fresh zero-row snapshot uses `"empty_snapshot"`. With no eligible
snapshot, the reader returns an empty DataFrame with `stale=True` and
`reason="no_snapshots"` or `"no_snapshot_at_or_before_asof"`.

The public list is indicative availability, not a confirmed borrow or order
approval ([IBKR source](https://www.interactivebrokers.com/en/trading/short-securities-availability.php)).
Daily capture does not reconstruct the approximately 15-minute intraday feed.


## IBKR borrow-fee history

```python
import photondata as fd

# Needs a logged-in TWS and `pip install photondata[ibkr]`; resumable.
fd.download_fee_rate_history(port=7497, client_id=991, concurrency=1)
fees = fd.fee_rate(["AAPL", "GME"], start="2018-01-01", fill=0.25)
fees.attrs["filled"]   # True where no IBKR value existed and `fill` was used
```

The download asks TWS for `reqHistoricalData(whatToShow="FEE_RATE", "20 Y",
"1 day")` once per USD conid of the latest short-stock snapshot (history
starts 2013-11-18) and writes `<FLEXDATA_PATH>/ibkr/fee_rate/<conid>.parquet`
(`date`, `fee_rate`; conid, symbol and outcome in parquet metadata). IBKR
returns a yearly fraction; it is stored as percent per year, the unit of the
daily short-stock file. "No data" (162) and "no security definition" (200)
leave an empty file so the conid is not asked again; timeouts, pacing
violations and other errors leave nothing, and the next run retries them.
Stored conids are skipped unless `refresh=True`.

`fee_rate()` reads locally only. A symbol maps to the conid of the latest
daily short-stock file that lists it, so old tickers of renamed companies do
not map. API history wins on shared dates; the daily file carries the series
after it. Values are forward-filled over business days; cells with no value
at all get `fill` (default 0.25) and are flagged in `attrs["filled"]`.
Delisted names are mostly absent from IBKR's history.

## IBKR price bars

Daily bars for stocks, ETFs and FX from a logged-in TWS or IB Gateway, stored like the other sources, plus a
direct fetch for intraday bars. Needs `pip install 'photondata[ibkr]'` (ib_async). The API session is
read-only and never sends orders.

```python
import photondata as fd

# Daily, stored (start inclusive, date-only end inclusive):
fd.download(["AAPL", "SPY"], source="ibkr", start="2024-01-01")        # US stocks/ETFs, SMART, USD
fd.download(["RY", "SHOP"], source="ibkr/tse", start="2024-01-01")     # Toronto (IBKR code TSE)
fd.download(["EURUSD"], source="ibkr/fx", start="2024-01-01")          # IDEALPRO pairs
aapl = fd.get("AAPL", source="ibkr", start="2024-01-01")               # auto-syncs like other sources

# Intraday, fetched and returned, never stored (time is tz-aware UTC, bar start):
bars = fd.ibkr_bars("AAPL", timeframe="5m", start="2026-12-08", end="2026-12-11")
rth = fd.ibkr_bars("RY", timeframe="1h", exchange="TSE", start="2026-12-08", rth=True)
```

Connection: TWS paper `127.0.0.1:7497`, client id 992 by default. Change it per store:

```python
db = fd.open(connector_options={"ibkr": {"port": 4002, "client_id": 7}})   # IB Gateway paper
```

Options: `host`, `port`, `client_id`, `request_interval` (seconds between requests, default 1), `timeout`
(seconds per request, default 120, must be positive). Client id 0 is refused: ib_async binds manual TWS orders
to client 0 on connect. All connectors in one process share one connection per (host, port,
client id), and only one request is in flight at a time.

| Source | Market | Store |
| --- | --- | --- |
| `ibkr` | US stocks and ETFs (SMART, USD; `BRK.B` is asked as `BRK B`) | daily |
| `ibkr/<code>` | stocks and ETFs whose IBKR primary exchange is `<code>` | daily |
| `ibkr/fx` | IDEALPRO currency pairs (`EURUSD`) | daily |

Common codes: `tse` Toronto, `venture` TSX Venture, `asx` Australia, `lse` London, `ibis` XETRA, `fwb`
Frankfurt, `sbf` Euronext Paris, `aeb` Euronext Amsterdam, `bvme` Milan, `bm` Madrid, `ebs` SIX Swiss,
`sehk` Hong Kong, `tsej` Tokyo, `sgx` Singapore, `sfb` Stockholm. Checked on real data (2026-12-16): `tse`,
`asx`, `lse`, `ibis`. Non-US and FX stores use the same daily-only guardrails as non-US EODHD namespaces.

What the bars are:

- Daily `time` is the date of the session close (IBKR's rule), tz-naive midnight. Stocks use regular hours.
- Raw (`adjusted=False`) is IBKR `TRADES`: split-adjusted as of the download, not dividend-adjusted. It is not
  as-traded like Alpaca or Polygon raw (AAPL before its 2020 split is a quarter of Alpaca's raw price).
  Adjusted is `ADJUSTED_LAST` (splits and dividends; on 2019-2026 its close was typically within 1 bp of
  Alpaca's adjusted close, SPY about 0.5 bp apart from a different dividend method; the larger 2019-2021 gaps
  are Alpaca's old closes, where Polygon and EODHD agree with IBKR). `update()` redownloads
  both daily lanes whole whatever `adjusted_mode` says, so each lane stays on one split basis.
- The daily open is not the official opening auction price (MSFT 2019-2026: median 1 bp,
  90th percentile 7 bp off Polygon). Closes match the official close. Daily volume is about 50-70% of the
  consolidated volume. Use another source for open-auction or volume-ranked work.
- Prices are in IBKR's quote units: most LSE shares are in pence.
- FX is `MIDPOINT` for both lanes (no adjustments). Volume is NaN.
- The bar of the running session is left out: US uses the New York close; other venues and FX keep only dates
  before today in the venue's time zone, so the last closed session arrives on the next day's sync.
- Intraday (`1m 5m 15m 30m 1h`) comes only from `fd.ibkr_bars()`: all hours by default (US includes the
  overnight session), `rth=True` for regular hours (IBKR's own session bars, so the first hourly US bar starts
  at 09:30). Stock intraday prices are split-adjusted, not dividend-adjusted, and the bar that is still forming
  is left out. An intraday `get()` or `download()` on an ibkr source fails and points to `fd.ibkr_bars()`.
- The earliest date comes from `reqHeadTimeStamp`. A daily reply whose first bar is more than 10 days after
  the later of that date and the asked start is a failure. In `update()`, a reply that covers less than the
  stored span also fails that symbol and keeps the stored lane, so a short reply never replaces history.
  A name with no trades for more than 10 days right after the asked start fails the same check.
  (`download()` never deletes stored bars; a reply that starts a few days late keeps the older stored days.)
- Bounds follow the [timestamp conventions](#timestamp-conventions): daily timestamp bounds are read in New
  York time like the store reads them; naive intraday bounds in `fd.ibkr_bars()` are venue-local wall time.
- A bar counts as finished by the time IBKR answered, so a reply reused across the close stays unfinished.
- Not supported: futures, symbol listing, realtime snapshots, a persistent conid cache (contracts are looked
  up once per process).
- Source-less `refresh_adjusted()` skips `ibkr` stores: maintenance never opens a broker session by itself.

Pacing: at least `request_interval` seconds between requests; identical requests within 60 s reuse the reply
or the refusal (IBKR treats identical requests within 15 s as a pacing violation); a pacing violation waits
60 s and retries up to 3 times. For large backfills set `request_interval=10` to stay under IBKR's 60 requests
per 10 minutes. `reqMarketDataType` (delayed data, types 3 and 4) made no difference for historical bars (stock
bars came back the same, FX stayed refused), so it is not used. One daily request covered 46 years (AAPL).

Market data subscriptions: historical bars need the market's subscription on the logged-in account. On the
paper login we tested (2026-12-16), US, TSE, ASX, LSE and IBIS stock bars worked and IDEALPRO FX was refused
(`162 No market data permissions for IDEALPRO CASH`). A refusal fails that symbol with one line, for example
`IBKR: this login has no market data subscription for CASH on IDEALPRO (error 162 ...)`. Other one-line
failures: `IBKR: no contract for XYZ on ASX`, `IBKR: cannot reach TWS or IB Gateway at 127.0.0.1:7497 ...`,
`IBKR: another session of this login is using the market data (error 10197) ...`.

## S&P 500 membership after EODHD (SPY holdings)

```python
fd.open(root).continue_sp500_membership()   # or: python -m photondata sp500-membership --path <root>
```

For a store whose EODHD key no longer works. The stored `indices/eodhd/GSPC.INDX` events (EODHD's last history)
stay the base that `index_members` / `universe="sp500"` read. Each run reads State Street's daily SPY holdings
(as-of day D): a ticker not yet open starts on the next trading day after D, an open member missing from the
holdings ends on D. Nothing is written when the download fails or the holdings day is already applied (exit 0),
and the run raises (exit 1, file unchanged) when D is not one of the two last completed US sessions before the New
York date (stale, future or not a session; State Street posts D during the next session, so a change reaches the
file one session late), the count is outside 501-510 (a partial or padded file; fixed
bounds, so a bad day never leaves the next good one refused), more than 20 names would change at once, or the new events would not read back as the holdings (with
ticker corrections and without; a join or leave the vendor already dated after D keeps its date). The check runs before writing, and the staged file
is read back before it replaces the stored one. The file keeps its own column types, and a join gets the stored
open end (2262-04-11), so an older reader of the same file sees the same form. The meta file keeps
`spy_holdings_as_of` and every applied change (`spy_changes`). Run it daily on each store whose S&P 500
membership a book reads, before that book's first run.

Edits follow the stored file as written (the view an older reader without ticker translation has): a renamed
ticker (FB -> META) ends the old row on D and starts the new one on the next session, and both views then agree.
Every applied removal logs one warning naming the symbols, once the events file is replaced.

```
python -m photondata copy-renames --from <root with a current map> --to <root that reads it>
```

copies `<from>/alpaca/symbol_renames.json` into `<to>` when it parses, validates and drops or changes at most 5 of
`<to>`'s entries together (a provider rebuild rekeys a renamed company, VIAC -> PARA, or drops one that left through a merger);
the dropped and changed entries are logged in one warning. More, or a file that does not parse, refuse and
leave `<to>` as it was. Equal maps change nothing.

## Earnings dates (Yahoo)

```python
fd.update_earnings()                        # the due S&P 500 members; or a list of symbols
rows = fd.earnings(["AAPL"], start="2026-01-01")   # local only
```

`update_earnings()` asks Yahoo Finance through `yfinance` (version 1.x: the 0.2.x page stopped
moving in mid-2025, so 0.2.x is refused) and writes `<FLEXDATA_PATH>/yahoo/earnings/<SYMBOL>.parquet`,
one row per announcement:

| Column | Meaning |
|---|---|
| `report_date` | The New York calendar day of the announcement |
| `time` | The announcement instant in UTC, as Yahoo gives it |
| `before_after_market` | `BeforeMarket` before 09:30 New York, `AfterMarket` from 16:00, empty inside the session or at 00:00, Yahoo's unknown time (never guessed) |
| `eps_estimate`, `eps_actual`, `surprise_pct` | Yahoo's numbers; `eps_actual` is NaN until reported |

Symbols default to the S&P 500 members on the stored `GSPC.INDX` events (read offline). A dotted
symbol is asked with a dash (`BRK.B` is `BRK-B` at Yahoo) and stored under its own name.

- **Schedule.** A symbol is asked again 7 days after its last good fetch, and every day while one of
  its dates is within 3 days back or 14 days ahead. A first fetch asks 100 quarters, later ones 12.
  `state.json` keeps each symbol's `last_fetched` day and its last error.
- **Last good copy.** A fetch is the truth over the days it covers: stored rows from its first day on
  are replaced, so a moved date leaves no ghost; older rows stay, except a row still pending (no
  reported EPS) dated on or after the last good fetch, which the next good fetch always replaces.
  Rows without a date are dropped. A failed or empty fetch changes
  nothing and names the symbol in `failed`.
- **Nightly.** `python -m photondata earnings` prints one health line and exits 1 when more than 5%
  of the asked symbols failed (`--max-failed-share`). The units are `ops/photondata-earnings.*`
  (10:30 UTC). It writes only this folder; live hosts receive the store the way they receive prices.
- `clear(source="yahoo")` keeps this folder, like the short-stock and fee-rate archives.

## Point-in-time universes (indices)

`flexdata` supports **point-in-time (PIT)** index membership: the S&P 500 via EODHD historical constituents
(paid), or via a free community list ([below](#free-sp-500-list-no-key)).

PIT means **index membership is taken as of each date**, not "today's members backfilled into the past".
That removes the largest survivorship bias. It is only as good as the membership list, and the price
source must still have the stocks that left (see the free list's limits below).

Active constituent intervals are stored with a far-future end date rather than
the cache-fetch date, so a cached current snapshot does not expire the next day.
The EODHD constituent cache refreshes after 30 days when network access is
allowed. If that refresh fails, FlexData warns and keeps using the existing
nonempty history. `offline=True` never refreshes and warns when the cache is
stale or its age is unknown.

### Day-granularity semantics

- Membership is **day-granular** (date-normalized).
- For **intraday equities**, membership is mapped by **US/Eastern session date** (same semantics as daily bars in the store).
- Membership intervals are treated as **inclusive**: `start_date <= date <= end_date`.
- Stored EODHD `end_date` is the **last member day**. The vendor dates a leaver on the change's effective day
  (the first day out), so photondata stores the day before when it fetches (ARE and MOS, out from Monday
  2026-12-21, end on 2026-12-20; Friday 12-18 is their last member session). A file fetched by a version before 0.1.2
  is converted once with `python -m photondata index-end-dates --path <root>`; converted files carry
  `photondata.end_date = last_day_in` in their Parquet metadata and are skipped. See `photondata._index_end_dates`.

### One-step usage (recommended default dataset shape)

Default shape is: **union-of-symbols over the range + `is_in_universe` flag per row**.

```python
import photondata as fd

# Union-of-symbols + membership flag (default/most useful for research)
sp500 = fd.get(
    universe="sp500",
    start="2010-01-01", end="2020-12-31",
    timeframe="1d",
    membership="column",      # adds is_in_universe per (time,symbol) row
    membership_column="is_in_universe",
    realtime=False,           # reproducible
    sync=False,               # recommended after pre-download
    source="polygon",         # OHLCV vendor/source (separate from membership provider)
)

# Members-only panel (filters out non-members rows)
sp500_members_only = fd.get(
    universe="sp500",
    start="2010-01-01", end="2020-12-31",
    timeframe="1d",
    membership="filter",
    realtime=False,
    sync=False,
)
```

Output contract:
- **Index**: MultiIndex **(`time`, `symbol`)**
- **Columns**: OHLCV (+ extras if present), plus `is_in_universe` when `membership="column"` or `"filter"`

Core primitives:

```python
import photondata as fd

events = fd.index_constituent_events("GSPC.INDX")              # DataFrame of (symbol,start_date,end_date) intervals
members = fd.index_members("GSPC.INDX", as_of="2018-06-01")     # list[str] members as-of date
syms = fd.index_symbols("GSPC.INDX", start="2010-01-01", end="2020-12-31")  # union symbols over range
pairs = fd.index_membership("GSPC.INDX", dates=["2018-06-01", "2018-06-04"]) # MultiIndex(date,symbol)
```

Offline / cache-only mode (useful for live trading safety):

```python
import photondata as fd

# Will raise if the constituents cache is missing (no network calls).
events = fd.index_constituent_events("GSPC.INDX", offline=True, cache=True, refresh=False)
members_today = fd.index_members("GSPC.INDX", as_of="2024-01-02", offline=True)
```

Members missing from the panel are reported, not dropped silently: a listed member with no bar on
any of its member days (no price file, a file that misses those days, or a ticker the price source
files under another name) is named in one warning and in `df.attrs["universe_members_without_prices"]`.
A member without any price file is also in `df.attrs["_flexdata_failed_symbols"]`.

### Free S&P 500 list (no key)

```python
import photondata as fd

sp500 = fd.get(
    universe="sp500",
    universe_provider="community",   # optional when no EODHD key is set (see below)
    source="yahoo",                  # free prices: pip install 'photondata[yahoo]'
    start="2005-01-01", end="2025-12-31",
    membership="column",
    realtime=False,
)
print(sp500.attrs.get("universe_members_without_prices"))   # listed members the price source lacks
```

- **What it is.** The community-maintained S&P 500 list at
  [github.com/fja05680/sp500](https://github.com/fja05680/sp500) (MIT licence), read at a pinned
  commit so every user gets the same list. The first read downloads one small file into
  `<FLEXDATA_PATH>/indices/community/` and saves its licence beside it
  (`LICENSE-fja05680-sp500.txt`); later reads use that copy. `provider="community"` works the same in
  `index_constituent_events`, `index_members`, `index_symbols` and `index_membership`; with
  `offline=True` they read only the stored copy.
- **When it is used.** Always with `universe_provider="community"` or `provider="community"`.
  `universe="sp500"` without `universe_provider` uses it only when no EODHD key is set and no EODHD
  history is stored (`indices/eodhd/GSPC.INDX.parquet`), and then logs a warning. With a key or
  stored history it reads EODHD as before; `universe_provider="eodhd"` always reads EODHD.
- **It is approximate.** A published member list for 1996 to 2019, continued by hand from Wikipedia
  and news. It starts on 1996-01-02, and its first years may miss a few members (487 names on the
  first day). Its last change is dated 2026-08-18 (pinned version of 2026-09-07). Later dates carry
  that last list forward, so newer index changes are missing until a PhotonData release moves the pin.
- **Ticker names.** Before 2019 the list names a company by its ticker as of 2019 (Priceline is BKNG
  in 2015) and a bankrupt company by its final OTC ticker (LEHMQ). From 2019 on, a renamed member
  leaves under its old ticker and comes back under the new one on the same day. A membership row is
  relabelled to the current ticker when PhotonData knows the rename: the rename map shipped with the
  package (FB to META), the reviewed overrides (Paramount), and the provider rename chains in your
  store (with an Alpaca key, `fd.open().sync_ticker_changes("alpaca")`). A relabelled member is read
  under its current ticker only, which suits sources that keep a company's whole history there
  (Yahoo, Alpaca, EODHD). Otherwise the old ticker stays, and a price source that files the company
  under another ticker has no bars for it: the member is reported as missing (see above).
- **Not detected.** A ticker that another company uses today can serve that company's prices on
  member days (for example IR, which the list keeps open across the 2020 swap that made the old IR
  into TT). A member with bars on only some of its member days is not reported.
- **Results can still look better than reality.** Free price sources such as Yahoo keep current
  listings only and lack most stocks that were delisted (bankruptcies, takeovers). Those members drop
  out of the backtest, so the losers are under-represented. Check how many members the warning names:
  for September 2008 with Yahoo prices (read 2026-12-17), 196 of 503 listed members had none, most
  of them delisted. EODHD is the paid route: S&P 500 membership history plus prices of delisted stocks.

### Provider overrides (membership provider ≠ OHLCV source)

- **Default index membership provider**: `provider="eodhd"` (internal EODHD index constituents);
  `universe="sp500"` falls back to `"community"` only as described above.
- **Override membership provider** with `universe_provider=...` (`"eodhd"`, `"community"`, or file-based CSV/parquet) or by passing `provider` inside a dict universe spec.

File provider schema options: `schema={"snapshot"|"pairs"|"events"|"auto"}`.

#### Example: `schema="snapshot"` (date → full membership list)

```python
sp500 = fd.get(
    universe={"kind": "index", "index": "GSPC.INDX"},
    universe_provider={"kind": "file", "path": "/path/sp500_constituents.csv", "schema": "snapshot"},
    start="2010-01-01", end="2020-12-31",
    membership="filter",  # members-only panel
    realtime=False,
)
```

Minimal CSV shapes:

- `snapshot`:
  - columns: `date`, `tickers` (comma-separated) OR `tickers` as JSON-like list in a string
  - semantics: snapshot at `date` is effective until the next snapshot
- `pairs`:
  - columns: `date`, `symbol` (one row per membership pair)
- `events`:
  - columns: `symbol`, `start_date`, `end_date` (interval membership)
- `auto`:
  - detects based on columns present

#### Example: `schema="pairs"` (explicit day-member pairs)

```python
import pandas as pd
import photondata as fd

path = "/tmp/sp500_pairs.csv"
pd.DataFrame({"date": ["2020-01-02", "2020-01-02", "2020-01-03"], "symbol": ["AAPL", "MSFT", "AAPL"]}).to_csv(path, index=False)
df = fd.get(
    universe={"kind": "index", "index": "GSPC.INDX"},
    universe_provider={"kind": "file", "path": path, "schema": "pairs"},
    start="2020-01-01", end="2020-01-10",
    membership="column",
    realtime=False,
    sync=False,
)
```

#### Example: `schema="events"` (interval membership)

```python
import pandas as pd
import photondata as fd

path = "/tmp/sp500_events.csv"
pd.DataFrame({"symbol": ["AAPL", "MSFT"], "start_date": ["2020-01-01", "2020-01-02"], "end_date": ["2020-01-03", "2020-01-10"]}).to_csv(path, index=False)
df = fd.get(
    universe={"kind": "index", "index": "GSPC.INDX"},
    universe_provider={"kind": "file", "path": path, "schema": "events"},
    start="2020-01-01", end="2020-01-10",
    membership="filter",
    realtime=False,
    sync=False,
)
```

### Ranked universes (Top-N by local volume/nominal)

Ranked universes are "first-class" via `fd.get(universe={...})` with `kind="ranked"`.


```python
import photondata as fd

# Decision-safe example: Top-500 by rolling volume from the finalized local store,
# lagged by one completed selector session.
top500 = fd.get(
  universe={
    "kind": "ranked",
    "selector": {
      "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
      "top": 500,
      "rebalance": "1D",
      "asof_lag_sessions": 1,
      "eligibility": {"min_price": 5.0},
      "metric": {"kind": "rolling_share_volume", "lookback": 63, "agg": "median", "min_periods": 1},
    },
  },
    start="2015-01-01", end="2020-12-31",
    timeframe="1d",
    membership="filter",
    realtime=False,
    sync=False,
)

# Optional historical final-output cache for finite windows
top500_cached = fd.get(
  universe={
    "kind": "ranked",
    "selector": {
      "input": {"source": "polygon", "timeframe": "1d", "adjusted": False},
      "top": 500,
      "rebalance": "1D",
      "asof_lag_sessions": 1,
      "eligibility": {"min_price": 5.0},
      "metric": {"kind": "rolling_share_volume", "lookback": 63, "agg": "median", "min_periods": 1},
    },
  },
  universe_materialization={"cache": True, "artifact": "final_output_panel", "chunk_freq": "YS", "warmup": "auto"},
  start="2015-01-01", end="2020-12-31",
  timeframe="1d",
  membership="column",
  realtime=False,
  sync=False,
)
```

Invariant: ranking is computed from your **local store coverage** (DuckDB over parquet). It does not fetch "missing universe members" from the network.

Which stored days count (ranked reads, `fd.universe()` and `top_symbols_by_volume()`, daily bars):

- US stock sources: a bar dated on a day the exchange was closed (vendors carry some) is neither ranked nor counted as a session of the window or the lag. The session table starts in 2000; earlier dates all count. Crypto, futures and non-US sources keep their own calendar, futures with every stored day.
- A thin day (not for futures) has fewer than half the names of the fullest of its own last 20 sessions, for example after a refresh of only some symbols (a store that stays thin for 20 sessions counts as full again). It is not ranked: ranked reads and `top_symbols_by_volume()` use the list of the last full day, and `fd.universe()` leaves every thin day out, old ones too (`include` symbols keep their own rows up to the last ranked day). A warning says how many there are. Later bars never change a day's list. `universe_diagnostics` shows thin days with their own counts.
- `start` does not shorten the ranking window: daily reads take the sessions the window and the history filters need before `start` and return rows from `start` on.
- `fd.universe(adjusted=True)` ranks on raw bars and returns the adjusted ones. A ranked row without an adjusted bar keeps its place with empty prices and volume, and one warning names the symbols. An unreadable adjusted file raises. Intraday bars come back as traded, with a warning.

Backward compatibility note: the legacy flat ranked shape still defaults to same-date membership with `asof_lag_sessions=0`. Use the richer selector form with an explicit lag for decision-safe backtests.

Selector sync note: `sync=True` on a ranked read may refresh the currently local selector universe before membership is recomputed, but it is not a remote-wide universe discovery workflow.

Current v1 richer-selector support is intentionally narrow: metric kinds are limited to `rolling_dollar_volume` and `rolling_share_volume`. `rolling_turnover` is deferred until there is a first-class shares-outstanding reference-data contract on this path.

Ranked eligibility supports additive filters in both the legacy flat shape and the richer `selector.eligibility` shape:

- Metadata filters: `asset_types`, `exclude_asset_types`, `asset_metadata_source`, `active_only`, `tradable_only`, `primary_exchanges`, `currency`.
- Bar-history filters: `min_history_sessions`, `min_valid_bars_pct`, `exclude_otc`.
- `asset_types` normalize common aliases such as `"CS"`, `"Common Stock"`, `"stock"`, and `"ETF"`.
- `exclude_otc=True` is non-fatal when the selector parquet has no `otc` column; diagnostics report `otc_filter_requested=True` and `otc_filter_applied=False`.

When a metadata filter is requested, FlexData does not silently return an unfiltered universe if required ticker metadata is missing. Ranked universes raise an error for missing required metadata. The `symbols()` convenience listing method warns and returns no symbols, so callers can explicitly choose another `asset_metadata_source` instead of accidentally mixing asset types.

Use `fd.open().universe_diagnostics(universe=..., start=..., end=...)` (an instance method; there is no top-level `fd.universe_diagnostics`) to audit attrition by date. It returns counts such as `rank_input_symbols`, `metadata_allowed_symbols`, `eligible_symbols`, `ranked_symbols`, and `selected_symbols`, plus `decision_time` for lagged selectors.

Use `fd.get(..., universe_explain=True)` to keep selected-member explain columns in the returned panel: `universe_rank`, `universe_metric`, `universe_total_eligible`, and `universe_metric_window_count`. In v1, explain columns are uncached-only; `universe_explain=True` raises with `universe_materialization={"cache": True, ...}`.

Provider metadata support is intentionally opportunistic and explicit:

| Filter | Polygon | EODHD | Alpaca |
| --- | --- | --- | --- |
| `asset_types` | Yes | Yes | Via Polygon/EODHD fallback preferred |
| `active_only` | If metadata column exists | If metadata column exists | If metadata column exists |
| `tradable_only` | If metadata column exists | If metadata column exists | If metadata column exists |
| `primary_exchanges` | `primary_exchange`/`exchange` | `Exchange`/`exchange` | If metadata column exists |
| `currency` | If metadata column exists | Yes when stored | If metadata column exists |
| `exclude_otc` | Yes when selector bars contain `otc` | Yes when selector bars contain `otc` | Yes when selector bars contain `otc` |

Large metadata allow-lists are registered into DuckDB and applied as semijoins rather than expanded into long SQL `IN (...)` clauses.

`top_symbols_by_volume()` uses stored-row rolling windows for `min_valid_bars_pct`: null/invalid bars reduce valid-bar coverage but do not compress the lookback window. The anchor row itself must be valid after `min_price`, volume, and optional `exclude_otc` checks.

## Ranked-universe cache design

### Guardrails / footguns

- **Output size cap**: `max_output_rows` (default `20_000_000`) raises if the universe output would be too large (intraday can explode quickly).
- **Symbol cap**: `max_symbols_universe` raises if the union is too large.
- **Databento Live (paid)**: `source="databento", market="equities"` reads never open a Databento Live
  stream unless asked: pass `source_opts={"live": True}` (plus `keep_alive=False` to only merge an already
  running collector's buffer). It runs only for reads whose `end` covers today on a US trading day.
- **Realtime limiting**: `realtime=True` is bounded by `realtime_max_symbols`, and for universe requests with `membership` enabled on the PIT index or ranked paths it only merges realtime for **last known members** (not the full historical union).
- **Ranked sync scope**: ranked `sync=True` refreshes the currently local selector-input symbols before recomputing membership; it does not discover a remote-wide ranked universe implicitly.
- **Column collision**: if `membership_column` already exists in the OHLCV data, `fd.get(..., membership="column|filter")` raises.
- **Market constraints**: `universe=` is equities-style v1; it raises for `market="crypto"`/`"crypto-spot"` and `market="futures"`.
- **Cache bounds**: ranked `universe_materialization={"cache": True, ...}` currently requires explicit finite `start=` and `end=` bounds in v1.
- **Ticker reuse**: PIT membership is ticker-based; if you need long history and want to avoid entity filtering, consider `entity="all"` and validate you aren't mixing companies with reused tickers.

## Futures (Databento, continuous front-month)

```python
import photondata as fd
from photondata.sessions import FUTURES_SYMBOL_MAP

products = sorted(FUTURES_SYMBOL_MAP.keys())
fd.download_futures(products, start="2015-01-01")  # robust: chunked + retries + resume (see knobs below)
fd.update_futures()  # append latest + full rebuild derived
fd.download(products, market="futures", start="2015-01-01")  # alias for download_futures

es_1d = fd.get("ES", market="futures")                       # daily adjusted (RTH)
es_1m = fd.get("ES", market="futures", timeframe="1m")       # 1m adjusted on-the-fly (RTH by default)
es_1m_full = fd.get("ES", market="futures", timeframe="1m", session="full", adjusted=False)
es_15m = fd.get("ES", market="futures", timeframe="15m")     # auto-aggregated from 1m (default auto_aggregate=True)
es_1h = fd.get("ES", market="futures", timeframe="1h", session="rth")  # 1h bars, RTH only
rolls = fd.futures_rolls("ES")
```

Notes:
- Futures stores only `1m` and `1d` natively. Any other intraday timeframe (e.g. `5m`, `15m`, `1h`) is
  automatically aggregated from `1m` on-the-fly when `auto_aggregate=True` (the default). Set
  `auto_aggregate=False` to get a `ValueError` instead (useful to assert no silent aggregation).
- Futures rolls: `futures_rolls()` gives one row per contract switch. `transition_time` (UTC, tz-naive) is the
  first new-contract 1m bar and `gap_minutes` the time since the last old-contract bar. `roll_date` is the first
  daily (RTH) bar on the new contract, so evening, Sunday and holiday-eve switches date to the next open session.
- Futures adjustment rule: bars before the switch get the old contract's factor; daily bars before `roll_date`,
  intraday bars (any session) before `transition_time`. Aggregated intraday bars are built from adjusted 1m.
  With `session="full"`/`"eth"` a session runs from the hour of the RTH close to the same hour next day
  (ES 16:00, CL 14:00), so Globex evenings are not cut at midnight and bar edges do not depend on `start`.
- The ratio compares the last old-contract bar with the first new-contract bar. When the switch spans a closure
  (a weekend or the daily break; large `gap_minutes`), the price move over that closure is folded into the ratio.
- Futures lifecycle knobs (optional): `chunk_days`, `max_workers` (default `2`), `retries`, `backoff_*`, `resume`.
- One listed contract (e.g. `MNQH7`, apart from the root's continuous series): `fd.sync_futures_contract("MNQH7",
  start, end)` downloads its 1m bars (Databento `raw_symbol`) for `[start, end)` UTC into
  `<store>/databento/futures/contracts/1m/MNQH7.parquet` (time UTC tz-naive, open, high, low, close, volume,
  contract), outside the root file, its state and root discovery. The window is replaced by what Databento returns
  now, so a re-run fills minutes published late; rows outside it stay. When Databento names an earlier available
  end (publication or licence lag) only the window up to it is replaced. It returns `{contract, rows, downloaded,
  end, newest}`. `fd.read_futures_contract("MNQH7", start=None, end=None)` reads it (empty when nothing is stored).

## Crypto (Binance Vision + CCXT)

```python
import photondata as fd

# Download USDT-M perps (default)
fd.download_crypto(["BTCUSDT", "ETHUSDT"], start="2020-01-01", timeframe="1d")
fd.download(["BTCUSDT"], market="crypto", timeframe="1h")  # via generic download

# Download spot
fd.download_crypto(["BTCUSDT"], start="2020-01-01", market_type="spot")
fd.download(["BTCUSDT"], market="crypto-spot", timeframe="1d")

# Read bars (unified API)
btc = fd.get("BTCUSDT", market="crypto")                    # perps
btc_spot = fd.get("BTCUSDT", market="crypto-spot")           # spot
close_wide = fd.get(["BTCUSDT", "ETHUSDT"], market="crypto", columns="close", stack=False)

# Incremental update (BV + CCXT tail)
fd.update_crypto()                           # all previously downloaded symbols/timeframes
fd.update_crypto(["BTCUSDT"], market_type="spot")  # spot update

# Current partial candle
live = fd.get("BTCUSDT", market="crypto", realtime=True)  # requires ccxt

# List available symbols
fd.crypto_symbols()                     # USDT-M perps
fd.crypto_symbols(market_type="spot")   # spot

# Funding rates (CCXT only, USDT-M perps)
fd.download_crypto_funding(["BTCUSDT", "ETHUSDT"], start="2022-01-01")
rates = fd.crypto_funding("BTCUSDT")
```

Notes:
- Source: Binance Vision S3 (free, no API key, includes delisted coins) + CCXT for last-mile.
- Timeframes: `1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h`, `4h`, `6h`, `8h`, `12h`, `1d`, `3d`, `1w`, `1mo`.
- `adjusted` is ignored for crypto (always raw).
- `realtime=True` fetches current partial candle from CCXT (requires `pip install ccxt`).
- `update_crypto(ccxt=True)` (default) appends CCXT tail after BV upsert. Set `ccxt=False` for BV-only.
- Perp data: `binance/crypto/bars/...`; spot data: `binance-spot/crypto/bars/...`; funding: pseudo-timeframe `"funding"`.
- Delisted perps are cut at their exchangeInfo `deliveryDate`. `download_crypto(..., deliveries={symbol: time})` and
  `update_crypto(..., deliveries=...)` use the mapping given instead of calling exchangeInfo (pass `{}` for no cuts);
  without the argument both call exchangeInfo as before.
- Auto-aggregation on `market="crypto"` / `"crypto-spot"` (for example `timeframe="10m"` from stored `5m`) sums
  `volume`, `quote_volume`, `trades`, `taker_buy_volume` and `taker_buy_quote_volume`, and places buckets on fixed
  UTC boundaries (minutes since 00:00 UTC divided by the bucket size, shifted by `bar_offset`), labelled at the
  bucket start; no bucket labelled before the requested `start` is returned. A missing first bar no longer moves
  the buckets. Changed 2026-11-25: before, the four extra fields
  kept the last bar's value and buckets started at the day's first observed bar. Equities and futures are unchanged.

## Datasets

Catalog datasets are Binance USD-M data other than trade klines, plus exchange specs and daily market cap. Each
is one row of `CATALOG` in `flexdata/datasets.py`. `source` names the fetcher: `binance_vision`,
`binance_exchangeinfo` (specs) or `cmc` (market cap).

| Name | Binance Vision type | Files | Kind | `time_end` | Fields | Freshness |
|---|---|---|---|---|---|---|
| `mark_1h` | `markPriceKlines/1h` | monthly + daily | interval | open + 1h | open, high, low, close | yesterday |
| `premium_1h` | `premiumIndexKlines/1h` | monthly + daily | interval | open + 1h | open, high, low, close | yesterday |
| `funding` | `fundingRate` | monthly only, plus a REST tail (below) | event | `calc_time` floored to the second (raw kept as `time_raw`) | rate, interval_hours | end of last complete month (the tail makes it the last settlement) |
| `metrics_5m` | `metrics` | daily only | point | `create_time` | oi, oi_value, top_account_ratio, top_position_ratio, account_ratio, taker_ratio | yesterday |
| `metrics_1h` | view of `metrics_5m` | none (reads `metrics_5m`) | point | `create_time`, whole hours only | as `metrics_5m` | yesterday |
| `specs` | fapi `exchangeInfo` (not Binance Vision) | one snapshot a run, change log | point | response receipt time (UTC) | tick_size, lot_step, min_qty, max_qty, market_lot_step, market_min_qty, market_max_qty, min_notional, onboard_date, delivery_date | today |
| `market_cap_1d` | a CSV you load with `db.seed_market_cap` | none (seeded only) | point | date + 1 day | market_cap (USD) | yesterday |

`funding` also has two derived fields, computed at read time and never stored: `mark` and `rate_x_mark` (see below).

```python
import photondata as fd

db = fd.open()
db.update_dataset("mark_1h", ["BTCUSDT"], start="2024-01-01")  # symbols=None: every listed symbol
db.update_datasets(deliveries={"ORBSUSDT": "2024-12-09 09:00"})  # every row
mark = db.get_dataset("mark_1h", symbols=["BTCUSDT"], start="2026-09-01", end="2026-09-30", fields=["close"])
db.datasets()  # catalog rows plus symbols, first, last, missing_chunks
db.dataset_coverage("funding")  # {symbol: (start, end, missing_days)}: days inside start..end and not missing are complete
# missing_days: failed or absent chunks, plus (Binance Vision rows) every day inside start..end with no stored record
```

Time kinds:
- `interval`: a record covers `[time_end - interval, time_end)`; `time_end` is the open time plus the interval.
- `point`: a reading taken at `time_end`.
- `event`: something that happened at `time_end` (a funding settlement).

Every record has `available_at = time_end + publish_delay` (0 for every row except `market_cap_1d`, 1 hour).
Reads use `available_at`. `max_age` is the carry limit for reads: the row's cadence, `3650d` for specs (a change
log is carried until the next change), `8d` for `market_cap_1d` (only real observations are stored), none for
events.
`get_dataset` returns a long frame with `time_end`, `available_at`, `symbol` and the fields, UTC tz-naive. A date-only
`end` includes that whole UTC day.

Storage: `<root>/binance/crypto/data/<name>/<SYMBOL>.parquet`. The key column `time` holds `time_end` (unlike bars,
whose `time` is the bar start). `state.json` in the same folder keeps per symbol `start`, `end`, `last_updated`,
`missing_chunks` and `cut`.

Update rules:
- `symbols=None` means every symbol the Binance Vision listing has for the row, so new listings are picked up. An
  empty list does nothing (the same for `update_datasets(names=[])` and `get_dataset(symbols=[])`).
- Each symbol resumes after its stored end. With `start`, the days in `[start, end]` that have no stored records are
  fetched too, so a backfill stops at `end` and a later one can fill what is left. `end` defaults to yesterday UTC.
- One update per symbol runs at a time: state is reread, merged and written under the symbol's lock.
- Monthly files are used where listed; daily files cover the current month and any month without a monthly file
  (or whose monthly file answers 404).
- A monthly file can lack days that its daily files have (June 2026 mark and premium files lack 06-29 for
  hundreds of symbols). Days a monthly file lacks inside the symbol's range are fetched from the daily files.
- `missing_chunks` lists file labels that failed or are absent inside the symbol's listed range (holes). They are
  retried with the new days on every update, and a gap clears only when its own day (or month) gives records
  from a daily or monthly file; an empty or misdated file does not clear it. Days before a symbol's first file or
  after its last are not holes. For `funding` the
  current month has no file yet; that is the monthly freshness, not a hole.
- Funding tail: an update of `funding` with no `end` then asks the public fapi `fundingRate` endpoint (no key,
  1.5 requests/s, the host-wide Binance ban file is obeyed) for each listed symbol's settlements after its stored
  end (a symbol with no file: from the first day of last month, but not when its download failed in this run: the
  next run fetches its whole history first), so a read is current to the last settlement.
  Rate and `time_raw` equal Vision's to the millisecond; `interval_hours` is the gap from the settlement before
  (Vision's own field on 99.97% of 3.1M stored settlements; it differs around an interval switch).
  With no symbols named (the nightly run) it also asks every contract the stored `specs` show TRADING, so a
  contract listed this month (no monthly file yet) has funding too. A stored settlement is never overwritten. A
  contract delivered (in `deliveries`) within the last 31 days is still asked, capped at its delivery, because
  the monthly files resume the day after the stored end; one delivered before that is not asked. A failed or
  banned call leaves the file as it was without failing the dataset; the result's `tail` says
  asked/written/failed. After the first tail run the stored end stays current, so later monthly files are not
  fetched again: funding then comes from the endpoint (equal to the files, interval_hours as above).
- Delisting cut (the four Binance Vision rows): only a `deliveries` entry passed in ({symbol: delivery time, UTC}) cuts; records
  after it are dropped and the last file day follows from it per kind, so a settlement at a midnight delivery is
  kept. Without an entry nothing is trimmed and state says `cut: unverified` (leftover padding after a delisting is
  harmless: consumers attach dataset values to existing trade bars). No exchangeInfo call is made.
- Retries stop at the effective end (`end`, or the delivery day); the rest of a gap stays in `missing_chunks`. Only
  records that survive the cut clear a gap.
- Requests are paced at `MAX_REQUESTS_PER_SECOND` (3). Reruns write nothing when nothing changed.

### Specs (`specs`)

- `db.update_dataset("specs")` makes one fresh exchangeInfo request through the ban-aware connector path (the
  host-wide Binance ban file is read first; a 418 or 429 records a ban). The connector's 6 hour cache is never
  used for specs. A ban or any failure returns `failed: 1` with the error and writes nothing. There is never a
  second call in a run. `symbols`, `start` and `end` are ignored.
- One row per USD-M contract, stamped with the time the response was received (UTC), not Binance's `serverTime`. Numeric fields: `tick_size`, `lot_step`, `min_qty`,
  `max_qty`, `market_lot_step`, `market_min_qty`, `market_max_qty`, `min_notional`, `onboard_date` and
  `delivery_date` (epoch seconds as float, NaN when absent or the far-future placeholder of perpetuals). Text
  columns stored next to them, readable with `fields=` but not numeric fields: `contract_type`, `status`; and
  `seed` (1 for seed rows, 0 for real snapshots).
- Change log: a row is written only when a field, `contract_type` or `status` differs from the symbol's latest
  stored row. The comparison, the write and the state update run under the symbol's lock, so two concurrent runs
  write one change. An unchanged snapshot writes no file and only moves `last_updated` in `state.json`; coverage measures
  the specs lag from that check date.
- Seed: `db.seed_specs(csv_path)` loads the team specs CSV (columns `Date`, `Symbol`, `binance_tick_size`, ...)
  as one row per symbol stamped at that symbol's `Date` (its listing date), `seed` = 1, dates and text empty.
  Binance publishes no specs history, so before the first real snapshot the specs are the last known values,
  assumed constant since listing.
- `db.deliveries_from_specs()` returns `{symbol: delivery time}` for contracts whose latest row has a real
  delivery date that has already passed and a status other than `TRADING` (the same elapsed check as the
  connector's delisting map). This is the `deliveries=` the nightly job passes to the Binance
  Vision rows and to `download_crypto` / `update_crypto`.

### Market cap (`market_cap_1d`)

- One value a day per Binance contract symbol; `time_end` = date + 1 day (the day's value is complete at its end),
  `available_at` = `time_end` + 1 hour. The 1 hour delay is provisional: it is to be set from publication evidence
  (when day D's listing first becomes available).
- Only real observations are stored. Reads carry the last one for up to `max_age` (8 days), then the value is
  missing.
- Seed: `db.seed_market_cap(csv_path)` loads the team CSV (`date`, `symbol`, `market_cap`, keyed by Binance
  contract symbol). Dropped: non-finite or non-positive caps; repeated (date, symbol) rows (the last is kept);
  and carried copies, a value exactly equal to the same symbol's value on the previous day (the CSV fills weekly
  values forward). The result counts each kind.
- Updates: this release has no updater for `market_cap_1d`. `db.update_dataset("market_cap_1d")` writes
  nothing and says so in `skipped`; load caps with `db.seed_market_cap(csv_path)`.
- The weekly sidecar (`sync-crypto-market-cap`) is unchanged.

### Views and derived fields

- `metrics_1h` is a view: a catalog row with `view_of = "metrics_5m"` that reads the `metrics_5m` files and keeps
  only readings at whole hours (`time_end` minute and second 0). A missing 11:00 reading stays missing (11:05 is
  not moved onto it). No copy on disk; `update_dataset("metrics_1h")` writes nothing and says it is a view.
- `funding` derived fields (`derived` on the row): `mark` is the `mark_1h` open of the interval that starts at the
  settlement time floored to the hour, the mark at the settlement instant (a proxy for Binance's settlement mark:
  mean absolute error 0.21 bp of price against the settlement `markPrice`, about 3x closer than the previous
  interval's close); `rate_x_mark = rate * mark`.
  Both are NaN when that mark record is missing. Ask for them with `fields=["rate", "mark", "rate_x_mark"]`.

Adding a row: a new Binance Vision type with a known layout (`kline`, `metrics`, `funding`) is one `Dataset` row in
`CATALOG`. A new CSV layout is one parse function in `LAYOUTS`; a new `time_end` rule is one branch in `parse_file`.

## EODHD (alternative equities source)

EODHD is supported as a pluggable connector via `source="eodhd"`. Useful as an alternative vendor for US equities, quick symbol lists, and simple real-time quote snapshots.

For country/exchange-specific daily equity stores, use source namespaces:

```python
import photondata as fd

# Legacy/default EODHD store remains unchanged.
fd.download(["AAPL"], source="eodhd", start="2015-01-01")

# Namespaced EODHD stores use plain local tickers and isolated storage.
fd.download(["RY"], source="eodhd/to", start="2015-01-01")   # Toronto Exchange, EODHD code TO
fd.download(["BNS"], source="eodhd/to", start="2015-01-01")
fd.download(["CBA"], source="eodhd/au", start="2015-01-01")  # ASX, EODHD code AU

ry = fd.get("RY", source="eodhd/to", realtime=False)
cba = fd.get("CBA", source="eodhd/au", realtime=False)
```

Storage paths are source-isolated:

```text
<root>/eodhd/bars/1d/raw/AAPL.parquet
<root>/eodhd/to/bars/1d/raw/RY.parquet
<root>/eodhd/v/bars/1d/raw/<ticker>.parquet
<root>/eodhd/au/bars/1d/raw/CBA.parquet
```

Verified EODHD exchange namespaces:

| Source | EODHD exchange | Market |
| --- | --- | --- |
| `eodhd/to` | `TO` | Toronto Exchange |
| `eodhd/v` | `V` | TSX Venture |
| `eodhd/au` | `AU` | Australia ASX |

Other syntactically valid namespaces such as `eodhd/lse` resolve mechanically to `EodhdConnector(exchange="LSE")`, but only the verified namespaces above are documented as supported here. `eodhd/us` is an explicit separate store; keep using legacy `eodhd` for the existing US EODHD data path.

Guardrails:

- Non-US EODHD namespaces are daily-only in this first implementation. Intraday downloads/updates raise until exchange-specific calendars/timezones are implemented.
- Non-US EODHD daily reads skip realtime snapshot merging because the current snapshot date logic is US/Eastern based.
- Source names are the country/exchange API. Do not suffix strategy tickers (`RY.TO`, `CBA.AU`) unless you intentionally want vendor-formatted symbols outside the FlexData store contract.
- `download_all(source="eodhd/to", symbol_status="active"|"delisted"|"all")` writes ticker metadata into the same namespace.
- Historical volume-ranked universes are local-store based. Use explicit selector lag such as `asof_lag_sessions=1` for decision-time selection; active symbol lists alone are not survivorship-safe historical universes.

```python
import photondata as fd

# Download from EODHD instead of Polygon
fd.download(["AAPL", "MSFT"], source="eodhd", start="2015-01-01", timeframe="1d")
bars = fd.get(["AAPL", "MSFT"], source="eodhd", start="2020-01-01", realtime=False)
```

Notes:
- Credentials: set `EODHD_API_KEY` (or `flexdata/credentials.local.json` key `eodhd_api_key`).
- Supported timeframes: daily `1d`, `1w`, `1mo`; intraday `1m`, `5m`, `1h`.
- Symbol format: the connector maps `AAPL` ↔ `AAPL.US` internally (configurable exchange suffix; default `"US"`).
- Intraday timestamps: stored as **UTC tz-naive** in parquet; equities session selection happens at read-time via `get(..., session="rth|eth|full")`.
- Adjusted daily: EODHD provides `adjusted_close`; `flexdata` computes an adjustment ratio `adjusted_close/close` and scales OHLC accordingly. The adjusted output keeps `close_raw` alongside adjusted `close`.
- `realtime=True` appends today's partial candle using EODHD "real-time" endpoint. Pass `realtime=False` for pure stored history.

Custom connector options (e.g., non-US exchange):

```python
from photondata.core import FlexData
db = FlexData(connector_options={"eodhd": {"exchange": "LSE"}})
db.download("VOD", source="eodhd", timeframe="1d", start="2015-01-01")
```

## Auto-aggregate intraday timeframes

`fd.get()` with `auto_aggregate=True` (default) transparently aggregates any stored finer timeframe into the requested one.

```python
# 1m stored → request 15m, 1h, 4h, etc. → auto-aggregated on-the-fly
bars_15m = fd.get("AAPL", timeframe="15m")          # 5m→15m if 5m stored, else 1m→15m
bars_1h  = fd.get("ES", market="futures", timeframe="1h")  # 1m→1h (futures always from 1m)

# Non-standard intervals also work (any divisor of stored TF)
bars_7m  = fd.get("BTCUSDT", market="crypto", timeframe="7m")  # 1m→7m

# bar_offset: shift bucket boundaries (useful for overlapping window strategies)
bars_off = fd.get("AAPL", timeframe="1h", bar_offset=-2)

# Disable aggregation (FileNotFoundError if TF not stored natively)
bars_raw = fd.get("AAPL", timeframe="15m", auto_aggregate=False)
```

How it works:
- **Trigger**: `timeframe` not stored for this source → finds coarsest stored divisor TF →
  aggregates using vectorized bucket-key groupby (no Python loop; O(n log n)).
- **Pipeline order**: `read source_tf → session filter → aggregate → column filter → adjust → ET-naive`.
  Session filter is applied **before** aggregation to prevent cross-session bars.
- **Source TF selection**: picks coarsest stored TF to minimize data read
  (e.g. `{1m, 5m}` + request `15m` → reads `5m`, not `1m`).
- **Futures**: only `1m`/`1d` are stored natively; all other intraday TFs are always aggregated
  from `1m`. `_ensure_data` always receives the correct source TF (`1m`), not the user-visible TF.
- **`sync=True`** (default): if source TF is not yet downloaded, it is fetched automatically.
  `_ensure_data` receives `source_tf` so Polygon/Databento connectors are called with a valid TF.
- **Memory**: multi-symbol large universes use per-symbol parallel workers, keeping peak memory
  proportional to `max_workers × one_symbol_size` (not `all_symbols × size`).
- **`bar_offset`**: signed integer minutes; shifts bucket origin per session.
  `abs(bar_offset) < target_timeframe_minutes` is validated.

OHLCV aggregation rules:
- `open`: first, `high`: max, `low`: min, `close`: last, `volume`: sum
- `vwap`: volume-weighted average (`sum(vwap_i × vol_i) / sum(vol_i)`); NaN when total volume = 0
- `cnt`: sum, any other numeric column: last

## Equities update performance (grouped daily)

For Polygon daily updates, `update()` automatically uses the [grouped daily endpoint](https://polygon.io/docs/stocks/get_v2_aggs_grouped_locale_us_market_stocks__date)
when conditions are met (≥20 symbols, gap ≤5 days, all-daily timeframes). This fetches ALL tickers
in 1 API call per date instead of 1 per symbol, reducing typical daily sync from ~250s to ~37s
for ~570 symbols.

```python
fd.update()                          # grouped by default (fast)
fd.update(use_grouped=False)         # per-symbol (slow, but does full adjusted redownload)
```

- **Transparent**: `fd.get(sync=True)` uses grouped automatically; no caller changes needed.
- **Data identical**: grouped endpoint returns the same OHLCV as per-symbol.
- **Adjusted data**: grouped path upserts new bars only. The adjusted refresh that follows in `fd.get(sync=True)`, or
  `fd.refresh_adjusted("polygon")` after `fd.update()`, finds a new split and downloads that symbol's history again.
- **Fallback**: symbols not in grouped response (delisted, OTC) fall back to per-symbol automatically.

## Ticker rename stitching

Some tickers have changed names historically (e.g. QQQ→QQQQ→QQQ, FB→META). `flexdata` can physically merge the old alias data into the canonical parquet so `pd.read_parquet("QQQ.parquet")` returns continuous history.

```python
import photondata as fd

# 1) Download alias tickers (from the built-in rename map)
fd.download_aliases()

# 2) Stitch alias data into canonical parquets
fd.stitch_renames()

# Discover renames automatically via Polygon API (adds to map)
fd.discover_renames(["QQQ", "META"])

# Then download + stitch
fd.download_aliases()
fd.stitch_renames()
```

Notes:
- Rename mapping is stored in `symbol_renames.json` (ships with QQQ and META; user-extensible).
- Adjusted daily data is boundary-aligned (ratio scaling) so the series is continuous.
- Idempotent: second run skips already-stitched symbols (alias parquets deleted after stitch).
- `download()` and `update(adjusted_mode='redownload')` warn when operating on rename-mapped symbols.

## Ticker reuse (entity-aware reads)

Some tickers have been used by different companies over time (e.g. V = Vivendi until 2006, then Visa from 2008). By default, `fd.get()` returns only the **current** entity's data, preventing stale cross-entity contamination in backtests.

```python
import photondata as fd

# Default: current entity only (Visa data, 2008+)
df = fd.get("V")

# Explicit: get ALL history with an entity label column
df = fd.get("V", entity="all")
# df["entity"] → "VIVENDI ADS" / "VISA INC"

# Prior entity by name or position
df = fd.get("V@VIVENDI")
df = fd.get("V@1")  # first prior entity

# Detect ticker reuse across the database (uses Polygon point-in-time API)
fd.detect_reuse()
```

Notes:
- Reuse mapping is stored in `symbol_reuse.json` (auto-populated by `detect_reuse()`).
- Symbols not in the reuse map are completely unaffected.
- `entity` parameter only applies to equities; silently ignored for futures/crypto.

## Ticker changes and reuse

Alpaca serves a ticker as the company that holds it today, with that
company's history under earlier names (META includes the FB years). EODHD
index membership normally keys on the same company. FlexData keeps the two in
step and handles the cases they do not settle.

**Automatic (no action needed).**

- Source-wide `refresh_adjusted(sources="alpaca")` also calls
  `sync_ticker_changes("alpaca")`.
  It reads Alpaca's name changes, mergers and worthless removals since 2017
  (about ten requests), builds one rename chain per company, and stores chains
  that mention a stored symbol or a cached index member in
  `alpaca/symbol_renames.json` with `"origin": "alpaca"`. Hand-written entries
  are kept; earlier provider entries are replaced. A failure only logs a
  warning.
- `index_constituent_events()` (and `index_members`, `index_symbols`,
  `index_membership`, universe reads) relabel a membership row to the current
  ticker when the vendor still lists the old ticker after the rename (the row
  starts on or before the rename and ends after it). Renames come from the
  provider chains in the store and the override histories. The free S&P 500 list
  (`provider="community"`) names members by their ticker on the day, so there a
  row that ends up to 7 days before the rename is relabelled too, and the
  shipped `data/symbol_renames.json` (FB to META) counts as well. Old tickers
  that another company took later are never relabelled through. The cache keeps
  the vendor rows.
- Index panels (`get(universe=..., membership="column"|"filter")`, daily,
  adjusted) do not serve a member whose adjusted close moves 10x or more
  between two consecutive member rows. The symbol is dropped, logged, and
  listed in `df.attrs["_flexdata_failed_symbols"]` alongside other symbol failures. Jumps outside membership are ignored, and so are reviewed jumps
  in the override `jumps` section (on their listed day only).

**Reviewed overrides** live in `data/ticker_overrides.json` (shipped with the
package; change it by commit and release):

- `symbols`: one company's tickers over time. Daily downloads of the key (the
  current ticker) are composed from the segments, each fetched under its own
  ticker (Alpaca with `asof` = the segment's last day). Older adjusted segments
  are rescaled at each boundary so the adjusted/raw ratio is continuous. A
  segment failure, or a raw close move of 10x across a boundary, fails the
  symbol instead of storing a partial or mixed series. Incremental updates
  inside the current segment are plain requests.
- `reuse`: a ticker now held by a different company, or a provider series that
  cannot be joined across a day (a spin-off the provider adjusts wrongly or not
  at all). Reads serve only rows from `current.start`; `"SYM@1"` reads the prior
  rows. Same semantics as `symbol_reuse.json`, but shipped. The entry applies to
  every source unless it lists `"sources"`: Polygon files other securities
  under MS (before 2006-01-17) and WM (before 2009-08-05), while EODHD keeps
  Morgan Stanley's and Waste Management's own history there.
- `membership`: per index, replaces every interval of the listed symbols;
  `[]` removes the symbol. It applies when the vendor list mentions any listed
  symbol.
- `jumps`: reviewed one-company moves of 10x or more (`{"date", "reason"}`
  per symbol), such as Lehman's bankruptcy filing on 2008-09-15. Index panels
  serve the symbol through that day; a 10x move on any other day still drops it.

Examples of reviewed overrides include BHVN, POM (ticker reuse), CIVI (Alpaca, Polygon), AQB (bad pre-listing
prints), SSP (unadjusted 2008 spin-off), SITC (Alpaca adjusts the 2018 RVI
spin-off as a 1:10 split), MS and WM (Polygon only), and the genuine crashes
LEH, OST and POM (`jumps`). The `reason` of each entry has the evidence.

Adjusted Alpaca bars never go to or below zero. Alpaca has priced some spin-off hand-outs in the wrong unit
(International Paper's DS Smith spin-off, 2026-12-07, came out as a factor of about -1.31), which turns every
older adjusted price negative or 0.00. The connector drops such an impossible factor step (set to 1, a warning
names the symbol and dates) and keeps every real one.

Some of Alpaca's older steps are possible but wrong: a split or spin-off it lacks (IGSB 2018-08-08, a false -50%) or
has in the wrong size (FTV 2025-06-30). `data/alpaca_corrections.json` lists those of more than 5% in liquid names;
the connector applies them to every adjusted bar before the day, volume included where shares were split. An entry
needs two other sources and a sane move on the day; payouts Alpaca counts after foreign tax are not errors. Smaller
wrong payouts are not listed. On the day of a ticker change, first download the name again: a refresh by a
version before 0.1.2 could leave a false step there that Alpaca does not have (VISN, CENN). Where fresh bars have it
too (RTX 2020-04-03), it is listed. Weekly and monthly bars stay as Alpaca gives them.

`python -m photondata repair-adjusted --path <root>` brings the stored daily files in line with both, without a
download, and can be run again at any time. It names a listed day whose stored step is neither Alpaca's old one nor
the right one: then Alpaca has changed its history and the entry has to go. Run it right after an upgrade, before
older bars are added to a listed name.

Seeded case (2026-10-13): Paramount. `SKYD` = CBS (to 2019-12-04), VIAC (to
2022-02-16), PARA (to 2025-08-06), PSKY (to 2026-10-05), SKYD; S&P 500 member
from 1994-09-30. PARA from 2025-08-07 is Banzai International and not a member.

Repair after adding an override or when a cached series is mixed: download the
affected symbol again through the normal path, for example

```bash
python - <<'PY'
import photondata as fd
db = fd.open()
db.download("SKYD", source="alpaca", timeframe="1d", start="2016-01-01")
PY
```

`download()` replaces bars only over the span the provider returned and never
deletes bars outside it, so a mixed parquet that extends further back than the
new series (for example an old company's rows under a reused ticker) keeps
those rows; remove that file deliberately before downloading again.

Not handled automatically: a ticker reused through a new listing with no
corporate action, membership that follows a reused ticker (needs a
`membership` override), mergers the index treats as the same company (needs a
`symbols` override), and intraday composition.

## Enhanced daily candles

Build daily bars with extra intraday snapshot columns (`pm10`, `o5`, `h11`, `c5`, `ah60`, ...).

```python
import photondata as fd
from datetime import time

# 1) Download intraday (stored full-session by default)
fd.download(["AAPL", "MSFT"], timeframe="5m", start="2019-01-01")

# 2) Build enhanced daily (default mode='candle', lookahead-safe exact lookup)
enh = fd.enhanced_daily(["AAPL", "MSFT"], start="2020-01-01")

# Optional: nearest-previous fallback mode for sparse/missing bars
enh_asof = fd.enhanced_daily(["AAPL", "MSFT"], mode="asof")

# Optional: custom time points (dict[str, datetime.time])
custom = fd.enhanced_daily("AAPL", timepoints={"lunch": time(12, 30)})
```

Notes:
- `mode="candle"` (default): exact bar at `T - bar_duration` (strict, no approximation).
- `mode="asof"`: nearest previous completed bar on the same day.
- With `adjusted=True` (default), snapshot columns are scaled by daily `adj_close/raw_close` ratio.

## Alpaca true auction open/close

Alpaca daily equities reads can opt into a separate SIP-based auction cache that augments stored bars
with one primary open auction and one primary close auction per symbol/date.

```python
import photondata as fd

bars = fd.get(
  "AAPL",
  source="alpaca",
  timeframe="1d",
  start="2024-06-01",
  end="2024-06-30",
  get_true_open_close_auction_prices=True,
)

swapped = fd.get(
  "AAPL",
  source="alpaca",
  timeframe="1d",
  start="2024-06-01",
  end="2024-06-30",
  get_true_open_close_auction_prices=True,
  swap_open_close_with_true_auction_prices=True,
)
```

Returned columns by default:
- `open_auction`, `close_auction`
- `open_auction_volume`, `close_auction_volume`

Important contract:
- Default `fd.get(...)`, `fd.download(...)`, and `fd.update(...)` behavior is unchanged unless one of the auction flags is enabled.
- Supported surface is intentionally narrow: `source="alpaca"`, `timeframe="1d"` only.
- Auction rows are stored outside the regular bars tree in `alpaca/auctions/raw/` with separate `auction_state.json` coverage tracking. Older days asked for later are fetched then. A cache written before 2026-12-24 is asked again once.
- Auction joins are left-only augmentation of existing daily bars. Missing auction data never creates new rows.
- `swap_open_close_with_true_auction_prices=True` only overwrites sides where a joined auction value is present.
- Current-day adjusted realtime rows intentionally keep same-day auction values as `NaN` until a later sync/finalization pass.
- `sync=False` reads only from the local auction cache. No auction network calls are made.

Optional `source_opts` keys for this path:
- `auction_include_diagnostics`: keep auction metadata and validation columns in the output.
- `auction_strict`: raise when a requested side is unavailable after the join.
- `auction_diff_warn_threshold`: warn when auction-vs-bar deviation exceeds this fractional threshold.
- `auction_warn_same_day_missing_after_close_only`: suppress same-day missing close warnings until after the close grace period.
- `auction_allow_unmapped_primary`: allow official-condition fallback when listing exchange mapping is unavailable.
- `auction_batch_size`, `auction_chunk_days`, `auction_limit`, `auction_retries`, `auction_backoff_max_seconds`: network/backfill tuning knobs for the auction sync helper.

## Stocks vs ETFs

`download_all()` is source-driven and supports Polygon `type` filtering:

```python
# Common stocks only
fd.download_all(market="stocks", type="CS", timeframe="1d")

# ETFs only
fd.download_all(market="stocks", type="ETF", timeframe="1d")
```

Local symbol listing can filter by metadata type:

```python
stocks = fd.symbols(timeframe="1d", asset_type="CS")
etfs = fd.symbols(timeframe="1d", asset_type="ETF")
```

## Missing data behavior

- Single-symbol `get`: raises `FileNotFoundError` with a clear download hint.
- Multi-symbol `get`: logs warnings for missing symbols and returns available data.

## SQL examples

`db.sql()` exposes a `data` view and supports `$bars` placeholder:

```python
# against data view
df = fd.sql("SELECT symbol, count(*) n FROM data GROUP BY symbol ORDER BY n DESC LIMIT 10")

# direct parquet reference via placeholder
df = fd.sql("SELECT count(*) AS n FROM read_parquet($bars)")
```

## Instance usage

```python
import photondata as fd

db = fd.open("/data/flexdata")
db.download("AAPL", timeframe="5m", start="2024-01-01")
x = db.get("AAPL", timeframe="5m", adjusted=True)  # adjusted reconstructed from daily
```

## Timestamp conventions

- **Public range bounds**: `start` is inclusive. A date-only `end` includes that
  entire calendar/session date; a timestamp `end` is exclusive (`[start, end)`).
  `YYYY-MM-DD` strings and `datetime.date` values are date-only. Datetimes and
  pandas Timestamps remain timestamp bounds even at midnight. Connectors
  translate this contract to each provider's native range convention.
- **Intraday storage (all markets)**: parquet `time` is **UTC tz-naive**.
- **Daily storage (US markets)**: parquet `time` is **ET session date** (tz-naive midnight).
- **`get()` output defaults**:
  - crypto: **UTC tz-naive**
  - equities: **US/Eastern tz-naive**
  - futures: **US/Eastern tz-naive**
- **Intraday `start/end` interpretation**: equities+futures are interpreted in **ET**, crypto in **UTC** (date-only bounds expand to full day).

## Migration note (legacy equities intraday)

Older databases may have equities intraday stored as **ET tz-naive**. Current flexdata expects intraday stored as **UTC tz-naive** and will raise (by default) to prevent silent time shifts.

- **Recommended**: purge intraday + re-download.
- **Advanced**: in-place conversion helper:

```python
import photondata as fd
fd.migrate_intraday_equities_to_utc(dry_run=True)
fd.migrate_intraday_equities_to_utc(dry_run=False, confirm=True)
```

## Main API summary

- Data lifecycle: `download`, `download_all`, `update`, `clear`, `rebuild_state`, `download_aliases`, `stitch_renames`, `discover_renames`, `detect_reuse`
- Futures lifecycle: `download_futures`, `update_futures`, `rebuild_futures`, `futures_rolls` (use `market="futures"` for reads)
- Crypto lifecycle: `download_crypto`, `update_crypto`, `crypto_symbols`, `download_crypto_funding`, `crypto_funding` (reads via `market="crypto"` or `market="crypto-spot"`)
- IBKR short-stock archive: `download_shortstock`, `shortstock` (local as-of read, status in attrs)
- Reads: `get`, `symbols`, `info`, `size`
- Analytics: `universe`, `sql`, `enhanced_daily`

## Daily data quality

Quality behavior is opt-in. The default and `quality="source"` return the stored
source view unchanged; `quality="strict"` masks only reviewed intervals recorded
in `<data-root>/quality/exceptions.json`.

```python
fd.get("AAPL", quality="source")
fd.get("AAPL", quality="strict")
fd.audit_quality("AAPL", source="eodhd", peer_source="polygon")
```

Audits use local daily parquets and never download or synchronize data. Peer
evidence is optional; unavailable or incompatible coverage is `not_assessed`.
Each source, including Alpaca and daily crypto, works independently. Crypto uses
only asset-neutral rules. Ranked universes, futures, and non-daily strict reads
are rejected in v1.

EODHD can reject missing or invalid adjustment ratios during future ingestion:

```python
db = fd.open(connector_options={"eodhd": {"adjustment_policy": "strict"}})
db.download("AAPL", source="eodhd")  # fetches adjusted and raw lanes
bars = db.get("AAPL", source="eodhd", quality="strict")
```

`adjustment_policy="strict"` normalizes newly downloaded EODHD daily bars. It
does not reinterpret existing parquets. Read-time `quality="strict"` separately
masks reviewed exceptions in stored daily bars.

## Coverage CLI

```text
python -m photondata coverage [--path ROOT] [--source SOURCE] [--symbols A,B] [--timeframe 1d] [--csv FILE]
```

Read-only. One row per source, timeframe, lane and symbol: `first`, `last`, `rows`, `gap_rule`,
`missing_days`, `largest_gaps` and the state's futures `missing_ranges`. Equity sources use XNYS sessions
(2000 onwards); futures and crypto flag only gaps longer than 4 business days. Problem rows sort first; the
console shows 50 rows and `--csv` writes the full table.

Without `--source` and `--symbols`, each stored catalog dataset adds one line: `symbols`, `rows`, `first`, `last`
(time_end), `missing_chunks`, `freshness`, `target` (yesterday, or the end of the last complete month), `lag_days` of
the newest record day behind the target, and `behind` (symbols short of the target). A dataset whose state has
gaps but no file yet shows a zero-row line.

## Archive CLI

The archive module is lazy-loaded only for the `archive` command group.

```text
flexdata archive list
flexdata archive doctor [--write-test]
flexdata archive status DATASET [--json]
flexdata archive push DATASET [--dry-run]
flexdata archive restore DATASET [--archive-id ID] [--replace] [--sync]
flexdata archive evict DATASET [--confirm]
flexdata archive recover OPERATION_ID
```

Built-in datasets:

- `databento-equities-1m`: raw `databento/equities` one-minute Parquets, with
  narrow source state and metadata.
- `all`: every stable file in the FlexData root except locks, temporary files,
  archive work, and Syncthing internal directories.

Advanced bars selection uses `--source`, `--timeframe`, and exactly one of
`--raw` or `--adjusted`; `--symbols` optionally narrows it. Partial futures
selection is rejected because a safe futures bundle must also define continuous
contract and reference-data semantics.

### Remote and manifest contract

Objects are SHA-256 addressed:

```text
flexdata/v1/objects/sha256/<first-two-hex>/<full-sha256>
flexdata/v1/manifests/<selection-fingerprint>/<archive-id>.json
flexdata/v1/doctor/sha256/<full-sha256>
```

Manifests use schema version 1, canonical sorted JSON, FlexData-relative logical
paths, file sizes and SHA-256 hashes, selection metadata, and verification
status. A unique manifest is published only after the corresponding object tree
passes remote checksum verification. There is no mutable `latest` object;
restore selects the newest valid generation or an explicit archive ID.

The application credential is create/read-only. FlexData contains no remote
delete, purge, move, or sync operation. Superseded content objects therefore
remain until a separately authorized administrator performs garbage collection.

### Configuration

Set `gcs_archive.bucket` to your own bucket in the local configuration.
The default object prefix is `flexdata/v1`.

Credential discovery:

1. `gcs_archive.service_account` in the existing FlexData local configuration
   (compatibility/automation override);
2. `archive-service-account.local.json` beside the installed `archive.py`.

Optional local-configuration keys under `gcs_archive` are `bucket`,
`remote_root`, `work_root`, `transfers`, `checkers`, and
`rclone_executable`. `FLEXDATA_ARCHIVE_REMOTE` and
`FLEXDATA_ARCHIVE_WORK_ROOT` are advanced overrides.

Archive runtime files and operation journals default to
`<data-root-parent>/.flexdata-archive-work` when the data-root parent is
writable. Otherwise the runtime temporary directory is used. For a large push
from a read-only data mount, configure or pass `--work-root` on a volume with
free space up to the selection size; same-filesystem work roots use hardlinks
and require negligible data space. Ephemeral rclone and service-account files
are mode-restricted and removed when the manager closes.

## Benchmark helper

Run a small throughput benchmark:

```bash
python -m photondata.benchmark --symbols AAPL,MSFT,GOOG --start 2018-01-01 --timeframe 1d
```

It times `download`, `get`, `universe`, `sql`, `size` and prints row counts and elapsed seconds.
