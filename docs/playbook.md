# FlexData Playbook (for AI agents)

This is the canonical "how to use flexdata" reference for agents. Prefer these patterns over guessing.
For a high-level overview see the [README](../README.md). For detailed API docs see [reference.md](reference.md).

## What FlexData is

- Local-first OHLCV store (parquet per symbol) with a small API surface.
- Equities source: Alpaca (default for US equities/ETFs in `get`/`update`/`audit_quality`); Polygon for index tickers (VIX, VVIX, SKEW, VIX3M, `I:`/`^`). Alpaca adjusted = split+dividend; Polygon adjusted = split-only.
- Stale alarm: a synced daily `get` for current data whose last bar is older than the session before the last closed one logs a WARNING and lists it in `df.attrs["flexdata_stale"]` (list of {symbol, source, last_bar, expected}; absent when fresh). `stale="raise"` raises `flexdata.StaleDataError`.
- Futures source: Databento (continuous front-month, `.n.0`).
- Crypto source: Binance Vision (USDT-M perps, free, includes delisted).

## Core invariants (don't break these)

- **Range bounds**: `start` is inclusive; date-only `end` is inclusive;
  timestamp `end` is exclusive; naive US-equity timestamps use New York time.
  A midnight `Timestamp` is still a timestamp. The detailed authority is
  [reference.md](reference.md#timestamp-conventions).
- **Daily**: equities store both raw+adjusted; futures store derived daily raw+adjusted (built from 1m raw).
- **Intraday**: stored as **raw**; "adjusted intraday" is computed **on-the-fly** using daily ratio.
- **Futures**:
  - Only `1m` raw is ground truth.
  - Derived artifacts (`1d raw`, `rolls`, `1d adjusted`) are rebuilt from `1m raw`.
  - `instrument_id` is stored in raw 1m for roll detection but removed from user-facing reads.
- **Crypto**: stored as raw only (no adjustment concept); `adjusted` and `realtime` flags are ignored on reads.

## Quick recipes (copy/paste)

### IBKR US short-stock availability: daily archive and local as-of read

Run once a day in an environment with this FlexData version installed:

```bash
python -c 'import photondata as fd; print(fd.download_shortstock())'
```

```python
import photondata as fd

rows = fd.shortstock(asof="2026-10-13T09:30:00-04:00", max_age="1D")
if rows.attrs["stale"] or rows.empty:
    print(rows.attrs["reason"])
else:
    availability = rows[["isin", "available_shares", "available_at_least", "fee_rate"]]
```

The call archives one validated public FTP file as parquet under
`<FLEXDATA_PATH>/ibkr/shortstock/<UTC-download-date>/`; reads never download.
Selection uses the file's New York timestamp, converted to UTC, and never
chooses a file timestamp later than `asof`. Naive `asof` means New York time.
The default stale threshold is 24 elapsed hours, including weekends.
All source values remain text alongside the parsed fields. See
[the reference](reference.md#ibkr-short-stock-snapshots) for format validation,
source clock interpretation, status attributes, and vendor-time versus local
receipt-time semantics. Schedule downloads separately if you need regular snapshots.

### IBKR borrow fees for backtests

```python
import photondata as fd

fees = fd.fee_rate(["AAPL", "GME"], start="2018-01-01")  # percent per year
daily_cost = position_value * fees / 100 / 360           # IBKR accrues on a 360-day year
```

History (2013 on) comes from a one-time TWS backfill, `fd.download_fee_rate_history()`,
and the daily short-stock file extends it. See
[the reference](reference.md#ibkr-borrow-fee-history).

### IBKR bars (international stocks, FX)

```python
import photondata as fd

fd.download(["RY"], source="ibkr/tse", start="2020-01-01")                 # daily, stored
ry = fd.get("RY", source="ibkr/tse", start="2020-01-01")
bars = fd.ibkr_bars("AAPL", timeframe="5m", start="2026-12-08")            # intraday, not stored
```

Needs a logged-in TWS or IB Gateway and the market's data subscription. IBKR raw is split-adjusted, its
daily open is not the auction open, and its volume is below the consolidated tape. See
[the reference](reference.md#ibkr-price-bars).

### Equities: download + read

```python
import photondata as fd

# Name the same source in every call: download defaults to polygon, get to alpaca.
fd.download(["AAPL", "MSFT"], source="polygon", start="2015-01-01", timeframe="1d")  # stores both raw+adjusted
bars = fd.get(["AAPL", "MSFT"], source="polygon", start="2020-01-01")                # stacked MultiIndex by default
close_wide = fd.get(["AAPL", "MSFT"], source="polygon", columns="close", stack=False)
```

### Alpaca daily: opt-in primary auction open/close

```python
import photondata as fd

fd.download(["AAPL", "MSFT"], source="alpaca", timeframe="1d", start="2024-01-01")

bars = fd.get(
  ["AAPL", "MSFT"],
  source="alpaca",
  timeframe="1d",
  get_true_open_close_auction_prices=True,
  realtime=False,
)

swapped = fd.get(
  "AAPL",
  source="alpaca",
  timeframe="1d",
  get_true_open_close_auction_prices=True,
  swap_open_close_with_true_auction_prices=True,
  source_opts={"auction_include_diagnostics": True},
)
```

Rules for this path:
- It is completely opt-in. Default Alpaca reads and updates must behave exactly as before.
- It only applies to Alpaca daily equities (`source="alpaca"`, `timeframe="1d"`).
- Auction cache is separate from normal bar parquet and normal `state.json`.
- `sync=False` means cache-only auction reads. `sync=True` may backfill missing auction dates when credentials are available.
- Current-day adjusted realtime rows do not use same-day auction prices yet; they remain provisional by design.

### Futures: full backfill (robust) + read

```python
import photondata as fd
from photondata.sessions import FUTURES_SYMBOL_MAP

products = sorted(FUTURES_SYMBOL_MAP.keys())

# Alias works too: fd.download(products, market="futures", start="2015-01-01")
fd.download_futures(
    products,
    start="2015-01-01",
    chunk_days=90,     # date windows
    max_workers=2,     # bounded parallelism across symbols
    retries=5,         # exponential backoff on transient errors
    resume=True,       # rerunnable; starts near stored end
    build=True,        # rebuild daily+rolls+adjusted per product
)

adj_1d = fd.get("NQ", market="futures")                             # 1d adjusted (default)
raw_1m_full = fd.get("NQ", market="futures", timeframe="1m", session="full", adjusted=False)
rolls = fd.futures_rolls("NQ")
```

### Equities: incremental update

Adjusted intraday reads automatically refresh the same symbols' daily
adjusted/raw close inputs when `sync=True`. If the current live session is not
yet in the finalized daily cache, FlexData fetches only that missing day's
ratio; `sync=False` remains strictly local.

```python
import photondata as fd

# Update all symbols in local state (grouped daily endpoint by default — fast)
fd.update()

# Update specific symbols
fd.update(["AAPL", "MSFT"])

# Force per-symbol mode (full adjusted redownload — slow but corrects retroactive adjustments)
fd.update(use_grouped=False)
```

`sync=True` (the default on `fd.get()`) calls `update()` automatically. For large universes
(≥20 symbols, ≤5 day gap), Polygon's grouped daily endpoint is used — **2 API calls per date
instead of 1 per symbol**, making typical daily sync ~7x faster (~37s vs ~250s for 570 symbols).

Automatic adjusted-history maintenance follows the same request scope. For example,
`fd.get("QQQ", source="alpaca", sync=True)` updates and checks adjustments for QQQ only.
It does not scan every adjusted symbol stored under Alpaca. Use
`fd.refresh_adjusted(sources="alpaca")` or the `flexdata refresh` CLI when
source-wide maintenance is intended.

The check compares two stored adjusted closes per symbol with the provider's: the last session and, on Alpaca and
Polygon, one about a year back (Polygon: one grouped request per date for all symbols). The second one finds a payout or
split that the last bar already carries but older bars do not, and one the provider adds or corrects late. Only symbols that differ are downloaded again.

Alpaca mostly serves a renamed company's whole history under its current ticker, so the whole adjusted history is
replaced. When its reply starts later than the stored history, the older stored bars stay, moved to the new basis; so
do Polygon's when a plan serves fewer years than are stored. A
reply that ends before the stored history is refused and the symbol is in `failed_symbols`; the next refresh
asks again. Hand-joined histories of other providers are replaced only from the last rename on; after a later split
join them again with `stitch_renames()` (it needs the old ticker's file).

Versions before 0.1.2 left Alpaca bars before a rename out of every later payout and split. The daily
check finds that step only when the rename is less than about a year old. `fd.download(names, source="alpaca")` for the
renamed names in the store (keys of `alpaca/symbol_renames.json`) repairs once the names whose whole history Alpaca
serves. Where its reply starts at the rename, the older bars keep their step. Run
`fd.refresh_adjusted("alpaca")` first: a name it can still move by itself is no longer found after a download.

Alpaca can miss a payout, carry part of it, or drop one it had. Two optional checks against Yahoo
(`pip install 'photondata[yahoo]'`):

```bash
photondata refresh --sources alpaca --second-source yahoo    # remembered in this store; "none" turns it off
photondata check-adjusted SPY EWY TLT                        # read-only, last 10 sessions, one line
```

- With the second source on, a changed history is written only when every past ex-date step that moved agrees with
  Yahoo within 0.2% (plus cent rounding). Otherwise, also when Yahoo cannot be reached, the stored history stays and
  the symbol is in the result's `kept`, with one warning line for all of them.
- Today's ex-date is always taken from Alpaca, also on a kept history: Yahoo lists it only after the open.
- `check-adjusted` finds what a refresh cannot see: a payout that both Alpaca and the store lack. Run it after the
  open. It takes about half a second per symbol and exits 1 when a symbol differs or could not be checked.

Alpaca also corrects bars after the close (a false print in the high or low, a late official close). The source-wide
refresh therefore asks the last three stored sessions again, once a day, and rewrites only bars whose open, high, low
or close changed, raw and adjusted, with old and new value in one log line and in the result's `recent_bars`. If more
than 1% of the names (at least 5) moved by over 0.1%, nothing is rewritten and one warning says so. Volume is left as stored.
Bars before a ticker's last rename are left alone. `check-adjusted` also names a last bar whose high or low is more
than 3% outside Yahoo's; it changes nothing.

### Futures: incremental update (cheap)

```python
import photondata as fd
fd.update_futures()  # updates all cached futures in state.json
```

### Crypto: download + read

```python
import photondata as fd

# Download USDT-M perps (default)
fd.download_crypto(["BTCUSDT", "ETHUSDT"], start="2020-01-01", timeframe="1d")
fd.download(["BTCUSDT"], market="crypto", timeframe="1h")  # generic alias

# Download spot
fd.download_crypto(["BTCUSDT"], start="2020-01-01", market_type="spot")
fd.download(["BTCUSDT"], market="crypto-spot")

# Read
btc = fd.get("BTCUSDT", market="crypto")            # perps
btc_spot = fd.get("BTCUSDT", market="crypto-spot")   # spot

# Incremental update (BV + CCXT tail by default)
fd.update_crypto()                                    # all perps
fd.update_crypto(["BTCUSDT"], market_type="spot")     # spot

# Read with current partial candle from CCXT
btc_live = fd.get("BTCUSDT", market="crypto", realtime=True)

# Discover symbols
fd.crypto_symbols()                     # perps
fd.crypto_symbols(market_type="spot")   # spot

# Funding rates (CCXT only, USDT-M perps)
fd.download_crypto_funding(["BTCUSDT"], start="2022-01-01")
rates = fd.crypto_funding("BTCUSDT")
```

### Crypto semantics

- Timeframes: `1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h`, `4h`, `6h`, `8h`, `12h`, `1d`, `3d`, `1w`, `1mo`.
- No API key needed (Binance Vision is public S3). CCXT (optional) for last-mile / realtime.
- Columns: `open, high, low, close, volume, quote_volume, trades, taker_buy_volume, taker_buy_quote_volume`.
- Funding columns: `funding_rate, mark_price, index_price`.
- All timestamps are candle-open, tz-naive UTC.
- `adjusted=True/False` is ignored (always raw).
- `realtime=True`: current partial candle from CCXT (only when `end` is None/today).
- `update_crypto(ccxt=True)`: BV bulk + CCXT tail. `ccxt=False` for BV-only.
- Perps: `market="crypto"` / `market_type="um"`. Spot: `market="crypto-spot"` / `market_type="spot"`.
- Delisted perps: Binance Vision keeps publishing flat zero-volume bars after a contract's delivery. `download_crypto` / `update_crypto` (perps) read the delivery dates from one public exchangeInfo call per run (skipped while the shared Binance ban file is active) and store no such padding. Stores written before 2026-11-21 may still hold it: `python -m photondata.scripts.scan_post_delisting_bars`, then `repair_post_delisting_bars` (dry run by default).

## Futures semantics (important)

- **Supported timeframes (v1)**: `1m`, `1d` only. For others, resample from `1m`.
- **Sessions for intraday reads**: `session="rth"` (default), `"full"`, `"eth"`.
- **Overnight adjustment mapping**: for `session="full"`/overnight, intraday adjustment is keyed by **ET calendar date**.
- **Databento time ranges**: `end` is **exclusive** for `timeseries.get_range()`. flexdata's chunked downloader accounts for this.

## Ticker rename stitching

```python
import photondata as fd

# Download alias tickers and stitch into canonical parquets
fd.download_aliases()        # downloads FB, QQQQ, etc.
fd.stitch_renames()          # merges into META.parquet, QQQ.parquet

# Discover renames via Polygon API
fd.discover_renames(["QQQ", "META"])
fd.download_aliases()
fd.stitch_renames()
```

## S&P 500 without a paid key

```python
sp500 = fd.get(universe="sp500", universe_provider="community", source="yahoo",
               start="2010-01-01", end="2025-12-31", membership="column", realtime=False)
sp500.attrs.get("universe_members_without_prices")   # listed members Yahoo has no bars for
```

Approximate, community-maintained list; Yahoo lacks most delisted stocks, so results can still look
better than reality. Limits: [reference.md](reference.md#free-sp-500-list-no-key).

## Ticker changes and reuse (automatic)

Alpaca name changes are synced daily inside `refresh_adjusted(sources="alpaca")`;
index membership that still lists an old ticker is relabelled to the current
one, and index panels drop a member whose adjusted close jumps 10x between
member rows (`df.attrs["_flexdata_failed_symbols"]`). Cases the provider cannot
settle (Paramount: PARA -> PSKY -> SKYD; PARA reused by Banzai) go in the
reviewed `data/ticker_overrides.json`. Details:
[reference.md](reference.md#ticker-changes-and-reuse).

## Inspect / manage local store

```python
import photondata as fd

fd.info()
fd.info(market="futures")
fd.info(market="crypto")
fd.symbols(market="futures")
fd.symbols(market="crypto")

# Dangerous deletes require confirm=True for clearing everything/source
fd.clear("NQ", market="futures")
fd.clear(market="futures", confirm=True)
```

## CLI

All commands run as `python -m photondata ...` (or `photondata ...` when the script is installed).

```bash
python -m photondata refresh [--sources alpaca polygon] [--force]       # refresh adjusted daily; exit 1 on any failure
python -m photondata coverage --source databento/futures --symbols ES,NQ  # read-only coverage check
python -m photondata coverage --csv coverage.csv                          # every stored source/symbol to CSV
python -m photondata audit-quality AAPL --source eodhd --peer-source polygon
python -m photondata archive status databento-equities-1m                  # see "Remote archive operations"
```

`coverage` never downloads. Per symbol it prints the first and last bar, row count, missing days, the
largest gaps and any futures `missing_ranges` from state; symbols with problems come first and only the first 50
rows print (use `--csv` for all). Equity sources are checked against XNYS sessions from 2000; futures and crypto
have no holiday calendar here, so only gaps longer than 4 business days count. `--timeframe` defaults to `1d`
and `--path` to `FLEXDATA_PATH` or `~/data/flexdata`.

## Common gotchas

- Timestamped sync-conflict parquet copies named
  `<symbol>.sync-conflict-YYYYMMDD-HHMMSS-<device>.parquet` are excluded from
  canonical symbol discovery, wildcard queries, state rebuilds, and automatic
  state-derived updates. FlexData leaves the conflict files and persisted state
  entries untouched. A conflict copy does not satisfy a missing canonical
  `<symbol>.parquet`; recover or clean up those files separately after review,
  without assuming overlapping copies can be merged automatically.
- If futures download "hangs" but files are growing: tqdm may not flush lines; check parquet mtimes/sizes.
- Some Databento days are flagged "degraded" (warning). Treat as informational unless you're doing strict data-quality auditing.
- For futures, you may see partial tail gaps if Databento's latest available timestamp is earlier than "today midnight UTC". That's expected; rerun later.
- Alpaca true auction prices are SIP-only and use a separate cache; don't expect them to appear unless `get_true_open_close_auction_prices=True` is set on a daily Alpaca read.

## Audit daily source data locally

```python
import photondata as fd

audit = fd.audit_quality(
    ["AAPL", "MSFT"], source="eodhd", peer_source="polygon"
)
print(audit.attrs["manifest"])
```

The peer is optional. Missing symbols or dates remain `not_assessed` and never
block the source-local audit. To export the same result without downloading:

```bash
python -m photondata audit-quality AAPL MSFT --source eodhd --peer-source polygon --output audit.csv
```

After a finding is independently reviewed, add the narrow approved interval to
`<data-root>/quality/exceptions.json` with `action: "mask"`, a reason, evidence,
and a UTC `recorded_at`. Then request the reviewed view explicitly:

```python
bars = fd.get("AAPL", source="eodhd", quality="strict")
```

For future EODHD downloads, strict adjustment validation is a separate option:

```python
db = fd.open(connector_options={"eodhd": {"adjustment_policy": "strict"}})
db.download("AAPL", source="eodhd")  # fetches adjusted and raw lanes
bars = db.get("AAPL", source="eodhd", quality="strict")
```

The connector option affects newly downloaded rows only. It does not rewrite
existing parquets; `quality="strict"` applies only the reviewed exception catalog.

## CoinMarketCap market-cap sidecar

This optional reference-data sync is explicit and independent of normal
FlexData reads and OHLCV syncs. Put the credential only in the process
environment. On the first local sync, import the existing CMC-enriched history
explicitly:

```bash
export CMC_API_KEY="..."
python -m photondata sync-crypto-market-cap \
  --exchange binanceusdm \
  --quote USDT \
  --seed-from /path/to/binance_futures_daily_cmc4.csv
```

The seed is read only when the sidecar does not yet exist. Only Sunday rows
through the last genuine observation on 2025-09-28 are retained. The first
entitled CMC snapshot is followed by CMC's active/inactive numeric ID map so
historical and renamed assets can be resolved over their actual observation
ranges. Unresolved or colliding seed symbols are omitted. Subsequent runs need
no seed option; they fetch only missing completed Sundays and atomically
maintain the file:

```bash
python -m photondata sync-crypto-market-cap \
  --exchange binanceusdm \
  --quote USDT
```

```text
<FLEXDATA_PATH>/reference/coinmarketcap/binance_usdm_market_cap.parquet
```

The API key is never written or logged. A failed request, validation, or write
leaves the prior sidecar untouched. Mapping is exact; multiplier contracts use
the reviewed package CSV, while unresolved or ambiguous contracts remain
missing.

## Remote archive operations

Archive commands are explicit and isolated from normal FlexData behavior. They
use immutable, content-addressed objects: upload never deletes remote data, and
local data is retained unless `evict --confirm` is run separately.

### One-time enrollment

1. Install `rclone`.
2. Copy the limited GCS service-account JSON to
   `<installed-photondata-package>/archive-service-account.local.json`.
3. On Linux run `chmod 600 archive-service-account.local.json`.
4. Set `gcs_archive.bucket` to your own bucket in your local configuration.
5. Verify the installation:

```bash
photondata archive list
photondata archive doctor --write-test
```

No `gcloud login`, application-default credentials, environment variables, or
rclone remote are required. Removing the credential disables archive commands
but does not affect ordinary FlexData reads or synchronization.

### Archive and restore a named slice

```bash
photondata archive push databento-equities-1m --dry-run
photondata archive push databento-equities-1m
photondata archive status databento-equities-1m

# Later, on this or another enrolled server:
photondata archive restore databento-equities-1m
photondata archive restore databento-equities-1m --sync
```

`--sync` first completes and verifies the restore, then invokes the existing
FlexData update path for the restored symbols. A provider synchronization
failure does not undo a successful restore.

### Archive the complete local store

```bash
photondata archive push all --dry-run
photondata archive push all
photondata archive status all --json
```

The `all` dataset excludes lock files, temporary files, archive work
directories, and Syncthing marker/version directories. Restoring `all` is
intended for an empty data root; by default it refuses to replace a different
existing file.

The push stages a stable snapshot before upload. If the data-root parent is
writable, the default work directory sits beside it and uses hardlinks. If the
data mount is read-only, choose a writable workspace explicitly:

```bash
photondata archive push all \
  --work-root /path/with/at-least-the-previewed-free-space
```

A work root on another filesystem temporarily needs up to the dry-run byte
count; it is removed after success or failure. This staging never modifies the
source store.

### Local eviction and recovery

```bash
# Preview only:
photondata archive evict databento-equities-1m

# Run only in a maintenance window after status is verified:
photondata archive evict databento-equities-1m --confirm
```

Full-store eviction is deliberately unsupported. The confirmed bars eviction
performs a fresh remote checksum check, journals the operation, stages local
files on the same filesystem, and prunes only matching state entries. If an
interrupted operation is reported:

```bash
photondata archive doctor
photondata archive recover <operation-id>
```

Do not run eviction while another process is reading or updating the same
source. Existing provider readers do not participate in the archive lock.

### Credential rotation and revocation

Create a new limited service-account key, replace the package-local file
atomically, set mode `0600`, and rerun `archive doctor --write-test`. Revoke the
old key in Google Cloud only after all servers have been updated. The intended
bucket roles are `Storage Object Creator` plus `Storage Object Viewer`; the
credential must not receive bucket administration or object deletion roles.
