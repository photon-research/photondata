"""photondata — local-first market timeseries database.

Usage (yfinance-like convenience):
    import photondata as fd
    fd.download("AAPL")
    df = fd.get("AAPL", start="2020-01-01")
    fd.info()

Or explicit instance:
    db = fd.FlexData("~/my_data")
    db.download(["AAPL", "MSFT"], timeframe="5m")
"""
__version__ = "0.1.2"

from typing import Optional
from photondata.core import FlexData, StaleDataError as StaleDataError, SyncUnavailable as SyncUnavailable

_default: Optional[FlexData] = None


def _db() -> FlexData:
    global _default
    if _default is None:
        _default = FlexData()
    return _default


def open(path=None, **kw) -> FlexData:
    """Create an explicit FlexData instance for a custom path."""
    return FlexData(path, **kw)


def get(symbols=None, **kw):
    """Get local data using the range contract in docs/reference.md#timestamp-conventions."""
    return _db().get(symbols, **kw)


def audit_quality(symbols=None, **kw):
    """Audit locally stored daily bars without downloading or modifying data."""
    return _db().audit_quality(symbols, **kw)


def download(symbols, **kw):
    """Download data using the range contract in docs/reference.md#timestamp-conventions."""
    return _db().download(symbols, **kw)


def download_all(**kw):
    """Download all available symbols from source."""
    return _db().download_all(**kw)


def update(symbols=None, **kw):
    """Update existing local data with latest from source."""
    return _db().update(symbols, **kw)


def refresh_adjusted(sources=None, **kw):
    """Re-download adjusted daily data to reflect overnight corporate actions."""
    return _db().refresh_adjusted(sources, **kw)


def check_adjusted(symbols, **kw):
    """Compare the stored ex-date steps of the last sessions with Yahoo (read-only)."""
    return _db().check_adjusted(symbols, **kw)


def info(symbol=None, **kw):
    """Show summary of local database contents."""
    return _db().info(symbol, **kw)


def symbols(**kw):
    """List symbols available locally."""
    return _db().symbols(**kw)


def universe(**kw):
    """Select a dynamic universe by rolling ranking."""
    return _db().universe(**kw)


def top_symbols_by_volume(**kw):
    """Pick top symbols by rolling average daily volume."""
    return _db().top_symbols_by_volume(**kw)


def index_constituent_events(index: str, **kw):
    """Return interval-style index membership events."""
    return _db().index_constituent_events(index, **kw)


def index_members(index: str, **kw):
    """Return index members as-of a date."""
    return _db().index_members(index, **kw)


def index_symbols(index: str, **kw):
    """Return all symbols overlapping a date range."""
    return _db().index_symbols(index, **kw)


def index_membership(index: str, **kw):
    """Return MultiIndex (date,symbol) membership pairs."""
    return _db().index_membership(index, **kw)


def enhanced_daily(symbols=None, **kw):
    """Build enhanced daily candles with intraday price snapshots."""
    return _db().enhanced_daily(symbols, **kw)


def sql(query, **kw):
    """Run raw SQL on parquet store via DuckDB."""
    return _db().sql(query, **kw)


def size(**kw):
    """Show disk usage of local database."""
    return _db().size(**kw)


def rebuild_state(**kw):
    """Rebuild state.json from parquet metadata."""
    return _db().rebuild_state(**kw)


def migrate_intraday_equities_to_utc(**kw):
    """Convert legacy equities intraday timestamps (ET tz-naive → UTC tz-naive)."""
    return _db().migrate_intraday_equities_to_utc(**kw)


def build_volume_profile(symbols=None, **kw):
    """Build intraday volume curve from stored bars (for EOD volume estimation)."""
    return _db().build_volume_profile(symbols, **kw)


def clear(symbols=None, **kw):
    """Clear data from local database."""
    return _db().clear(symbols, **kw)


# ── Ticker stitching convenience functions ────────────────────────────

def download_aliases(symbols=None, **kw):
    """Download historical alias tickers needed for rename stitching."""
    return _db().download_aliases(symbols, **kw)


def stitch_renames(symbols=None, **kw):
    """Physically merge alias data into canonical parquets per rename map."""
    return _db().stitch_renames(symbols, **kw)


def discover_renames(symbols, **kw):
    """Discover ticker renames via Polygon API and update rename map."""
    return _db().discover_renames(symbols, **kw)


def detect_reuse(symbols=None, **kw):
    """Detect ticker reuse via Polygon point-in-time reference data."""
    return _db().detect_reuse(symbols, **kw)


def sync_ticker_changes(source="alpaca", **kw):
    """Refresh provider-derived ticker renames (runs inside daily refresh_adjusted)."""
    return _db().sync_ticker_changes(source, **kw)


# ── Futures convenience functions ─────────────────────────────────────

def download_futures(products, **kw):
    """Download raw 1m futures data from Databento + rebuild derived."""
    return _db().download_futures(products, **kw)


def update_futures(products=None, **kw):
    """Append new 1m bars + full rebuild derived for futures."""
    return _db().update_futures(products, **kw)


def rebuild_futures(products, **kw):
    """Rebuild derived data (daily raw + rolls + adjusted) from raw 1m."""
    return _db().rebuild_futures(products, **kw)


def futures_rolls(product, **kw):
    """Return persisted roll schedule for a futures product."""
    return _db().futures_rolls(product, **kw)


def sync_futures_contract(contract, start, end):
    """Download one listed futures contract's 1m bars (e.g. MNQH7) into its own file."""
    return _db().sync_futures_contract(contract, start, end)


def read_futures_contract(contract, start=None, end=None):
    """Read one listed futures contract's stored 1m bars."""
    return _db().read_futures_contract(contract, start, end)


def resolve_futures_contracts(products=None, **kw):
    """Resolve instrument_id -> contract ticker for existing futures data."""
    return _db().resolve_futures_contracts(products, **kw)


# ── Crypto convenience functions ──────────────────────────────────────

def download_crypto(symbols, **kw):
    """Download crypto klines from Binance Vision (USDT-M perps)."""
    return _db().download_crypto(symbols, **kw)


def update_crypto(symbols=None, **kw):
    """Incrementally update existing crypto data from Binance Vision."""
    return _db().update_crypto(symbols, **kw)


def crypto_symbols(**kw):
    """List available crypto symbols from Binance Vision S3."""
    return _db().crypto_symbols(**kw)


def update_dataset(name, **kw):
    """Update one catalog dataset from Binance Vision."""
    return _db().update_dataset(name, **kw)


def update_datasets(**kw):
    """Update every catalog dataset."""
    return _db().update_datasets(**kw)


def get_dataset(name, **kw):
    """Read a catalog dataset as a long frame."""
    return _db().get_dataset(name, **kw)


def download_crypto_funding(symbols, **kw):
    """Download historical funding rates for USDT-M perps via CCXT."""
    return _db().download_crypto_funding(symbols, **kw)


def crypto_funding(symbols, **kw):
    """Read stored funding rate data."""
    return _db().crypto_funding(symbols, **kw)


def download_fundamentals(symbols=None, **kw):
    """Fetch + parse + store fundamentals for a symbol set / index universe."""
    return _db().download_fundamentals(symbols, **kw)


def download_shortstock(**kw):
    """Archive one complete IBKR US short-stock availability snapshot."""
    return _db().download_shortstock(**kw)


def shortstock(**kw):
    """Read local IBKR availability as-of a file timestamp (status in attrs)."""
    return _db().shortstock(**kw)


def download_fee_rate_history(**kw):
    """Store daily IBKR borrow-fee history per USD conid from a TWS session."""
    return _db().download_fee_rate_history(**kw)


def fee_rate(symbols, **kw):
    """Daily borrow fee, percent per year, for backtests (local only)."""
    return _db().fee_rate(symbols, **kw)


def ibkr_bars(symbol, **kw):
    """Fetch IBKR bars on demand without storing them."""
    return _db().ibkr_bars(symbol, **kw)


def update_earnings(symbols=None, **kw):
    """Store Yahoo earnings dates for the due symbols (default: S&P 500 members)."""
    return _db().update_earnings(symbols, **kw)


def earnings(symbols=None, **kw):
    """Stored earnings dates, one row per announcement (local only)."""
    return _db().earnings(symbols, **kw)


def update_fundamentals(symbols=None, **kw):
    """Refresh stale/changed fundamentals (earnings-calendar + age sweep)."""
    return _db().update_fundamentals(symbols, **kw)


def fundamentals(symbols=None, **kw):
    """Daily stacked PIT panel of fundamental fields/ratios."""
    return _db().fundamentals(symbols, **kw)


def fundamental_profile(symbols=None, **kw):
    """Current-only reference (sector, industry, is_delisted, …)."""
    return _db().fundamental_profile(symbols, **kw)


def fundamental_fields(**kw):
    """Discovery table of every canonical field and registered ratio."""
    return _db().fundamental_fields(**kw)


def earnings_events(symbols=None, **kw):
    """Earnings report dates with before-open / after-close timing (cached, no network)."""
    return _db().earnings_events(symbols, **kw)


def clear_fundamentals(symbols=None, **kw):
    """Delete cached fundamentals data (raw/statements/splits/profile + state)."""
    return _db().clear_fundamentals(symbols, **kw)
