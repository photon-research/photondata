"""Crypto-specific constants and helpers for flexdata."""
from datetime import date, datetime, timedelta, timezone

CRYPTO_SOURCE = "binance/crypto"
CRYPTO_SPOT_SOURCE = "binance-spot/crypto"
DEFAULT_CRYPTO_START = "2020-01-01"
FUNDING_TIMEFRAME = "funding"
CRYPTO_TIMEFRAMES = frozenset({
    "1m", "3m", "5m", "15m", "30m",
    "1h", "2h", "4h", "6h", "8h", "12h",
    "1d", "3d", "1w", "1mo",
})
_BATCH_ROWS = 500_000  # flush to parquet every ~12 months of 1m data


def yesterday_utc() -> date:
    return datetime.now(timezone.utc).date() - timedelta(days=1)


# ── timeframe → duration mapping ─────────────────────────────────────

_TF_DURATION = {
    "1m": timedelta(minutes=1), "3m": timedelta(minutes=3),
    "5m": timedelta(minutes=5), "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30), "1h": timedelta(hours=1),
    "2h": timedelta(hours=2), "4h": timedelta(hours=4),
    "6h": timedelta(hours=6), "8h": timedelta(hours=8),
    "12h": timedelta(hours=12), "1d": timedelta(days=1),
    "3d": timedelta(days=3), "1w": timedelta(weeks=1),
    "1mo": timedelta(days=30),
    "funding": timedelta(hours=8),
}


def tf_duration(tf: str) -> timedelta:
    return _TF_DURATION.get(tf, timedelta(days=1))


# ── CCXT helpers ─────────────────────────────────────────────────────

_TF_TO_CCXT = {"1mo": "1M"}


def to_ccxt_timeframe(tf: str) -> str:
    return _TF_TO_CCXT.get(tf, tf)


def to_ccxt_symbol(sym: str, quote: str = "USDT") -> str:
    """BTCUSDT → BTC/USDT:USDT (perpetual)."""
    return f"{sym.removesuffix(quote)}/{quote}:{quote}"


def to_ccxt_spot_symbol(sym: str, quote: str = "USDT") -> str:
    """BTCUSDT → BTC/USDT (spot)."""
    return f"{sym.removesuffix(quote)}/{quote}"
