"""Shared Binance ban file: Clients obey and record one host-wide ban."""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import ccxt
import pytest

from photondata.connectors import binance_ban
from photondata.connectors.ccxt_connector import CCXTConnector


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXBT4_CACHE_ROOT", str(tmp_path))
    return tmp_path


def _connector(exchange_id="binance"):
    conn = CCXTConnector.__new__(CCXTConnector)
    conn._ccxt = ccxt
    conn._binance = exchange_id.startswith("binance")
    conn._exchange = MagicMock()
    conn._exchange.last_response_headers = {}
    conn._markets_loaded = False
    return conn


def _ms(dt):
    return int(dt.timestamp() * 1000)


def test_ban_file_uses_legacy_default_cache_path(cache_root, monkeypatch):
    assert binance_ban.ban_file() == cache_root / "binance_rate_limited_until.txt"
    monkeypatch.delenv("FLEXBT4_CACHE_ROOT")
    assert str(binance_ban.ban_file()).endswith(".local/share/flexbt4/cache/binance_rate_limited_until.txt")


def test_a_separate_ban_root_keeps_one_host_wide_ban_when_the_cache_root_differs(cache_root, monkeypatch, tmp_path):
    # Clients with separate caches can share the host's ban file.
    monkeypatch.setenv("FLEXBT4_BINANCE_BAN_ROOT", str(tmp_path / "live"))
    assert binance_ban.ban_file() == tmp_path / "live" / "binance_rate_limited_until.txt"


def test_active_ban_sends_no_request(cache_root):
    until = datetime.now(timezone.utc) + timedelta(minutes=30)
    (cache_root / "binance_rate_limited_until.txt").write_text(until.isoformat() + "\n")
    conn = _connector()
    with pytest.raises(ccxt.DDoSProtection) as raised:
        conn.fetch_ohlcv("BTC/USDT:USDT", "1d", 0)
    assert f"binance 418 banned until {_ms(until)}" in str(raised.value)
    assert "request not sent" in str(raised.value)
    conn._exchange.load_markets.assert_not_called()
    conn._exchange.fetch_ohlcv.assert_not_called()


def test_expired_ban_lets_requests_through(cache_root):
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    (cache_root / "binance_rate_limited_until.txt").write_text(past.isoformat() + "\n")
    conn = _connector()
    conn._exchange.fetch_ohlcv.return_value = []
    assert conn.fetch_ohlcv("BTC/USDT:USDT", "1d", 0).empty
    conn._exchange.fetch_ohlcv.assert_called_once()


def test_418_body_records_that_time(cache_root, caplog):
    until = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=2)
    body = '{"code":-1003,"msg":"Way too much request weight used; IP banned until %d."}' % _ms(until)
    error = ccxt.DDoSProtection(f"binance 418 I'm a teapot {body}")
    conn = _connector()
    conn._markets_loaded = True
    conn._exchange.fetch_ohlcv.side_effect = error
    with pytest.raises(ccxt.DDoSProtection) as raised:
        conn.fetch_ohlcv("BTC/USDT:USDT", "1d", 0)
    assert raised.value is error
    conn._exchange.fetch_ohlcv.assert_called_once()  # no retry
    assert binance_ban.banned_until() == until
    assert "binance_request_denied" in caplog.text
    # The next call is refused without touching the wire.
    with pytest.raises(ccxt.DDoSProtection, match="request not sent"):
        conn.fetch_ohlcv("BTC/USDT:USDT", "1d", 0)
    conn._exchange.fetch_ohlcv.assert_called_once()


def test_load_markets_denial_records_retry_after(cache_root):
    conn = _connector()
    conn._exchange.load_markets.side_effect = ccxt.RateLimitExceeded("binance 429 Too Many Requests")
    conn._exchange.last_response_headers = {"Retry-After": "120"}
    before = datetime.now(timezone.utc)
    with pytest.raises(ccxt.RateLimitExceeded):
        conn.available_symbols()
    recorded = binance_ban.banned_until()
    assert before + timedelta(seconds=119) <= recorded <= datetime.now(timezone.utc) + timedelta(seconds=121)


def test_unknown_expiry_defaults_to_one_hour():
    now = datetime(2026, 11, 7, tzinfo=timezone.utc)
    assert binance_ban.ban_expiry(ccxt.DDoSProtection("binance 418"), None, now=now) == now + timedelta(hours=1)


def test_earlier_ban_never_overwrites_later():
    later = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=3)
    binance_ban.record_ban(later)
    binance_ban.record_ban(later - timedelta(hours=2))
    assert binance_ban.banned_until() == later
    even_later = later + timedelta(hours=1)
    binance_ban.record_ban(even_later)
    assert binance_ban.banned_until() == even_later


def test_non_binance_exchange_untouched(cache_root):
    until = datetime.now(timezone.utc) + timedelta(minutes=30)
    (cache_root / "binance_rate_limited_until.txt").write_text(until.isoformat() + "\n")
    conn = _connector("bybit")
    conn._exchange.fetch_ohlcv.return_value = []
    assert conn.fetch_ohlcv("BTC/USDT:USDT", "1d", 0).empty
    conn._exchange.fetch_ohlcv.assert_called_once()
    conn._exchange.fetch_ohlcv.side_effect = ccxt.DDoSProtection("bybit 403 banned until 9999999999999")
    with pytest.raises(ccxt.DDoSProtection):
        conn.fetch_ohlcv("BTC/USDT:USDT", "1d", 0)
    assert binance_ban.banned_until() == until
