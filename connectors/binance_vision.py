"""Binance Vision connector — download historical crypto klines from data.binance.vision."""
import io
import logging
import re
import time as _time
import zipfile
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from typing import Iterator, Optional
from urllib.parse import quote as _urlquote
from xml.etree import ElementTree as ET
import pandas as pd

from photondata.connectors import binance_ban

log = logging.getLogger("flexdata")

_BASE_URL = "https://data.binance.vision/data"
_S3_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
_S3_NS = "http://s3.amazonaws.com/doc/2006-03-01/"
_FAPI_EXCHANGE_INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"
_UM_INFO_TTL_S = 6 * 3600
_UM_INFO_CACHE: Optional[tuple] = None  # (monotonic time, exchangeInfo json)
_TIMEOUT = 60
_CSV_NAMES = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
_DROP_COLS = {"close_time", "ignore"}
_NUMERIC_COLS = ["open", "high", "low", "close", "volume",
                 "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]


def _failure_frame(symbol: str, exc: Exception) -> pd.DataFrame:
    frame = pd.DataFrame()
    frame.attrs["_flexdata_failed_symbols"] = {
        symbol.upper(): f"{type(exc).__name__}: {exc}"
    }
    return frame


def _yesterday_utc() -> date:
    return datetime.now(timezone.utc).date() - timedelta(days=1)


def delisted_from_exchange_info(info: dict, now=None) -> dict[str, pd.Timestamp]:
    """Map each USD-M contract that stopped trading to its deliveryDate (UTC, tz-naive).

    Binance Vision keeps publishing flat zero-volume klines for a delisted (SETTLING) perpetual
    long after its delivery, so the delivery time is the only reliable end of its history.
    Live perpetuals carry a far-future deliveryDate (2100) and status TRADING; they are skipped.
    """
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    if now.tzinfo is not None:
        now = now.tz_convert("UTC").tz_localize(None)
    out: dict[str, pd.Timestamp] = {}
    for entry in info.get("symbols", []):
        delivery = entry.get("deliveryDate")
        if entry.get("status") == "TRADING" or not delivery:
            continue
        ts = pd.Timestamp(int(delivery), unit="ms")
        if ts <= now:
            out[str(entry["symbol"]).upper()] = ts
    return out


def delisting_padding(frame: pd.DataFrame, delivery) -> pd.Series:
    """Rows Binance Vision pads a delisted perp with: flat zero-volume bars at or after delivery.

    The few real trades in the minutes after deliveryDate (settlement) are kept.
    """
    flat = ((frame["volume"] == 0) & (frame["high"] == frame["low"])
            & (frame["open"] == frame["high"]) & (frame["close"] == frame["high"]))
    return (frame["time"] >= pd.Timestamp(delivery)) & flat


# ── HTTP helpers ─────────────────────────────────────────────────────

def _needs_retry(status: int) -> bool:
    return status == 429 or status >= 500


class BinanceVisionConnector:
    """Download klines from Binance Vision S3 (free, no API key, includes delisted)."""

    def __init__(self):
        try:
            import requests as _requests
            self._session = _requests.Session()
            self._requests = _requests
        except ImportError:
            self._session = None
            self._requests = None
        self._range_cache: dict[tuple, Optional[tuple[str, str]]] = {}
        self._range_failures: dict[tuple, Exception] = {}
        self._min_interval = 0.0  # seconds between requests; the dataset fetcher sets a pace, klines keep none
        self._last_request = 0.0

    # ── low-level HTTP ───────────────────────────────────────────────

    def _get(self, url: str, retries: int = 3) -> bytes:
        """GET with exponential backoff. Returns bytes. Raises on non-retryable failure."""
        if self._min_interval:
            wait = self._last_request + self._min_interval - _time.monotonic()
            if wait > 0:
                _time.sleep(wait)
            self._last_request = _time.monotonic()
        if self._session is None:
            return self._get_urllib(url, retries)
        last_err = None
        for attempt in range(max(1, retries)):
            try:
                resp = self._session.get(url, timeout=_TIMEOUT)
                if resp.status_code == 404:
                    raise FileNotFoundError(url)
                if _needs_retry(resp.status_code):
                    raise ConnectionError(f"HTTP {resp.status_code} for {url}")
                resp.raise_for_status()
                return resp.content
            except FileNotFoundError:
                raise
            except Exception as e:
                last_err = e
                if attempt >= retries - 1:
                    raise
                sleep = min(32, 2 ** attempt)
                log.debug("Retry %d/%d for %s: %s (sleep %.0fs)", attempt + 1, retries, url, e, sleep)
                _time.sleep(sleep)
        raise last_err  # pragma: no cover

    def _get_urllib(self, url: str, retries: int = 3) -> bytes:
        """Fallback using stdlib urllib (no requests)."""
        import urllib.request
        import urllib.error
        last_err = None
        for attempt in range(max(1, retries)):
            try:
                with urllib.request.urlopen(url, timeout=_TIMEOUT) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise FileNotFoundError(url)
                last_err = e
                if attempt >= retries - 1:
                    raise
                _time.sleep(min(32, 2 ** attempt))
            except Exception as e:
                last_err = e
                if attempt >= retries - 1:
                    raise
                _time.sleep(min(32, 2 ** attempt))
        raise last_err  # pragma: no cover

    # ── URL building ─────────────────────────────────────────────────

    @staticmethod
    def _url_prefix(market_type: str = "um") -> str:
        if market_type in ("um", "futures"):
            return "futures/um"
        return "spot"

    def _kline_url(self, symbol: str, interval: str, label: str,
                   freq: str, market_type: str = "um") -> str:
        pfx = self._url_prefix(market_type)
        return f"{_BASE_URL}/{pfx}/{freq}/klines/{symbol}/{interval}/{symbol}-{interval}-{label}.zip"

    # ── CSV / zip parsing ────────────────────────────────────────────

    @staticmethod
    def _parse_zip(content: bytes) -> pd.DataFrame:
        """Parse a BV zip (single CSV inside) into a normalized DataFrame."""
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                first_line = f.readline().decode("utf-8", errors="replace").strip()
                f.seek(0)
                has_header = "open_time" in first_line.lower() or "timestamp" in first_line.lower()
                if has_header:
                    df = pd.read_csv(f)
                    df.columns = [c.strip().lower() for c in df.columns]
                    renames = {"open_time": "time", "timestamp": "time", "count": "trades"}
                    df = df.rename(columns={k: v for k, v in renames.items() if k in df.columns})
                else:
                    df = pd.read_csv(f, header=None, names=_CSV_NAMES)
                    df = df.rename(columns={"open_time": "time"})
        # Drop unwanted cols
        df = df.drop(columns=[c for c in _DROP_COLS if c in df.columns], errors="ignore")
        if df.empty:
            return df
        # Coerce types
        time_values = pd.to_numeric(df["time"], errors="coerce")
        time_unit = "ms"
        non_null_times = time_values.dropna()
        if not non_null_times.empty and non_null_times.abs().median() > 100_000_000_000_000:
            time_unit = "us"
        if not non_null_times.empty and non_null_times.abs().median() < 100_000_000_000:
            time_unit = "s"
        df["time"] = (
            pd.to_datetime(time_values, unit=time_unit, utc=True)
            .dt.tz_convert(None)
            .astype("datetime64[ns]")
        )
        for col in _NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "trades" in df.columns:
            df["trades"] = pd.to_numeric(df["trades"], errors="coerce").astype("Int64")
        return df

    @staticmethod
    def _validate_chunk(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
        """Drop invalid rows: zero/negative OHLC, high<low, dups."""
        if df.empty:
            return df
        n0 = len(df)
        mask_price = (df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)
        mask_hl = df["high"] >= df["low"]
        mask_vol = df["volume"] >= 0
        df = df[mask_price & mask_hl & mask_vol]
        df = df.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)
        dropped = n0 - len(df)
        if dropped:
            log.warning("Dropped %d invalid rows in %s", dropped, label)
        return df

    # ── S3 listing ───────────────────────────────────────────────────

    def _s3_list(self, prefix: str, delimiter: str = "", retries: int = 3,
                 start_after: str = "") -> list[str]:
        """List S3 keys under a prefix (after ``start_after`` when given). Handles pagination and XML namespace."""
        keys: list[str] = []
        prefixes: list[str] = []
        continuation = ""
        while True:
            url = f"{_S3_URL}?list-type=2&prefix={prefix}"
            if delimiter:
                url += f"&delimiter={delimiter}"
            if start_after:
                url += f"&start-after={_urlquote(start_after, safe='')}"
            if continuation:
                url += f"&continuation-token={_urlquote(continuation, safe='')}"
            data = self._get(url, retries=retries)
            root = ET.fromstring(data)
            # Try with and without namespace
            for ns_prefix in [f"{{{_S3_NS}}}", ""]:
                for key_el in root.iter(f"{ns_prefix}Key"):
                    keys.append(key_el.text)
                for cp in root.iter(f"{ns_prefix}Prefix"):
                    prefixes.append(cp.text)
                trunc_el = root.find(f"{ns_prefix}IsTruncated")
                if trunc_el is not None:
                    break
            # Check pagination
            is_truncated = False
            for ns_prefix in [f"{{{_S3_NS}}}", ""]:
                trunc_el = root.find(f"{ns_prefix}IsTruncated")
                if trunc_el is not None and trunc_el.text and trunc_el.text.lower() == "true":
                    is_truncated = True
                    token_el = root.find(f"{ns_prefix}NextContinuationToken")
                    if token_el is not None and token_el.text:
                        continuation = token_el.text
                    break
            if not is_truncated:
                break
        return keys if keys else prefixes

    # ── delistings (exchangeInfo) ────────────────────────────────────

    def _fetch_um_exchange_info(self, fresh: bool = False) -> dict:
        """One public fapi exchangeInfo call (weight 1), obeying the host-wide Binance ban file.
        Kept for 6 h per process: delistings change rarely and auto-sync must not add a call per get().
        ``fresh`` skips the cached copy (the specs snapshot must be a new response)."""
        global _UM_INFO_CACHE
        if not fresh and _UM_INFO_CACHE is not None and _time.monotonic() - _UM_INFO_CACHE[0] < _UM_INFO_TTL_S:
            return _UM_INFO_CACHE[1]
        until = binance_ban.banned_until()
        if until is not None:
            raise ConnectionError(f"binance banned until {until.isoformat()} (shared ban file); request not sent")
        if self._session is None:
            raise ImportError("requests is required for the exchangeInfo call")
        resp = self._session.get(_FAPI_EXCHANGE_INFO, timeout=_TIMEOUT)
        if resp.status_code in (418, 429):
            until = binance_ban.ban_expiry(resp.text, resp.headers)
            binance_ban.record_ban(until)
            raise ConnectionError(f"binance HTTP {resp.status_code}; recorded host-wide ban until {until.isoformat()}")
        resp.raise_for_status()
        _UM_INFO_CACHE = (_time.monotonic(), resp.json())
        return _UM_INFO_CACHE[1]

    def delisted_um_contracts(self, now=None) -> dict[str, pd.Timestamp]:
        """{symbol: deliveryDate} for USD-M contracts that no longer trade."""
        return delisted_from_exchange_info(self._fetch_um_exchange_info(), now)

    def list_symbols(self, market_type: str = "um") -> list[str]:
        """List all available symbols from Binance Vision S3 (includes delisted)."""
        pfx = self._url_prefix(market_type)
        prefix = f"data/{pfx}/monthly/klines/"
        items = self._s3_list(prefix, delimiter="/")
        symbols = []
        for item in items:
            parts = item.rstrip("/").split("/")
            if len(parts) > 0:
                sym = parts[-1]
                if sym and sym[0].isalnum():
                    symbols.append(sym)
        return sorted(set(symbols))

    def _get_available_range(self, symbol: str, interval: str,
                             market_type: str = "um") -> Optional[tuple[str, str]]:
        """Return (first_month, last_month) as YYYY-MM strings, or None."""
        cache_key = (symbol, interval, market_type)
        if cache_key in self._range_cache:
            return self._range_cache[cache_key]
        pfx = self._url_prefix(market_type)
        prefix = f"data/{pfx}/monthly/klines/{symbol}/{interval}/"
        try:
            keys = self._s3_list(prefix)
        except Exception as e:
            log.warning("S3 listing failed for %s/%s: %s", symbol, interval, e)
            self._range_failures[cache_key] = e
            self._range_cache[cache_key] = None
            return None
        pat = re.compile(rf"{re.escape(symbol)}-{re.escape(interval)}-(\d{{4}}-\d{{2}})\.zip")
        months = sorted({m.group(1) for k in keys for m in [pat.search(k)] if m})
        result = (months[0], months[-1]) if months else None
        self._range_cache[cache_key] = result
        return result

    # ── date range splitting ─────────────────────────────────────────

    @staticmethod
    def _split_months_days(start: date, end: date) -> tuple[list[str], list[str]]:
        """Split a date range into complete-month labels and individual-day labels.
        'Complete' means the month's last day is strictly in the past (< today UTC).
        """
        today = datetime.now(timezone.utc).date()
        months: list[str] = []
        days: list[str] = []
        cur = start.replace(day=1)
        while cur <= end:
            last_day = date(cur.year, cur.month, monthrange(cur.year, cur.month)[1])
            if last_day < today:
                months.append(cur.strftime("%Y-%m"))
            else:
                day = max(cur, start)
                day_end = min(last_day, end, today - timedelta(days=1))
                while day <= day_end:
                    days.append(day.strftime("%Y-%m-%d"))
                    day += timedelta(days=1)
            # next month
            if cur.month == 12:
                cur = date(cur.year + 1, 1, 1)
            else:
                cur = date(cur.year, cur.month + 1, 1)
        return months, days

    # ── main download API ────────────────────────────────────────────

    def download_klines_chunked(
        self, symbol: str, timeframe: str, start: str, end: str,
        market_type: str = "um", retries: int = 3,
        delivery: Optional[pd.Timestamp] = None,
    ) -> Iterator[tuple[str, Optional[pd.DataFrame]]]:
        """Yield (label, DataFrame) for each monthly/daily zip.

        Caller accumulates and batch-upserts. Handles 404 gracefully.
        Monthly 404 → falls back to daily zips for that month.
        delivery: the contract's deliveryDate (UTC, tz-naive) when it was delisted. Nothing after
        its UTC day is requested, and the flat zero-volume bars Binance Vision pads delisted perps
        with are dropped (see delisting_padding).
        """
        symbol = symbol.upper()
        end_date = min(pd.Timestamp(end).date(), _yesterday_utc()) if end else _yesterday_utc()
        if delivery is not None:
            delivery = pd.Timestamp(delivery)
            end_date = min(end_date, delivery.date())
        start_date = pd.Timestamp(start).date()
        # Constrain to available range
        avail = self._get_available_range(symbol, timeframe, market_type)
        if avail is None:
            failure = self._range_failures.get((symbol, timeframe, market_type))
            if failure is not None:
                yield f"{symbol} {timeframe} listing", _failure_frame(symbol, failure)
                return
            log.info("No BV data found for %s/%s — skipping", symbol, timeframe)
            return
        avail_start = date(int(avail[0][:4]), int(avail[0][5:7]), 1)
        avail_end_ym = avail[1]
        avail_end = date(int(avail_end_ym[:4]), int(avail_end_ym[5:7]),
                         monthrange(int(avail_end_ym[:4]), int(avail_end_ym[5:7]))[1])
        start_date = max(start_date, avail_start)
        # Allow up to 62 days beyond last monthly zip for daily data in current month
        buffer_end = avail_end + timedelta(days=62)
        end_date = min(end_date, _yesterday_utc(), buffer_end)
        if start_date > end_date:
            return
        months, days = self._split_months_days(start_date, end_date)
        missing_days = []

        def checked_chunk(label, frame):
            if delivery is not None and not frame.empty:  # failure frames are empty, keep their attrs
                frame = frame[~delisting_padding(frame, delivery)].reset_index(drop=True)
            if not frame.empty:
                last_day = pd.to_datetime(frame["time"]).max().date()
                for missing_day, missing_label in missing_days[:]:
                    if pd.Timestamp(missing_day).date() < last_day:
                        error = FileNotFoundError(f"Binance Vision daily archive missing: {missing_day}")
                        log.warning("%s", error)
                        yield missing_label, _failure_frame(symbol, error)
                        missing_days.remove((missing_day, missing_label))
            yield label, frame

        def daily_chunks(day_label):
            for label, frame in self._download_daily(symbol, timeframe, day_label, market_type, retries):
                if frame is None:
                    missing_days.append((day_label, label))
                else:
                    yield from checked_chunk(label, frame)
        # Download monthly zips
        for month_label in months:
            url = self._kline_url(symbol, timeframe, month_label, "monthly", market_type)
            label = f"{symbol} {timeframe} {month_label}"
            try:
                raw = self._get(url, retries=retries)
                df = self._parse_zip(raw)
                df = self._validate_chunk(df, label)
                if not df.empty:
                    yield from checked_chunk(label, df)
            except FileNotFoundError:
                log.debug("Monthly 404 for %s — falling back to daily", label)
                yr, mo = int(month_label[:4]), int(month_label[5:7])
                last = monthrange(yr, mo)[1]
                for d in range(1, last + 1):
                    day_date = date(yr, mo, d)
                    if day_date < start_date or day_date > end_date:
                        continue
                    day_label = day_date.strftime("%Y-%m-%d")
                    yield from daily_chunks(day_label)
            except Exception as e:
                log.warning("Failed to download %s: %s", label, e)
                yield label, _failure_frame(symbol, e)
        # Download daily zips
        for day_label in days:
            yield from daily_chunks(day_label)

    def _download_daily(self, symbol: str, timeframe: str, day_label: str,
                        market_type: str, retries: int) -> Iterator[tuple[str, Optional[pd.DataFrame]]]:
        url = self._kline_url(symbol, timeframe, day_label, "daily", market_type)
        label = f"{symbol} {timeframe} {day_label}"
        try:
            raw = self._get(url, retries=retries)
            df = self._parse_zip(raw)
            df = self._validate_chunk(df, label)
            if not df.empty:
                yield label, df
        except FileNotFoundError:
            log.debug("Daily 404 for %s — skipping", label)
            yield label, None
        except Exception as e:
            log.warning("Failed to download %s: %s", label, e)
            yield label, _failure_frame(symbol, e)

    def download_klines(self, symbol: str, timeframe: str, start: str, end: str,
                        market_type: str = "um", retries: int = 3) -> pd.DataFrame:
        """Download all klines for a range → single DataFrame (convenience for small ranges)."""
        chunks = [df for _, df in self.download_klines_chunked(symbol, timeframe, start, end,
                                                                market_type, retries) if df is not None]
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks).drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)

    # ── catalog datasets (markPriceKlines, premiumIndexKlines, metrics, fundingRate) ──
    # Files: <freq>/<bv_type>/<SYM>/[<interval>/]<SYM>-<interval or bv_type>-<label>.zip,
    # label YYYY-MM (monthly) or YYYY-MM-DD (daily). The parsing lives in photondata.datasets.

    @staticmethod
    def _dataset_prefix(bv_type: str, freq: str, symbol: str = "", interval: Optional[str] = None) -> str:
        prefix = f"data/futures/um/{freq}/{bv_type}/"
        if symbol:
            prefix += f"{symbol}/" + (f"{interval}/" if interval else "")
        return prefix

    def list_dataset_symbols(self, bv_type: str, listing: str) -> list[str]:
        """USD-M symbols listed for one data type, from the monthly folder, the daily folder or both."""
        symbols = set()
        for freq in ("monthly", "daily"):
            if freq in listing:
                prefix = self._dataset_prefix(bv_type, freq)
                for item in self._s3_list(prefix, delimiter="/"):
                    if item == prefix:   # S3 echoes the requested prefix
                        continue
                    sym = item.rstrip("/").split("/")[-1]
                    if sym and sym[0].isalnum():
                        symbols.add(sym)
        return sorted(symbols)

    def list_dataset_labels(self, bv_type: str, symbol: str, interval: Optional[str], freq: str,
                            first_day: Optional[date] = None) -> list[str]:
        """File labels listed for one symbol (from ``first_day`` on when given, one listing page for a nightly run)."""
        prefix = self._dataset_prefix(bv_type, freq, symbol, interval)
        tag = interval or bv_type
        after = f"{prefix}{symbol}-{tag}-{first_day.isoformat()}" if first_day else ""
        keys = self._s3_list(prefix, start_after=after)
        pat = re.compile(rf"{re.escape(symbol)}-{re.escape(tag)}-(\d{{4}}-\d{{2}}(?:-\d{{2}})?)\.zip$")
        return sorted({m.group(1) for k in keys for m in [pat.search(k)] if m})

    def _dataset_url(self, bv_type: str, symbol: str, interval: Optional[str], freq: str, label: str) -> str:
        folder = self._dataset_prefix(bv_type, freq, symbol, interval).removeprefix("data/")
        return f"{_BASE_URL}/{folder}{symbol}-{interval or bv_type}-{label}.zip"

    def download_dataset_chunked(
        self, bv_type: str, symbol: str, interval: Optional[str], listing: str, days, *,
        retry_days=(), listed_from: Optional[date] = None, retries: int = 3,
    ) -> Iterator[tuple[str, Optional[bytes], Optional[Exception]]]:
        """Yield (label, zip bytes or None, error or None) for one symbol's files covering ``days``.

        Monthly files first where the listing has them; daily files for the other days (the current
        month, a month without a monthly file, or a listed month whose file answers 404). A day (or a
        month, for monthly-only data) inside the symbol's listed range without a file is yielded as
        FileNotFoundError without a request; outside that range nothing is yielded. ``listed_from``
        (the stored start) extends the range back past a listing that starts after it.
        ``retry_days`` (days of earlier failures and holes) are planned with ``days``: covered by a
        monthly file when one is listed, else requested as daily files whether listed or not.
        """
        symbol = symbol.upper()
        days = sorted(set(days))
        retry = set(retry_days)
        wanted = sorted(set(days) | retry)
        use_monthly, use_daily = "monthly" in listing, "daily" in listing
        months = set(self.list_dataset_labels(bv_type, symbol, interval, "monthly")) \
            if use_monthly and wanted else set()
        need_daily = [d for d in days if d.strftime("%Y-%m") not in months] if use_daily else []
        listed_days = set(self.list_dataset_labels(bv_type, symbol, interval, "daily", need_daily[0])) \
            if need_daily else set()
        firsts, lasts = [], []
        if months:
            first_m, last_m = min(months), max(months)
            firsts.append(date(int(first_m[:4]), int(first_m[5:7]), 1))
            lasts.append(date(int(last_m[:4]), int(last_m[5:7]),
                              monthrange(int(last_m[:4]), int(last_m[5:7]))[1]))
        if listed_days:
            firsts.append(date.fromisoformat(min(listed_days)))
            lasts.append(date.fromisoformat(max(listed_days)))
        if listed_from is not None and lasts:
            firsts.append(listed_from)

        def listed(day: date) -> bool:
            return bool(lasts) and min(firsts) <= day <= max(lasts)

        def fetch(freq: str, label: str):
            try:
                return label, self._get(self._dataset_url(bv_type, symbol, interval, freq, label), retries=retries), None
            except FileNotFoundError as e:
                return label, None, e
            except Exception as e:
                log.warning("Failed to download %s %s %s: %s", symbol, bv_type, label, e)
                return label, None, e

        def fetch_month(month: str, month_days):
            label, content, err = fetch("monthly", month)
            if isinstance(err, FileNotFoundError) and use_daily:
                log.debug("Monthly 404 for %s %s %s; falling back to daily", symbol, bv_type, month)
                for day in month_days:
                    yield fetch("daily", day.isoformat())
            else:
                yield label, content, err

        by_month: dict[str, list[date]] = {}
        for day in wanted:
            by_month.setdefault(day.strftime("%Y-%m"), []).append(day)
        for month, month_days in by_month.items():
            if month in months:
                yield from fetch_month(month, month_days)
            elif not use_daily:
                if any(listed(day) for day in month_days):
                    yield month, None, FileNotFoundError(f"{symbol} {bv_type} {month} not listed")
            else:
                for day in month_days:
                    label = day.isoformat()
                    if label in listed_days or day in retry:
                        yield fetch("daily", label)
                    elif listed(day):
                        yield label, None, FileNotFoundError(f"{symbol} {bv_type} {label} not listed")
