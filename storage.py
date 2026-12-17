"""ParquetStore — parquet file I/O, directory layout, state management.

Key invariants / gotchas:
- Intraday parquet `time` is stored as tz-naive UTC timestamps (datetime64[ns], meaning UTC).
- Daily-tier parquet `time` represents trading date (tz-naive midnight; ET session date for US assets).
- Schema markers are stored per-source at `<root>/<source>/meta.json` to avoid silently mixing
  legacy data formats (especially legacy equities intraday stored in ET tz-naive).
"""
import json
import hashlib
import os
import stat
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from importlib import resources as _pkg_resources
from pathlib import Path
from typing import Optional, Union
import pandas as pd
import pyarrow.parquet as pq
try:
    import fcntl
except Exception:  # pragma: no cover - non-posix fallback
    fcntl = None
from photondata.utils import (
    exclude_sync_conflict_artifacts, is_sync_conflict_artifact, log,
    is_daily_timeframe, sanitize_symbol, symbol_from_path, validate_bars,
)

PARQUET_COMPRESSION = "zstd"
_META_FILENAME = "meta.json"
_SCHEMA_VERSION = 2

# US-equity stores whose intraday bars are kept inside the 04:00-20:00 New York extended session.
_US_EQUITY_INTRADAY_SOURCES = frozenset({"polygon", "alpaca", "eodhd", "eodhd/us", "databento/equities"})
# US-equity-only stores whose daily bars can never be negative or inverted (legacy "eodhd" also holds bond yields).
_US_EQUITY_ONLY_SOURCES = frozenset({"polygon", "alpaca", "eodhd/us", "databento/equities", "ibkr"})


def keep_us_equity_extended_session(df: pd.DataFrame, source: str, symbol: str) -> pd.DataFrame:
    """Keep US-equity intraday bars whose UTC times fall inside 04:00-20:00 New York; drop the rest
    with one warning. Vendors also send the overnight session (since 2026-12-07), and a frame
    stamped in New York time instead of UTC (F34) loses its shifted-out bars here too.
    """
    from photondata.sessions import filter_equities_session_utc
    kept = filter_equities_session_utc(df, session="extended")
    if len(kept) < len(df):
        dropped = pd.to_datetime(df.loc[~df.index.isin(kept.index), "time"])
        log.warning(
            "%s/%s: dropped %d of %d intraday bars outside 04:00-20:00 New York (UTC %s to %s)",
            source, symbol, len(dropped), len(df), dropped.min(), dropped.max(),
        )
    return kept



def new_york_stamped_sessions(df: pd.DataFrame, daily: pd.DataFrame) -> tuple[int, int]:
    """Count the sessions of a US-equity intraday frame that look stamped in New York time (F34).

    Each session with a daily bar is read twice: as stored (UTC) and as if the times were New York
    wall clock (the bars 4-5 h earlier). A reading counts only if it has a bar in the first five
    minutes of its 09:30-15:59 window (a frame that starts mid-morning is not judged). Its miss is
    how far that first bar's open and the window's last close sit from the daily open and close.
    A session is shifted when the New York reading misses 3x less and the UTC miss is over 0.2%.
    Measured 12-07 on 19,327 Alpaca sessions: 0 real one-day frames refused, 88% of shifted ones.
    Returns (shifted, checked).
    """
    t = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    if t.tz is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    local = t.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    bars = pd.DataFrame({"day": local.normalize(), "m": local.hour * 60 + local.minute,
                         "off": (local - t) // pd.Timedelta(minutes=1),
                         "open": df["open"].to_numpy(), "close": df["close"].to_numpy()})
    shifted = checked = 0
    for day, g in bars.groupby("day"):
        if day not in daily.index:
            continue
        d = daily.loc[day]

        def miss(off):
            rth = g[(g.m >= 570 + off) & (g.m <= 959 + off)]
            if rth.empty or rth.m.iloc[0] > 574 + off:
                return None
            return abs(rth.open.iloc[0] / d.open - 1) + abs(rth.close.iloc[-1] / d.close - 1)

        as_utc, as_ny = miss(0), miss(int(g.off.iloc[0]))
        if as_utc is None or as_ny is None:
            continue
        checked += 1
        shifted += bool(as_utc > 0.002 and 3 * as_ny < as_utc)
    return shifted, checked

@contextmanager
def atomic_replace(path: Path):
    """Stage a complete file beside its destination, then atomically install it.

    Callers must close their writer before leaving the context. The .tmp suffix
    keeps staging files out of parquet/JSON discovery, including pathlib globs.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.{os.getpid()}.", suffix=".tmp", dir=path.parent,
    )
    os.close(fd)
    temporary = Path(name)
    # mkstemp creates 0600; keep the destination's mode (or the usual 0644) so other readers keep access.
    os.chmod(temporary, stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644)
    try:
        yield temporary
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class _FileLock:
    """One destination file's lock: a thread lock (reentrant for nested calls in one thread) around the process's
    single flock on the lock file, so threads of one process and other processes all exclude each other."""

    def __init__(self):
        self.thread_lock = threading.RLock()
        self.handle = None
        self.depth = 0
        self.users = 0


_file_locks: dict = {}
_file_locks_guard = threading.Lock()


def _reset_file_locks_after_fork():
    global _file_locks_guard
    for entry in _file_locks.values():
        if entry.handle is not None:
            entry.handle.close()  # never LOCK_UN a descriptor inherited from the parent
            entry.handle = None
    _file_locks.clear()
    _file_locks_guard = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_file_locks_after_fork)


@contextmanager
def _file_lock(source_dir: Path, path: Path):
    """Hold the source-local lock for one destination file across a read-merge-write."""
    source_dir = Path(source_dir).resolve()
    identity = Path(path).resolve().relative_to(source_dir).as_posix()
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    lock_path = source_dir / ".locks" / f"{key}.lock"
    with _file_locks_guard:
        entry = _file_locks.setdefault(lock_path, _FileLock())
        entry.users += 1
    entry.thread_lock.acquire()
    try:
        if entry.depth == 0:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            handle = lock_path.open("a+")
            try:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except BaseException:
                handle.close()
                raise
            entry.handle = handle
        entry.depth += 1
        try:
            yield
        finally:
            entry.depth -= 1
            if entry.depth == 0 and entry.handle is not None:   # None: a forked child left an inherited lock
                try:
                    if fcntl is not None:
                        fcntl.flock(entry.handle.fileno(), fcntl.LOCK_UN)
                finally:
                    entry.handle.close()
                    entry.handle = None
    finally:
        entry.thread_lock.release()
        with _file_locks_guard:
            entry.users -= 1
            if entry.users == 0 and entry.depth == 0:
                _file_locks.pop(lock_path, None)


def merged_download_start(existing: dict, start, download_start) -> Optional[str]:
    """The ``download_start`` to record for a lane whose stored bars now begin at ``start``.

    A download covers the lane from where it was requested; stored bars older than that were
    kept from earlier downloads, so their earlier coverage still holds.
    """
    def wall(x):
        t = pd.Timestamp(x)
        return t.tz_localize(None) if t.tzinfo is not None else t

    if download_start is None:
        return existing.get("download_start")
    if wall(start) < wall(download_start):
        prior = existing.get("download_start") or str(start)
        if wall(prior) < wall(download_start):
            return str(prior)
    return str(download_start)


class ParquetStore:
    def __init__(self, root_path: Union[str, Path]):
        self.root = Path(root_path)
        self._reuse_map_cache: dict[str, dict] = {}

    # ── directory layout ─────────────────────────────────────────────

    def _source_dir(self, source: str) -> Path:
        return self.root / source

    def file_lock(self, source: str, path: Path):
        return _file_lock(self._source_dir(source), path)

    def _meta_path(self, source: str) -> Path:
        return self._source_dir(source) / _META_FILENAME

    def read_meta(self, source: str) -> dict:
        p = self._meta_path(source)
        if not p.exists():
            return {}
        try:
            with open(p) as f:
                return json.load(f) or {}
        except Exception as e:
            log.warning("meta.json read failed for %s (%s); treating as missing", source, e)
            return {}

    def write_meta(self, source: str, meta: dict):
        p = self._meta_path(source)
        p.parent.mkdir(parents=True, exist_ok=True)
        with atomic_replace(p) as tmp:
            with open(tmp, "w") as f:
                json.dump(meta, f, indent=2, default=str)

    def set_intraday_time_basis_utc(self, source: str):
        with self.file_lock(source, self._meta_path(source)):
            meta = self.read_meta(source)
            meta["schema_version"] = max(int(meta.get("schema_version", 0) or 0), _SCHEMA_VERSION)
            meta["intraday_time_basis"] = "UTC"
            meta.pop("migration_in_progress", None)
            self.write_meta(source, meta)

    def set_migration_in_progress(self, source: str, *, in_progress: bool, intraday_time_basis: Optional[str] = None):
        with self.file_lock(source, self._meta_path(source)):
            meta = self.read_meta(source)
            meta["schema_version"] = max(int(meta.get("schema_version", 0) or 0), _SCHEMA_VERSION)
            if intraday_time_basis is not None:
                meta["intraday_time_basis"] = str(intraday_time_basis)
            if in_progress:
                meta["migration_in_progress"] = True
            else:
                meta.pop("migration_in_progress", None)
            self.write_meta(source, meta)

    @staticmethod
    def _is_intraday_timeframe(tf: str) -> bool:
        t = str(tf).lower()
        if not t:
            return False
        if t.endswith(("m", "h")) and t[:-1].isdigit():
            return True
        return False

    def has_any_intraday_bars(self, source: str) -> bool:
        bars_root = self._source_dir(source) / "bars"
        if not bars_root.exists():
            return False
        try:
            for tf_dir in bars_root.iterdir():
                if tf_dir.is_dir() and self._is_intraday_timeframe(tf_dir.name):
                    for adj_name in ("raw", "adjusted"):
                        p = tf_dir / adj_name
                        if not p.exists() or not p.is_dir():
                            continue
                        if any(
                            x.is_file()
                            and x.suffix == ".parquet"
                            and not is_sync_conflict_artifact(x)
                            for x in p.iterdir()
                        ):
                            return True
        except Exception:
            return False
        return False

    def assert_intraday_utc_schema(self, source: str, *, allow_legacy_intraday: bool = False):
        """Guard against silently misinterpreting legacy intraday timestamps.

        Legacy risk: older equities intraday parquets were stored as ET tz-naive timestamps.
        After switching intraday storage to UTC tz-naive, reading legacy files as if they were
        UTC would silently shift bars by ~4-5 hours and break session logic.
        """
        meta = self.read_meta(source)
        if meta.get("migration_in_progress"):
            raise ValueError(
                f"Intraday migration in progress for source={source!r}. "
                f"Refusing to read/write intraday. Meta path: {self._meta_path(source)}"
            )
        basis = str(meta.get("intraday_time_basis", "") or "").upper()
        if basis == "UTC":
            return
        if not self.has_any_intraday_bars(source):
            return
        msg = (
            f"Legacy intraday format detected for source={source!r}: intraday parquet files exist "
            "but no schema marker is present. This is unsafe because legacy equities intraday was "
            "stored as ET tz-naive, while current flexdata expects intraday stored as UTC tz-naive. "
            "Migration required: either purge+redownload intraday, or run "
            "db.migrate_intraday_equities_to_utc(dry_run=True) then confirm=True.\n"
            f"Meta path: {self._meta_path(source)}"
        )
        if allow_legacy_intraday:
            log.warning("%s. Proceeding because allow_legacy_intraday=True.", msg)
            return
        raise ValueError(msg)

    def assert_can_write_intraday_utc(self, source: str):
        """Stricter guard for writes: never append UTC bars into legacy ET store."""
        meta = self.read_meta(source)
        if meta.get("migration_in_progress"):
            raise ValueError(
                f"Intraday migration in progress for source={source!r}. "
                f"Refusing intraday writes. Meta path: {self._meta_path(source)}"
            )
        basis = str(meta.get("intraday_time_basis", "") or "").upper()
        if basis == "UTC":
            return
        if not self.has_any_intraday_bars(source):
            return
        raise ValueError(
            f"Refusing intraday writes for source={source!r}: intraday files exist but source is not marked UTC. "
            "Migrate (ET→UTC) or purge+redownload intraday first."
        )

    def list_timeframes(self, source: str) -> list[str]:
        """Return all stored timeframe directory names for a source, sorted.

        E.g. ['1d', '1m', '5m']. Returns [] if no bars directory exists.
        Only returns actual directories (ignores stray files). O(n_tfs) — typically 2–5.
        """
        bars_root = self._source_dir(source) / "bars"
        if not bars_root.exists():
            return []
        return sorted(d.name for d in bars_root.iterdir() if d.is_dir())

    def _bars_dir(self, source: str, timeframe: str, adjusted: bool) -> Path:
        adj_dir = "adjusted" if adjusted else "raw"
        return self._source_dir(source) / "bars" / timeframe / adj_dir

    def _symbol_path(self, source: str, timeframe: str, adjusted: bool, symbol: str) -> Path:
        return self._bars_dir(source, timeframe, adjusted) / f"{sanitize_symbol(symbol)}.parquet"

    def ensure_dirs(self, source: str, timeframe: str, adjusted: bool):
        self._bars_dir(source, timeframe, adjusted).mkdir(parents=True, exist_ok=True)

    # ── reference data storage (outside bars/ hierarchy) ──────────────

    def _reference_path(self, source: str, kind: str, symbol: str | None = None) -> Path:
        """Path for reference data: {root}/{source}/reference/{kind}/[{symbol}.parquet]"""
        p = self.root / source / "reference" / kind
        if symbol:
            p = p / f"{sanitize_symbol(symbol)}.parquet"
        return p

    def write_reference(self, source: str, kind: str, df: pd.DataFrame,
                        *, symbol: str | None = None):
        """Write reference data parquet (per-symbol or single file)."""
        if df.empty:
            return
        if symbol:
            path = self._reference_path(source, kind, symbol)
        else:
            path = self._reference_path(source, kind) / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.write_parquet_atomic(path, df)

    def read_reference(self, source: str, kind: str,
                       *, symbol: str | None = None) -> pd.DataFrame:
        """Read reference data parquet. Returns empty DataFrame if missing."""
        if symbol:
            path = self._reference_path(source, kind, symbol)
        else:
            path = self._reference_path(source, kind) / "data.parquet"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    # ── generic parquet primitive ────────────────────────────────────

    def write_parquet_atomic(self, path: Path, df: pd.DataFrame):
        """Write a DataFrame to an arbitrary parquet path atomically.

        Generic building block (used by the fundamentals store): creates parent
        dirs, writes to a temp file, and atomically replaces the destination via
        os.replace so a reader never observes a partial file. zstd compression,
        index dropped.
        """
        path = Path(path)
        with atomic_replace(path) as tmp:
            df.to_parquet(tmp, compression=PARQUET_COMPRESSION, index=False)

    # ── write operations ─────────────────────────────────────────────

    def write_symbol(self, source: str, symbol: str, df: pd.DataFrame,
                     timeframe: str, adjusted: bool,
                     *, _retries: int = 3, _retry_delay: float = 0.5, _new_bars_checked: bool = False):
        """Write a single symbol's DataFrame to parquet (atomic via tmp+rename)."""
        if df.empty:
            log.warning("write_symbol: empty DataFrame for %s, skipping", symbol)
            return
        df = self._prepare_for_write(df, symbol)
        if not _new_bars_checked:
            self.refuse_new_york_stamped(source, symbol, df, timeframe, adjusted)
            self.refuse_impossible_bars(source, symbol, df, timeframe, adjusted)
        if source in _US_EQUITY_INTRADAY_SOURCES and self._is_intraday_timeframe(timeframe):
            df = keep_us_equity_extended_session(df, source, symbol)
            if df.empty:
                return
        warnings = validate_bars(df)
        for w in warnings:
            log.warning("write_symbol %s: %s", symbol, w)
        self.ensure_dirs(source, timeframe, adjusted)
        dest = self._symbol_path(source, timeframe, adjusted, symbol)
        for attempt in range(1, _retries + 1):
            try:
                with self.file_lock(source, dest):   # never interleave with another process's merge
                    self.write_parquet_atomic(dest, df)
                return
            except (OSError, FileNotFoundError) as exc:
                if attempt == _retries:
                    raise
                log.warning("write_symbol %s: attempt %d/%d failed (%s), retrying in %.1fs",
                            symbol, attempt, _retries, exc, _retry_delay * attempt)
                time.sleep(_retry_delay * attempt)
                self.ensure_dirs(source, timeframe, adjusted)

    def upsert_symbol(self, source: str, symbol: str, df_new: pd.DataFrame,
                      timeframe: str, adjusted: bool):
        """Read existing + concat with new + dedup (keep latest) + write."""
        dest = self._symbol_path(source, timeframe, adjusted, symbol)
        with self.file_lock(source, dest):
            if not dest.exists():
                self.write_symbol(source, symbol, df_new, timeframe, adjusted)
                return
            df_old = pd.read_parquet(dest)
            df_new = self._prepare_for_write(df_new, symbol)
            self.refuse_new_york_stamped(source, symbol, df_new, timeframe, adjusted)
            self.refuse_impossible_bars(source, symbol, df_new, timeframe, adjusted)
            combined = pd.concat([df_old, df_new], ignore_index=True)
            combined = combined.drop_duplicates(subset=["time"], keep="last")
            combined = combined.sort_values("time").reset_index(drop=True)
            self.write_symbol(source, symbol, combined, timeframe, adjusted, _new_bars_checked=True)

    def replace_span(self, source: str, symbol: str, df_new: pd.DataFrame,
                     timeframe: str, adjusted: bool) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Write freshly fetched bars over the time span they cover; keep stored bars outside it.

        Returns the (start, end) of the stored result. ``df_new`` must not be empty.
        """
        df_new = self._prepare_for_write(df_new, symbol)
        self.refuse_new_york_stamped(source, symbol, df_new, timeframe, adjusted)
        self.refuse_impossible_bars(source, symbol, df_new, timeframe, adjusted)
        dest = self._symbol_path(source, timeframe, adjusted, symbol)
        with self.file_lock(source, dest):
            if dest.exists():
                df_old = pd.read_parquet(dest)
                t_old = pd.to_datetime(df_old["time"])
                outside = df_old[(t_old < df_new["time"].min()) | (t_old > df_new["time"].max())]
                if not outside.empty:
                    df_new = pd.concat([outside, df_new], ignore_index=True)
                    df_new = df_new.sort_values("time").reset_index(drop=True)
            self.write_symbol(source, symbol, df_new, timeframe, adjusted, _new_bars_checked=True)
        return pd.Timestamp(df_new["time"].min()), pd.Timestamp(df_new["time"].max())

    def refuse_impossible_bars(self, source: str, symbol: str, df: pd.DataFrame,
                               timeframe: str, adjusted: bool):
        """Refuse fetched US-equity daily bars with a negative close or a high below the low (12-07:
        Alpaca sent IP's whole adjusted history negative). Raises for this symbol, so the stored file
        is kept and the caller counts the symbol as failed. A date already stored that way (old vendor
        rows, e.g. JTAI) is not new, so it never blocks later updates."""
        if (source not in _US_EQUITY_ONLY_SOURCES or not is_daily_timeframe(timeframe)
                or not {"high", "low", "close"} <= set(df.columns)):
            return
        times = pd.to_datetime(df["time"])[(df["close"] < 0) | (df["high"] < df["low"])]
        path = self._symbol_path(source, timeframe, adjusted, symbol)
        if not times.empty and path.exists():
            old = pd.read_parquet(path)
            old_bad = old["close"] < 0
            if {"high", "low"} <= set(old.columns):
                old_bad |= old["high"] < old["low"]
            times = times[~times.isin(pd.to_datetime(old["time"])[old_bad])]
        if not times.empty:
            raise ValueError(f"Refusing {source}/{symbol} {timeframe}: {len(times)} new bars with a "
                             "negative close or high < low; the stored file is kept")

    def refuse_new_york_stamped(self, source: str, symbol: str, df: pd.DataFrame,
                                timeframe: str, adjusted: bool):
        """Refuse a US-equity intraday frame when most of its sessions match the stored
        daily bars only as New York time (see new_york_stamped_sessions). Raises for this symbol."""
        # Databento daily bars span the UTC day (after-hours included), so they are no reference.
        if (source not in _US_EQUITY_INTRADAY_SOURCES or source == "databento/equities"
                or not self._is_intraday_timeframe(timeframe)):
            return
        path = self._symbol_path(source, "1d", adjusted, symbol)
        if not path.exists():
            return
        daily = pd.read_parquet(path, columns=["time", "open", "close"])
        daily.index = pd.to_datetime(daily["time"]).dt.normalize()
        shifted, checked = new_york_stamped_sessions(df, daily)
        if 2 * shifted > checked:
            raise ValueError(
                f"Refusing {source}/{symbol} {timeframe}: {shifted} of {checked} sessions match the daily "
                "open and close only when read 4-5 h earlier; the bar times are probably in New York time, not UTC"
            )

    def _prepare_for_write(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Normalize DataFrame for parquet storage."""
        df = df.copy()
        # Handle index — move time from index to column if needed
        if df.index.name in ("time", "Date", "date", "timestamp", "ts") or (
            isinstance(df.index, pd.DatetimeIndex) and "time" not in df.columns
        ):
            df = df.reset_index()
            if "index" in df.columns and "time" not in df.columns:
                df = df.rename(columns={"index": "time"})
        # Normalize column names
        df.columns = [str(c).lower() for c in df.columns]
        renames = {"date": "time", "ts": "time", "timestamp": "time"}
        df = df.rename(columns={k: v for k, v in renames.items() if k in df.columns})
        if "time" not in df.columns:
            raise ValueError("DataFrame must contain a time column or DatetimeIndex")
        # Ensure symbol column
        df["symbol"] = symbol
        # Coerce time
        df["time"] = pd.to_datetime(df["time"])
        # Sort and dedup
        df = df.sort_values("time").drop_duplicates(subset=["time"], keep="last")
        return df.reset_index(drop=True)

    # ── delete operations ────────────────────────────────────────────

    def delete_symbol(self, source: str, symbol: str,
                      timeframe: Optional[str] = None, adjusted: Optional[bool] = None):
        """Delete parquet file(s) for a symbol."""
        targets = self._resolve_adj_variants(source, timeframe, adjusted)
        for tf, adj in targets:
            path = self._symbol_path(source, tf, adj, symbol)
            if path.exists():
                path.unlink()
                log.info("Deleted %s", path)

    def delete_timeframe(self, source: str, timeframe: str, adjusted: Optional[bool] = None):
        tf_dir = (self._source_dir(source) / "bars" / timeframe if adjusted is None
                  else self._bars_dir(source, timeframe, adjusted))
        if tf_dir.exists():
            last_error = None
            for _ in range(5):
                try:
                    shutil.rmtree(tf_dir)
                    if not tf_dir.exists():
                        log.info("Deleted timeframe dir %s", tf_dir)
                        # An empty timeframe dir would still list as a native timeframe.
                        if adjusted is not None and not any(tf_dir.parent.iterdir()):
                            tf_dir.parent.rmdir()
                        return
                except OSError as e:
                    last_error = e
                time.sleep(0.2)
            if tf_dir.exists():
                raise OSError(f"Could not delete timeframe dir {tf_dir}: {last_error}")

    def _resolve_adj_variants(self, source, timeframe, adjusted):
        """Expand None timeframe/adjusted into concrete (tf, adj) pairs that exist on disk."""
        results = []
        bars_root = self._source_dir(source) / "bars"
        if not bars_root.exists():
            return results
        timeframes = [timeframe] if timeframe else [d.name for d in bars_root.iterdir() if d.is_dir()]
        for tf in timeframes:
            tf_dir = bars_root / tf
            if not tf_dir.exists():
                continue
            if adjusted is not None:
                adjs = [adjusted]
            else:
                adjs = []
                if (tf_dir / "adjusted").exists():
                    adjs.append(True)
                if (tf_dir / "raw").exists():
                    adjs.append(False)
            for adj in adjs:
                results.append((tf, adj))
        return results

    # ── read operations ──────────────────────────────────────────────

    def read_symbol(self, source: str, symbol: str, timeframe: str, adjusted: bool,
                    start: Optional[pd.Timestamp] = None, end: Optional[pd.Timestamp] = None,
                    columns: Optional[list[str]] = None) -> pd.DataFrame:
        """Read a single symbol → DatetimeIndex DataFrame.

        Columns that are requested but not present in the parquet are silently
        skipped (pyarrow raises ArrowInvalid on unknown column names otherwise).
        This matters for the auto-aggregate path where _expand_agg_columns adds
        "volume"/"close" as internal dependencies that may be absent in some parquets.
        """
        path = self._symbol_path(source, timeframe, adjusted, symbol)
        if not path.exists():
            raise FileNotFoundError(
                f"{symbol} not found in local database ({source}/{timeframe}/{'adjusted' if adjusted else 'raw'}). "
                f"Use db.download('{symbol}') first."
            )
        read_cols = None
        if columns:
            # Intersect with actual schema to avoid pyarrow ArrowInvalid on absent columns.
            # pq.read_schema reads only the parquet footer (KB-level, not the row data).
            # "time" and "symbol" are always present and always included.
            # Sorted for deterministic column ordering in the returned DataFrame.
            file_cols = set(pq.read_schema(path).names)
            read_cols = sorted({"time", "symbol"}.union(columns) & file_cols)
        df = pd.read_parquet(path, columns=read_cols)
        df["time"] = pd.to_datetime(df["time"])
        if start is not None:
            df = df[df["time"] >= start]
        if end is not None:
            df = df[df["time"] <= end]
        df = df.drop(columns=["symbol"], errors="ignore")
        return df.set_index("time").sort_index()

    def get_symbol_time_bounds(self, source: str, symbol: str, timeframe: str, adjusted: bool):
        """Return (min_time, max_time) for a stored parquet without loading it.

        Best-effort: relies on parquet statistics; falls back to None on any failure.
        Times are returned as tz-naive pandas Timestamps.
        """
        path = self._symbol_path(source, timeframe, adjusted, symbol)
        if not path.exists():
            return None, None
        try:
            pf = pq.ParquetFile(path)
            md = pf.metadata
            if md is None:
                raise ValueError("no parquet metadata")
            schema = md.schema
            time_col_idx = None
            for i in range(schema.num_columns):
                if schema.column(i).name == "time":
                    time_col_idx = i
                    break
            if time_col_idx is None:
                raise ValueError("no time column")
            mins, maxs = [], []
            for rg in range(md.num_row_groups):
                col = md.row_group(rg).column(time_col_idx)
                stats = getattr(col, "statistics", None)
                if stats is None or not getattr(stats, "has_min_max", False):
                    continue
                mins.append(stats.min)
                maxs.append(stats.max)
            if not mins:
                raise ValueError("no time stats")
            return pd.to_datetime(min(mins)), pd.to_datetime(max(maxs))
        except Exception:
            try:
                df = pd.read_parquet(path, columns=["time"])
                if df.empty:
                    return None, None
                t = pd.to_datetime(df["time"])
                return t.min(), t.max()
            except Exception:
                return None, None

    def read_symbols(self, source: str, symbols: list[str], timeframe: str, adjusted: bool,
                     start: Optional[pd.Timestamp] = None, end: Optional[pd.Timestamp] = None,
                     columns: Optional[list[str]] = None,
                     max_workers: int = 8) -> pd.DataFrame:
        """Read multiple symbols → MultiIndex (time, symbol) DataFrame. Parallel I/O."""
        def _read_one(sym):
            try:
                path = self._symbol_path(source, timeframe, adjusted, sym)
                if not path.exists():
                    log.warning("Symbol %s not found locally, skipping", sym)
                    return sym, None, "symbol not found locally"
                read_cols = None
                if columns:
                    file_cols = set(pq.read_schema(path).names)
                    read_cols = sorted({"time", "symbol"}.union(columns) & file_cols)
                df = pd.read_parquet(path, columns=read_cols)
                df["time"] = pd.to_datetime(df["time"])
                if start is not None:
                    df = df[df["time"] >= start]
                if end is not None:
                    df = df[df["time"] <= end]
                return sym, df, None
            except Exception as e:
                log.warning("Error reading %s: %s", sym, e)
                return sym, None, f"{type(e).__name__}: {e}"

        workers = min(max_workers, len(symbols))
        if workers <= 1:
            outcomes = [_read_one(s) for s in symbols]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(_read_one, symbols))
        failed_symbols = {
            str(sym).upper(): reason
            for sym, _, reason in outcomes
            if reason is not None
        }
        dfs = [df for _, df, _ in outcomes if df is not None and not df.empty]
        if not dfs:
            result = pd.DataFrame()
            if failed_symbols:
                result.attrs["_flexdata_failed_symbols"] = failed_symbols
            return result
        result = pd.concat(dfs, ignore_index=True)
        result = result.set_index(["time", "symbol"]).sort_index()
        if failed_symbols:
            result.attrs["_flexdata_failed_symbols"] = failed_symbols
        return result

    def list_symbols(self, source: str, timeframe: str, adjusted: bool = True) -> list[str]:
        d = self._bars_dir(source, timeframe, adjusted)
        if not d.exists():
            return []
        files = exclude_sync_conflict_artifacts(
            d.glob("*.parquet"),
            context=f"symbol discovery for {source}/{timeframe}/{'adjusted' if adjusted else 'raw'}",
        )
        return sorted(symbol_from_path(f) for f in files)

    def list_sources(self) -> list[str]:
        if not self.root.exists():
            return []
        out = []
        for bars_dir in self.root.rglob("bars"):
            if not bars_dir.is_dir():
                continue
            source_dir = bars_dir.parent
            try:
                rel = source_dir.relative_to(self.root).as_posix()
            except ValueError:
                continue
            if rel and rel != ".":
                out.append(rel)
        return sorted(set(out))

    def glob_path(self, source: str, timeframe: str, adjusted: bool) -> str:
        return str(self._bars_dir(source, timeframe, adjusted) / "*.parquet")

    # ── state management ─────────────────────────────────────────────

    def _state_path(self, source: str) -> Path:
        return self._source_dir(source) / "state.json"

    def _state_lock_path(self, source: str) -> Path:
        return self._source_dir(source) / "state.lock"

    @contextmanager
    def _state_lock(self, source: str):
        lock_path = self._state_lock_path(source)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a+") as lockf:
            if fcntl is not None:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)

    def _read_state_unlocked(self, source: str) -> dict:
        p = self._state_path(source)
        if not p.exists():
            return {}
        try:
            with open(p) as f:
                return json.load(f)
        except Exception as e:
            log.warning("state.json read failed for %s (%s); returning empty state", source, e)
            return {}

    def _write_state_unlocked(self, source: str, state: dict):
        p = self._state_path(source)
        p.parent.mkdir(parents=True, exist_ok=True)
        with atomic_replace(p) as tmp:
            with open(tmp, "w") as f:
                json.dump(state, f, indent=2, default=str)

    def read_state(self, source: str) -> dict:
        with self._state_lock(source):
            return self._read_state_unlocked(source)

    def write_state(self, source: str, state: dict):
        with self._state_lock(source):
            self._write_state_unlocked(source, state)

    def apply_state_updates(self, source: str, updates: list[tuple], *,
                            download_start=None) -> dict:
        """Atomically merge state updates (safe across processes).

        If download_start is provided, it's stored in each entry.
        If not provided, any existing download_start is preserved.
        """
        with self._state_lock(source):
            state = self._read_state_unlocked(source)
            if not updates:
                return state
            last_updated = str(pd.Timestamp.now("UTC").date())
            for symbol, timeframe, adjusted, start, end in updates:
                adj_key = "adjusted" if adjusted else "raw"
                existing = state.get(symbol, {}).get(timeframe, {}).get(adj_key, {})
                entry = {"last_updated": last_updated,
                         "start": str(start), "end": str(end)}
                covered_from = merged_download_start(existing, start, download_start)
                if covered_from is not None:
                    entry["download_start"] = covered_from
                state.setdefault(symbol, {}).setdefault(timeframe, {})[adj_key] = entry
            self._write_state_unlocked(source, state)
            return state

    def mutate_state(self, source: str, mutator):
        """Apply in-place state mutation under lock and persist atomically."""
        with self._state_lock(source):
            state = self._read_state_unlocked(source)
            mutator(state)
            self._write_state_unlocked(source, state)
            return state

    def get_symbol_state(self, source: str, symbol: str,
                         timeframe: str, adjusted: bool) -> Optional[dict]:
        state = self.read_state(source)
        adj_key = "adjusted" if adjusted else "raw"
        return state.get(symbol, {}).get(timeframe, {}).get(adj_key)

    def set_symbol_state(self, source: str, symbol: str,
                         timeframe: str, adjusted: bool,
                         start: str, end: str):
        adj_key = "adjusted" if adjusted else "raw"
        last_updated = str(pd.Timestamp.now("UTC").date())
        def _mutate(state: dict):
            state.setdefault(symbol, {}).setdefault(timeframe, {})[adj_key] = {
                "last_updated": last_updated,
                "start": str(start),
                "end": str(end),
            }
        self.mutate_state(source, _mutate)

    def rebuild_state(self, source: str) -> dict:
        """Reconstruct state from filesystem (parquet metadata + mtime)."""
        state = {}
        bars_root = self._source_dir(source) / "bars"
        if not bars_root.exists():
            return state
        for tf_dir in bars_root.iterdir():
            if not tf_dir.is_dir():
                continue
            tf = tf_dir.name
            for adj_dir in tf_dir.iterdir():
                if not adj_dir.is_dir():
                    continue
                adjusted = adj_dir.name == "adjusted"
                adj_key = "adjusted" if adjusted else "raw"
                parquet_files = exclude_sync_conflict_artifacts(
                    adj_dir.glob("*.parquet"),
                    context=f"state rebuild for {source}/{tf}/{adj_dir.name}",
                )
                for pf in parquet_files:
                    sym = symbol_from_path(pf)
                    try:
                        meta = pq.read_metadata(pf)
                        # Row group stats for time column (index 0)
                        min_time, max_time = None, None
                        for rg in range(meta.num_row_groups):
                            rg_meta = meta.row_group(rg)
                            for col_idx in range(rg_meta.num_columns):
                                col = rg_meta.column(col_idx)
                                if col.path_in_schema == "time" and col.statistics:
                                    rg_min = col.statistics.min
                                    rg_max = col.statistics.max
                                    if min_time is None or rg_min < min_time:
                                        min_time = rg_min
                                    if max_time is None or rg_max > max_time:
                                        max_time = rg_max
                        mtime = pd.Timestamp.fromtimestamp(pf.stat().st_mtime).date()
                        state.setdefault(sym, {}).setdefault(tf, {})[adj_key] = {
                            "last_updated": str(mtime),
                            "start": str(min_time) if min_time else "",
                            "end": str(max_time) if max_time else "",
                        }
                    except Exception as e:
                        log.warning("rebuild_state: error reading metadata for %s: %s", pf, e)
        return state

    # ── ticker metadata ──────────────────────────────────────────────

    def write_tickers(self, source: str, df: pd.DataFrame, *, merge: bool = True):
        p = self._source_dir(source) / "tickers.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        with self.file_lock(source, p):
            out = df.copy()
            if merge and p.exists():
                try:
                    old = pd.read_parquet(p)
                    out = pd.concat([old, out], ignore_index=True)
                    key = "ticker" if "ticker" in out.columns else None
                    if key:
                        out[key] = out[key].astype(str).str.upper()
                        out = out.drop_duplicates(subset=[key], keep="last")
                    else:
                        out = out.drop_duplicates(keep="last")
                except Exception as e:
                    log.warning("write_tickers merge failed, overwriting tickers metadata: %s", e)
            self.write_parquet_atomic(p, out)

    def read_tickers(self, source: str) -> pd.DataFrame:
        p = self._source_dir(source) / "tickers.parquet"
        if not p.exists():
            return pd.DataFrame()
        return pd.read_parquet(p)

    # ── info / summary ───────────────────────────────────────────────

    def get_summary(self, source: Optional[str] = None,
                    timeframe: Optional[str] = None,
                    adjusted: Optional[bool] = None) -> pd.DataFrame:
        """Summary across sources/timeframes. Uses parquet metadata for speed."""
        sources = [source] if source else self.list_sources()
        rows = []
        for src in sources:
            variants = self._resolve_adj_variants(src, timeframe, adjusted)
            for tf, adj in variants:
                d = self._bars_dir(src, tf, adj)
                files = exclude_sync_conflict_artifacts(
                    d.glob("*.parquet"), context=f"summary for {src}/{tf}/{'adjusted' if adj else 'raw'}")
                n_symbols = len(files)
                if n_symbols == 0:
                    continue
                total_rows = 0
                global_min, global_max = None, None
                for f in files:
                    try:
                        meta = pq.read_metadata(f)
                        total_rows += meta.num_rows
                        for rg in range(meta.num_row_groups):
                            rg_meta = meta.row_group(rg)
                            for col_idx in range(rg_meta.num_columns):
                                col = rg_meta.column(col_idx)
                                if col.path_in_schema == "time" and col.statistics:
                                    if global_min is None or col.statistics.min < global_min:
                                        global_min = col.statistics.min
                                    if global_max is None or col.statistics.max > global_max:
                                        global_max = col.statistics.max
                    except Exception:
                        pass
                rows.append({
                    "source": src, "timeframe": tf,
                    "adjusted": adj, "symbols": n_symbols,
                    "rows": total_rows,
                    "start": str(global_min) if global_min else "",
                    "end": str(global_max) if global_max else "",
                })
        return pd.DataFrame(rows)

    def get_symbol_summary(self, source: str, symbol: str) -> pd.DataFrame:
        rows = []
        variants = self._resolve_adj_variants(source, None, None)
        for tf, adj in variants:
            path = self._symbol_path(source, tf, adj, symbol)
            if not path.exists():
                continue
            try:
                meta = pq.read_metadata(path)
                n_rows = meta.num_rows
                min_t, max_t = None, None
                for rg in range(meta.num_row_groups):
                    rg_meta = meta.row_group(rg)
                    for col_idx in range(rg_meta.num_columns):
                        col = rg_meta.column(col_idx)
                        if col.path_in_schema == "time" and col.statistics:
                            if min_t is None or col.statistics.min < min_t:
                                min_t = col.statistics.min
                            if max_t is None or col.statistics.max > max_t:
                                max_t = col.statistics.max
                rows.append({
                    "source": source, "timeframe": tf,
                    "adjusted": adj, "rows": n_rows,
                    "start": str(min_t) if min_t else "",
                    "end": str(max_t) if max_t else "",
                })
            except Exception:
                pass
        return pd.DataFrame(rows)

    def get_disk_usage(self, source: Optional[str] = None) -> pd.DataFrame:
        sources = [source] if source else self.list_sources()
        rows = []
        for src in sources:
            variants = self._resolve_adj_variants(src, None, None)
            for tf, adj in variants:
                d = self._bars_dir(src, tf, adj)
                files = list(d.glob("*.parquet"))
                total_bytes = sum(f.stat().st_size for f in files)
                rows.append({
                    "source": src, "timeframe": tf, "adjusted": adj,
                    "files": len(files),
                    "disk_mb": round(total_bytes / 1_048_576, 1),
                })
        return pd.DataFrame(rows)

    # ── rename map ───────────────────────────────────────────────────

    def _rename_map_path(self, source: str) -> Path:
        return self._source_dir(source) / "symbol_renames.json"

    @staticmethod
    def _default_rename_map() -> dict:
        """Load the package-bundled default rename map."""
        ref = _pkg_resources.files("photondata") / "data" / "symbol_renames.json"
        return json.loads(ref.read_text(encoding="utf-8"))

    def read_rename_map(self, source: str) -> dict:
        """Read rename map from data dir, falling back to package default."""
        p = self._rename_map_path(source)
        if p.exists():
            with open(p) as f:
                data = json.load(f)
        else:
            with self.file_lock(source, p):
                if p.exists():
                    with open(p) as f:
                        data = json.load(f)
                else:
                    data = self._default_rename_map()
                    self.write_rename_map(source, data)
        if not isinstance(data, dict):
            raise ValueError("rename map must be a JSON object")
        # One bad chain must not break every symbol: check each chain on its own and drop only the bad ones.
        valid = {}
        for canonical, segments in data.items():
            try:
                _validate_rename_chain(canonical, segments)
            except (ValueError, TypeError) as exc:
                log.warning("%s rename map: dropping invalid chain %s (%s)", source, canonical, exc)
                continue
            valid[canonical] = segments
        return valid

    def write_rename_map(self, source: str, data: dict):
        p = self._rename_map_path(source)
        p.parent.mkdir(parents=True, exist_ok=True)
        with atomic_replace(p) as tmp:
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
                f.write("\n")

    def rename_map_aliases(self, source: str) -> set[str]:
        """Return the set of alias tickers (non-canonical) across all entries."""
        rmap = self.read_rename_map(source)
        aliases: set[str] = set()
        for canonical, segments in rmap.items():
            for seg in segments:
                if seg["ticker"] != canonical:
                    aliases.add(seg["ticker"])
        return aliases

    def rename_map_canonical_for(self, source: str, symbol: str) -> Optional[str]:
        """If symbol is a canonical key in the rename map, return it; else None."""
        rmap = self.read_rename_map(source)
        return symbol if symbol in rmap else None


    # ── reuse map ────────────────────────────────────────────────────

    def _reuse_map_path(self, source: str) -> Path:
        return self._source_dir(source) / "symbol_reuse.json"

    @staticmethod
    def _default_reuse_map() -> dict:
        ref = _pkg_resources.files("photondata") / "data" / "symbol_reuse.json"
        return json.loads(ref.read_text(encoding="utf-8"))

    def read_reuse_map(self, source: str) -> dict:
        cache_key = source
        cached = self._reuse_map_cache.get(cache_key)
        if cached is not None:
            return cached
        p = self._reuse_map_path(source)
        if p.exists():
            with open(p) as f:
                data = json.load(f)
        else:
            data = self._default_reuse_map()
        _validate_reuse_map(data)
        self._reuse_map_cache[cache_key] = data
        return data

    def write_reuse_map(self, source: str, data: dict):
        _validate_reuse_map(data)
        p = self._reuse_map_path(source)
        p.parent.mkdir(parents=True, exist_ok=True)
        with atomic_replace(p) as tmp:
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2, sort_keys=True)
                f.write("\n")
        self._reuse_map_cache.pop(source, None)


def _validate_reuse_map(data: dict):
    """Validate reuse map structure. Raises ValueError on problems."""
    if not isinstance(data, dict):
        raise ValueError("reuse map must be a JSON object")
    for sym, entry in data.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{sym}: entry must be a dict")
        cur = entry.get("current")
        if not isinstance(cur, dict) or "start" not in cur:
            raise ValueError(f"{sym}: 'current' must be a dict with 'start' key")
        if cur["start"] is None:
            raise ValueError(f"{sym}: current.start must not be None")
        try:
            cur_start = pd.Timestamp(cur["start"])
        except Exception:
            raise ValueError(f"{sym}: current.start '{cur['start']}' not parseable as date")
        priors = entry.get("prior")
        if not isinstance(priors, list):
            raise ValueError(f"{sym}: 'prior' must be a list")
        prev_end = None
        for i, p in enumerate(priors):
            if not isinstance(p, dict) or "end" not in p:
                raise ValueError(f"{sym} prior[{i}]: must be a dict with 'end' key")
            try:
                p_end = pd.Timestamp(p["end"])
            except Exception:
                raise ValueError(f"{sym} prior[{i}]: end '{p['end']}' not parseable as date")
            if prev_end is not None and p_end <= prev_end:
                raise ValueError(f"{sym} prior[{i}]: end {p['end']} not after prior[{i-1}].end {prev_end}")
            prev_end = p_end
        if priors:
            last_prior_end = pd.Timestamp(priors[-1]["end"])
            if last_prior_end >= cur_start:
                raise ValueError(
                    f"{sym}: prior[-1].end {priors[-1]['end']} must be before "
                    f"current.start {cur['start']}"
                )


def _validate_rename_map(data: dict):
    """Validate rename map structure. Raises ValueError on problems."""
    if not isinstance(data, dict):
        raise ValueError("rename map must be a JSON object")
    for canonical, segments in data.items():
        _validate_rename_chain(canonical, segments)


def _validate_rename_chain(canonical: str, segments) -> None:
    """Validate one canonical symbol's rename chain. Raises ValueError on problems."""
    if not isinstance(segments, list) or not segments:
        raise ValueError(f"{canonical}: segments must be a non-empty list")
    prev_end = None
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            raise ValueError(f"{canonical} segment {i}: must be an object")
        for key in ("ticker", "start", "end"):
            if key not in seg:
                raise ValueError(f"{canonical} segment {i}: missing key '{key}'")
        s = seg["start"]
        e = seg["end"]
        if s is not None and prev_end is not None:
            if pd.Timestamp(s) <= pd.Timestamp(prev_end):
                raise ValueError(
                    f"{canonical} segment {i}: start {s} overlaps with previous end {prev_end}"
                )
        prev_end = e
    if segments[-1]["ticker"] != canonical:
        raise ValueError(
            f"{canonical}: last segment ticker '{segments[-1]['ticker']}' "
            f"must equal canonical key '{canonical}'"
        )
