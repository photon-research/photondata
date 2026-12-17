"""FundamentalsStore — three-layer local cache for fundamental data.

Storage layout (per spec §3, additive to the per-source bar layout):

    {root}/{source}/fundamentals/
        raw/{SYMBOL}.json.gz                       latest full vendor payload
        raw_archive/{SYMBOL}/{fetch_date}_{d8}.json.gz  prior payloads (digest-gated)
        statements/{SYMBOL}.parquet                canonical long PIT table
        splits/{SYMBOL}.parquet                    split events (date, ratio)
        profile/{SYMBOL}.parquet                   current-only reference (one row)
    {root}/{source}/fundamentals_state.json (+ .lock)   OWN state, NOT state.json

The state file is deliberately separate from the bar ``state.json``: the bar
state schema is enumerated by ``FlexData.update()``/``rebuild_state()`` as
timeframe keys, so a ``fundamentals`` sibling there would be misparsed and
erased. Same lock + atomic-replace machinery, own file. Parquet writes go
through ``ParquetStore.write_parquet_atomic`` (zstd, atomic replace).

Single-writer assumption: this store targets a single-user local cache with
sequential downloads. Individual file writes are atomic (unique temp name +
``os.replace``), and the raw-payload digest gate re-syncs any torn multi-file
state on the next fetch, so no cross-file transactional manifest is kept. Two
processes writing the SAME symbol concurrently is out of scope; the
per-symbol ingest in the API serializes under the fundamentals state lock.
"""
import gzip
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

try:
    import fcntl
except Exception:  # pragma: no cover - non-posix fallback
    fcntl = None

from photondata.storage import ParquetStore, atomic_replace
from photondata.utils import log, sanitize_symbol

# Canonical statements schema (long format), spec §3.
STATEMENT_COLUMNS = [
    "field", "freq", "period_end", "vendor_filing_date", "available_date",
    "available_basis", "first_seen", "value", "currency",
]
_DATE_COLS = ("period_end", "vendor_filing_date", "available_date", "first_seen")
# Columns whose change (for an existing key) triggers a new append-only version.
_VERSION_KEY_COLS = ("value", "vendor_filing_date", "currency")
_ROW_KEY_COLS = ("field", "freq", "period_end")


class FundamentalsStore:
    def __init__(self, root, source: str = "eodhd", store: Optional[ParquetStore] = None):
        self.root = Path(root)
        self.source = source
        # Reuse the generic parquet primitive; instantiate our own store if the
        # caller did not pass one.
        self._pq = store or ParquetStore(self.root)
        # Reentrancy depth for the state lock so a caller can hold the lock
        # across a whole per-symbol ingest (F8) while inner get_state/set_state/
        # save_payload calls reuse it instead of deadlocking on a second flock.
        self._lock_depth = 0
        self._lock_file = None

    # ── directory layout ─────────────────────────────────────────────

    def _fund_dir(self) -> Path:
        return self.root / self.source / "fundamentals"

    def _raw_path(self, symbol: str) -> Path:
        return self._fund_dir() / "raw" / f"{sanitize_symbol(symbol)}.json.gz"

    def _archive_dir(self, symbol: str) -> Path:
        return self._fund_dir() / "raw_archive" / sanitize_symbol(symbol)

    def _statements_path(self, symbol: str) -> Path:
        return self._fund_dir() / "statements" / f"{sanitize_symbol(symbol)}.parquet"

    def _splits_path(self, symbol: str) -> Path:
        return self._fund_dir() / "splits" / f"{sanitize_symbol(symbol)}.parquet"

    def _profile_path(self, symbol: str) -> Path:
        return self._fund_dir() / "profile" / f"{sanitize_symbol(symbol)}.parquet"

    def _state_path(self) -> Path:
        return self.root / self.source / "fundamentals_state.json"

    def _state_lock_path(self) -> Path:
        return self.root / self.source / "fundamentals_state.lock"

    # ── raw payload cache (Layer 1) ──────────────────────────────────

    @staticmethod
    def _digest(payload: dict) -> str:
        """sha256 of a canonicalised JSON encoding (stable across key order)."""
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           default=str).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()

    @staticmethod
    def _write_json_gz(path: Path, payload: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_replace(path) as tmp:
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                json.dump(payload, f, default=str)

    @staticmethod
    def _read_json_gz(path: Path) -> dict:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _parse_archive_name(name: str) -> tuple[pd.Timestamp, int]:
        """Parse an archive filename into ``(fetch_date, seq)`` (F7).

        New form ``{fetch_date}_{seq:03d}_{digest8}.json.gz`` yields the fetch
        date and the integer sequence. Legacy ``{fetch_date}_{digest8}.json.gz``
        (no seq) yields ``seq=-1`` so pre-existing archives sort before newly
        sequenced ones within the same date and keep chronological rebuilds.
        """
        stem = name[: -len(".json.gz")] if name.endswith(".json.gz") else name
        parts = stem.split("_")
        seq = -1
        date_part = stem
        # Expect [date, seq, digest] for the new form; the middle token is the
        # zero-padded sequence when it parses as an int.
        if len(parts) >= 3 and parts[-2].isdigit():
            seq = int(parts[-2])
            date_part = "_".join(parts[:-2])
        else:
            date_part = "_".join(parts[:-1]) if len(parts) >= 2 else stem
        return pd.to_datetime(date_part, errors="coerce"), seq

    def save_payload(self, symbol: str, payload: dict, *, fetch_date) -> dict:
        """Digest-gated raw cache write.

        Compares the canonical sha256 against the recorded state digest. If
        unchanged returns ``{'changed': False, 'digest': ...}`` and writes
        nothing. If changed (or first fetch): archives the *previous* raw
        payload (if any) to
        ``raw_archive/{sym}/{prev_fetch_date}_{seq:03d}_{digest8}.json.gz``
        — the monotone ``seq`` (count of existing archives) makes the rebuild
        order well-defined even for same-day fetches — writes the new raw, and
        returns ``{'changed': True, 'digest': ...}``. State is NOT updated here;
        the caller owns state after a successful parse/upsert.
        """
        digest = self._digest(payload)
        prev = self.get_state(symbol) or {}
        prev_digest = prev.get("payload_digest")
        raw_path = self._raw_path(symbol)
        if prev_digest == f"sha256:{digest}" and raw_path.exists():
            return {"changed": False, "digest": f"sha256:{digest}"}
        # Archive the previous raw payload before overwriting, digest-gated.
        if raw_path.exists():
            arch_dir = self._archive_dir(symbol)
            prev_fetch = str(prev.get("last_fetched") or "unknown")
            prev_short = (prev_digest or "sha256:unknown").split(":")[-1][:8]
            # Monotone sequence: count of archives already present (F7). Makes
            # the rebuild order well-defined even when several same-day fetches
            # have digests that sort against fetch order.
            seq = len(list(arch_dir.glob("*.json.gz"))) if arch_dir.exists() else 0
            arch = arch_dir / f"{prev_fetch}_{seq:03d}_{prev_short}.json.gz"
            if not arch.exists():
                try:
                    prev_payload = self._read_json_gz(raw_path)
                    self._write_json_gz(arch, prev_payload)
                except Exception as e:  # pragma: no cover - defensive
                    log.warning("save_payload: could not archive prior raw for %s: %s",
                                symbol, e)
        self._write_json_gz(raw_path, payload)
        return {"changed": True, "digest": f"sha256:{digest}"}

    def iter_raw_snapshots(self, symbol: str) -> Iterator[tuple[pd.Timestamp, dict]]:
        """Yield ``(fetch_date, payload)`` chronologically: archived snapshots
        (oldest first) then the current raw payload.

        Enables a full Layer-2 rebuild without re-downloading. Archive fetch
        dates + sequence come from the ``{fetch_date}_{seq:03d}_{digest8}``
        filename (legacy ``{fetch_date}_{digest8}`` names, seq absent, sort last
        within their date via seq=-1→fallback); the current raw uses the
        recorded ``last_fetched`` (NaT if unknown).
        """
        arch_dir = self._archive_dir(symbol)
        snapshots: list[tuple[pd.Timestamp, int, Path]] = []
        if arch_dir.exists():
            for p in arch_dir.glob("*.json.gz"):
                ts, seq = self._parse_archive_name(p.name)
                snapshots.append((ts, seq, p))
        # Sort by (date, seq) so same-day fetches rebuild in fetch order even
        # when their digests sort differently (F7). Filename is the final tie
        # break for stability.
        snapshots.sort(key=lambda t: (t[0], t[1], t[2].name))
        for ts, _seq, p in snapshots:
            yield ts, self._read_json_gz(p)
        raw_path = self._raw_path(symbol)
        if raw_path.exists():
            st = self.get_state(symbol) or {}
            ts = pd.to_datetime(st.get("last_fetched"), errors="coerce")
            yield ts, self._read_json_gz(raw_path)

    # ── statements (Layer 2) ─────────────────────────────────────────

    @staticmethod
    def _normalize_statements(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in STATEMENT_COLUMNS:
            if col not in out.columns:
                out[col] = pd.NaT if col in _DATE_COLS else None
        for col in _DATE_COLS:
            out[col] = pd.to_datetime(out[col], errors="coerce")
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        for col in ("field", "freq", "available_basis", "currency"):
            out[col] = out[col].astype("object")
        return out[STATEMENT_COLUMNS]

    def upsert_statements(self, symbol: str, parsed: pd.DataFrame, *, first_seen) -> int:
        """Append-only versioning. Returns the number of new row-versions added.

        A re-fetch appends a new version for an existing ``(field, freq,
        period_end)`` only when ``(value, vendor_filing_date, currency)``
        changed; unchanged rows are not duplicated. Versions appended *after* a
        key was first observed get ``available_basis='observed'`` and
        ``available_date=first_seen`` (restatements never rewrite the past). The
        very first version of a key keeps the parse-assigned basis/date.
        """
        path = self._statements_path(symbol)
        with self._pq.file_lock(self.source, path):
            first_seen = pd.Timestamp(first_seen)
            parsed = self._normalize_statements(parsed)
            parsed = parsed.dropna(subset=["value"]).reset_index(drop=True)
            if parsed.empty:
                return 0

            existing = self.read_statements([symbol]).get(symbol)
            if existing is None or existing.empty:
                initial = parsed.copy()
                initial["first_seen"] = first_seen
                initial = self._normalize_statements(initial)
                self._pq.write_parquet_atomic(path, initial)
                return len(initial)

            existing = self._normalize_statements(existing)
            # Latest stored version per row key (by first_seen, tie-broken by order).
            existing_sorted = existing.sort_values("first_seen", kind="stable")
            latest = existing_sorted.groupby(list(_ROW_KEY_COLS), dropna=False).tail(1)
            latest_by_key = {
                (r.field, r.freq, r.period_end): r for r in latest.itertuples(index=False)
            }

            new_rows = []
            for row in parsed.itertuples(index=False):
                key = (row.field, row.freq, row.period_end)
                prior = latest_by_key.get(key)
                if prior is None:
                    # New key never seen before → keep parse-assigned basis/date.
                    rec = {c: getattr(row, c) for c in STATEMENT_COLUMNS}
                    rec["first_seen"] = first_seen
                    new_rows.append(rec)
                    continue
                changed = (
                    not _values_equal(row.value, prior.value)
                    or not _dates_equal(row.vendor_filing_date, prior.vendor_filing_date)
                    or not _values_equal(row.currency, prior.currency)
                )
                if not changed:
                    continue
                # A revision of a previously observed key → observed basis.
                rec = {c: getattr(row, c) for c in STATEMENT_COLUMNS}
                rec["available_basis"] = "observed"
                rec["available_date"] = first_seen
                rec["first_seen"] = first_seen
                new_rows.append(rec)

            if not new_rows:
                return 0
            appended = self._normalize_statements(pd.DataFrame(new_rows))
            combined = pd.concat([existing, appended], ignore_index=True)
            combined = self._normalize_statements(combined)
            self._pq.write_parquet_atomic(path, combined)
            return len(appended)

    def read_statements(self, symbols) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for sym in _as_list(symbols):
            p = self._statements_path(sym)
            if not p.exists():
                out[sym] = pd.DataFrame(columns=STATEMENT_COLUMNS)
                continue
            out[sym] = self._normalize_statements(pd.read_parquet(p))
        return out

    # ── splits ───────────────────────────────────────────────────────

    def write_splits(self, symbol: str, df: pd.DataFrame):
        if df is None or df.empty:
            return
        out = df.copy()
        if "date" in out.columns:
            out["date"] = pd.to_datetime(out["date"], errors="coerce")
        self._pq.write_parquet_atomic(self._splits_path(symbol), out)

    def read_splits(self, symbol: str) -> pd.DataFrame:
        p = self._splits_path(symbol)
        if not p.exists():
            return pd.DataFrame(columns=["date", "ratio"])
        out = pd.read_parquet(p)
        if "date" in out.columns:
            out["date"] = pd.to_datetime(out["date"], errors="coerce")
        return out

    # ── profile (current-only reference) ─────────────────────────────

    def write_profile(self, symbol: str, df: pd.DataFrame):
        if df is None or df.empty:
            return
        self._pq.write_parquet_atomic(self._profile_path(symbol), df.copy())

    def read_profiles(self, symbols) -> pd.DataFrame:
        frames = []
        for sym in _as_list(symbols):
            p = self._profile_path(sym)
            if p.exists():
                frames.append(pd.read_parquet(p))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    # ── state (own file, mirrors ParquetStore locking) ───────────────

    @contextmanager
    def _state_lock(self):
        """Reentrant exclusive lock on the fundamentals state file.

        Nesting is safe within one instance: the outermost entry acquires the
        flock, inner entries just bump a depth counter (a second ``flock`` on a
        fresh fd of the same file would deadlock). This lets a whole per-symbol
        ingest hold the lock (F8) while inner state helpers reuse it.
        """
        if self._lock_depth > 0:
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
            return
        lock_path = self._state_lock_path()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a+") as lockf:
            if fcntl is not None:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
            self._lock_file = lockf
            self._lock_depth = 1
            try:
                yield
            finally:
                self._lock_depth = 0
                self._lock_file = None
                if fcntl is not None:
                    fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)

    # Public alias so the API layer can wrap a whole per-symbol ingest in the
    # same reentrant lock (F8).
    def state_lock(self):
        return self._state_lock()

    def _read_state_unlocked(self) -> dict:
        p = self._state_path()
        if not p.exists():
            return {}
        try:
            with open(p) as f:
                return json.load(f) or {}
        except Exception as e:
            log.warning("fundamentals_state.json read failed for %s (%s); returning empty",
                        self.source, e)
            return {}

    def _write_state_unlocked(self, state: dict):
        p = self._state_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with atomic_replace(p) as tmp:
            with open(tmp, "w") as f:
                json.dump(state, f, indent=2, default=str)

    def read_state(self) -> dict:
        with self._state_lock():
            return self._read_state_unlocked()

    def get_state(self, symbol: str) -> Optional[dict]:
        with self._state_lock():
            return self._read_state_unlocked().get(symbol)

    def set_state(self, symbol: str, entry: dict):
        with self._state_lock():
            state = self._read_state_unlocked()
            state[symbol] = entry
            self._write_state_unlocked(state)

    # ── deletion (fundamentals only) ─────────────────────────────────

    def clear(self, symbols=None):
        """Delete fundamentals data. ``symbols=None`` wipes all fundamentals
        subtrees + state for this source; otherwise only the given symbols.

        This is the ONLY path allowed to delete fundamentals data; bar
        ``FlexData.clear()`` preserves it.
        """
        import shutil
        if symbols is None:
            fdir = self._fund_dir()
            if fdir.exists():
                shutil.rmtree(fdir)
            for p in (self._state_path(), self._state_lock_path()):
                if p.exists():
                    p.unlink()
            return
        syms = _as_list(symbols)
        for sym in syms:
            for p in (self._raw_path(sym), self._statements_path(sym),
                      self._splits_path(sym), self._profile_path(sym)):
                if p.exists():
                    p.unlink()
            adir = self._archive_dir(sym)
            if adir.exists():
                shutil.rmtree(adir)
        with self._state_lock():
            state = self._read_state_unlocked()
            for sym in syms:
                state.pop(sym, None)
            self._write_state_unlocked(state)

    def list_symbols(self) -> list[str]:
        d = self._fund_dir() / "statements"
        if not d.exists():
            return []
        return sorted(p.name[: -len(".parquet")] for p in d.glob("*.parquet"))


# ── helpers ──────────────────────────────────────────────────────────

def _as_list(symbols) -> list[str]:
    if symbols is None:
        return []
    if isinstance(symbols, str):
        return [symbols]
    return list(symbols)


def _values_equal(a, b) -> bool:
    """NaN-aware equality for scalar value/currency comparisons."""
    a_na = a is None or (isinstance(a, float) and pd.isna(a)) or (pd.api.types.is_scalar(a) and pd.isna(a))
    b_na = b is None or (isinstance(b, float) and pd.isna(b)) or (pd.api.types.is_scalar(b) and pd.isna(b))
    if a_na and b_na:
        return True
    if a_na or b_na:
        return False
    if isinstance(a, float) or isinstance(b, float):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return a == b
    return a == b


def _dates_equal(a, b) -> bool:
    a = pd.Timestamp(a) if a is not None and not pd.isna(a) else pd.NaT
    b = pd.Timestamp(b) if b is not None and not pd.isna(b) else pd.NaT
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    return a == b
