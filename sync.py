"""The nightly sync: keep a listed set of datasets current and record one cutoff each.

One generic command (``photondata sync``) walks a small kept list and calls the verbs that already
exist (``refresh_adjusted``, ``update``, ``update_futures``, ``update_crypto``, ``update_datasets``).
Nothing here downloads; this module holds the list, the per-dataset cutoff manifest, the one-run-at-a-time
lock and the run window.

The cutoff manifest lives at ``<root>/_sync/<dataset>.json`` and is written **last**, only after every
symbol file of the run is in place, so a cutoff never points at half-written data. It says:

    complete_through   the time every listed symbol is filled to, except the named stragglers
    stragglers         symbols short of the cutoff (a delisted name, a symbol the vendor refused)
    adjust_version     the day the adjusted history was last recomputed; a cutoff alone cannot pin it
    content_token      a digest of the per-symbol (stored end, rows) taken from ``state.json``
    symbols, run_id, started_at, finished_at

A run is repeatable only when ``complete_through`` **and** ``adjust_version`` match: a vendor
restatement moves the second one, which makes it a new run rather than the same one.

Reads do not change unless a reader asks: ``fd.get(..., cutoff=...)`` is opt-in, and the live and paper
paths never pass it.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from photondata.storage import ParquetStore, atomic_replace
from photondata.utils import (exclude_sync_conflict_artifacts, is_sync_conflict_artifact, log)

MANIFEST_DIR = "_sync"
LIST_FILENAME = "sync.json"

class SyncListError(ValueError):
    """The kept list is malformed."""


class TooManyStragglers(RuntimeError):
    """More symbols are short of the cutoff than the dataset allows; the old cutoff stands."""


class CutoffWentBackwards(RuntimeError):
    """A run tried to publish a cutoff older than the one already recorded."""


class NotCertified(RuntimeError):
    """The read's inputs are outside what this dataset's cutoff certifies."""


class NoCutoff(RuntimeError):
    """A certified read asked for a dataset that has never published a cutoff."""


class SharedAdjustedLane(RuntimeError):
    """This dataset's adjusted lane belongs to the live prep; the sync may only check it."""


def straggler_limit(owed: int, share: float) -> int:
    """How many of ``owed`` symbols may be short of the cutoff.

    No floor: a floor of five would let three of four required symbols lag while the cutoff still
    advanced. And never the whole roster, so a one-symbol dataset with nothing stored cannot certify
    itself on ``ceil(0.01 x 1) == 1``.
    """
    return max(0, min(math.ceil(float(share) * int(owed)), int(owed) - 1))


@dataclass(frozen=True)
class SyncEntry:
    """One kept dataset."""

    name: str
    source: str
    timeframes: tuple[str, ...] = ("1d",)
    market: Optional[str] = None
    tables: tuple[str, ...] = ()          # catalog dataset names (funding, mark_1h, ...)
    symbols: tuple[str, ...] = ()         # an explicit roster; futures have products, not a listing
    straggler_share: float = 0.01
    # True when a trading system reads this source's adjusted data. Its own updater refreshes
    # that data. Sync checks and reports the day stamp so the updater can still run.
    live_adjusted_lane: bool = False

    def straggler_limit(self, symbols: int) -> int:
        """How many symbols may be short of the cutoff."""
        return straggler_limit(symbols, self.straggler_share)


# A separate updater writes adjusted files and day stamps for these sources. Sync checks both.
SHARED_LIVE_SOURCES = ("alpaca",)

DEFAULT_LIST: tuple[SyncEntry, ...] = (
    SyncEntry(name="stocks_daily", source="alpaca", timeframes=("1d",), live_adjusted_lane=True),
    # Roots, not Databento continuous symbols: the store keys futures by root and
    # sessions.resolve_db_symbol builds ES.n.0 inside the connector. 1m is the only lane
    # update_futures records in state; the daily lane is rebuilt from it in the same pass.
    SyncEntry(name="futures_daily", source="databento/futures", timeframes=("1m",), market="futures",
              symbols=("ES", "NQ", "CL", "GC", "HG")),
    # DECISIONS 309: the five-minute tables are in (about 850 MB a month of the ~1 GB total).
    # metrics_1h is a view of metrics_5m's files and has no updater of its own, so it is not listed.
    SyncEntry(name="crypto_daily", source="binance/crypto", timeframes=("1d", "1h", "5m"),
              market="crypto",
              tables=("mark_1h", "premium_1h", "funding", "metrics_5m", "market_cap_1d")),
)

_FIELDS = frozenset(SyncEntry.__dataclass_fields__)


def load_list(root) -> tuple[SyncEntry, ...]:
    """The kept list from ``<root>/sync.json``, else the built-in defaults."""
    path = Path(root).expanduser() / LIST_FILENAME
    if not path.exists():
        return DEFAULT_LIST
    try:
        raw = json.loads(path.read_text())
    except ValueError as exc:
        raise SyncListError(f"{path} is not valid JSON: {exc}") from exc
    rows = raw.get("datasets") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise SyncListError(f"{path} must hold a non-empty 'datasets' list")
    entries = []
    for row in rows:
        if not isinstance(row, dict):
            raise SyncListError(f"{path}: every dataset must be an object, got {type(row).__name__}")
        unknown = set(row) - _FIELDS
        if unknown:
            raise SyncListError(f"{path}: unknown dataset keys {sorted(unknown)}")
        for required in ("name", "source"):
            if not row.get(required):
                raise SyncListError(f"{path}: every dataset needs a {required!r}")
        name = str(row["name"])
        if name != Path(name).name or name in (".", "..") or name.startswith("."):
            raise SyncListError(f"{path}: a dataset name is a file name, not a path: {name!r}")
        for key in ("timeframes", "tables", "symbols"):
            if key in row and isinstance(row[key], str):
                raise SyncListError(f"{path}: {key} must be a list, not the string {row[key]!r}")
        share = float(row.get("straggler_share", 0.01))
        if not 0.0 <= share < 1.0:
            raise SyncListError(f"{path}: straggler_share must be in [0, 1), got {share}")
        source = str(row["source"])
        if (source.split("/", 1)[0] in SHARED_LIVE_SOURCES
                and not bool(row.get("live_adjusted_lane", False))):
            # REVIEW-1129, class C: without this the entry reaches the normal update path, which
            # writes the very adjusted files live and paper read.
            raise SyncListError(
                f"{path}: {name!r} is on {source}, which the live stack reads, so it must set "
                f"live_adjusted_lane: true. That lane is certified here, never written.")
        entries.append(SyncEntry(
            name=str(row["name"]), source=str(row["source"]),
            timeframes=tuple(row.get("timeframes") or ("1d",)),
            market=row.get("market"), tables=tuple(row.get("tables") or ()),
            symbols=tuple(row.get("symbols") or ()),
            straggler_share=float(row.get("straggler_share", 0.01)),
            live_adjusted_lane=bool(row.get("live_adjusted_lane", False)),
        ))
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        raise SyncListError(f"{path}: dataset names must be unique, got {names}")
    # Locks follow the dataset name, so two datasets over one source and timeframe would write the
    # same files under different locks.
    claims: dict[tuple, str] = {}
    for entry in entries:
        for timeframe in entry.timeframes:
            claim = (entry.source, timeframe)
            if claim in claims:
                raise SyncListError(
                    f"{path}: {entry.name!r} and {claims[claim]!r} both claim {entry.source} "
                    f"{timeframe}; one dataset owns a source and timeframe")
            claims[claim] = entry.name
    return tuple(entries)


# ── the universe keeps the dead ──────────────────────────────────────

def kept_universe(root, *, source: str, timeframe: str, listed: Iterable[str]) -> list[str]:
    """Every symbol already stored, plus the vendor's listing.

    The vendor listing is active-only for every source but EODHD (``core.download_all`` refuses
    ``symbol_status`` elsewhere), so the listing alone would quietly drop delisted names and give a
    survivorship-biased universe. Stored symbols are discovered with ``ParquetStore.list_symbols``,
    which already leaves Syncthing ``.sync-conflict-*`` artifacts out.
    """
    store = ParquetStore(Path(root).expanduser())
    stored: set[str] = set()
    for tf, adjusted in store._resolve_adj_variants(source, timeframe, None):
        stored.update(store.list_symbols(source, tf, adjusted))
    # Names keep the spelling the store and the vendor use. Upper-casing would break every source
    # whose tickers are case-sensitive or suffixed, and the store looks a symbol up by its own name.
    names = {str(symbol).strip() for symbol in stored}
    names |= {str(symbol).strip() for symbol in listed if str(symbol).strip()}
    return sorted(names)


# ── the cutoff manifest ──────────────────────────────────────────────

def _read_state(store: ParquetStore, source: str) -> dict:
    """``state.json`` without taking the writer lock, so a read-only replica can be verified.
    ``ParquetStore.read_state`` opens ``state.lock`` for append; ``coverage.py`` reads it the same way."""
    path = store._state_path(source)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def content_token(symbols: dict) -> str:
    """A digest of the per-symbol (stored end, rows) pairs: the cheap identity of a stored copy.

    Taken from ``state.json``, which the updaters already write, so publishing a cutoff never has to
    read the parquet files again (the crypto 5-minute tables alone are over 7 GB).
    """
    rows = [[str(name), str(end), int(count)] for name, (end, count) in sorted(symbols.items())]
    payload = json.dumps(rows, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_path(root, dataset: str) -> Path:
    return Path(root).expanduser() / MANIFEST_DIR / f"{dataset}.json"


def read_manifest(root, dataset: str) -> Optional[dict]:
    path = manifest_path(root, dataset)
    if not path.exists():
        return None
    try:
        manifest = json.loads(path.read_text())
    except ValueError as exc:
        log.warning("sync manifest %s is unreadable (%s); treating the dataset as having no cutoff", path, exc)
        return None
    return manifest if isinstance(manifest, dict) else None


def cutoff(root, dataset: str) -> Optional[pd.Timestamp]:
    """The time this dataset is complete up to, or None when it has never been synced."""
    manifest = read_manifest(root, dataset)
    if not manifest or not manifest.get("complete_through"):
        return None
    return pd.Timestamp(manifest["complete_through"])


def straggler_list(root, dataset: str) -> list[str]:
    manifest = read_manifest(root, dataset) or {}
    return list(manifest.get("stragglers") or ())


def publish(root, dataset: str, *, complete_through, symbols: dict, stragglers: Iterable[str],
            tokens: dict, holes: Iterable[str] = (), retired: Iterable[str] = (),
            expected: Optional[int] = None, source: Optional[str] = None,
            timeframes: Iterable[str] = (), tables: Optional[dict] = None,
            run_id: str, started_at=None, finished_at=None,
            straggler_share: float = 0.01) -> Path:
    """Install the dataset's cutoff manifest, the last step of a run.

    Refuses to publish, leaving the previous cutoff in place, when too many symbols are short of the
    cutoff or when the cutoff would move backwards.

    ``tables`` names each catalog table this cutoff also covers, with the newest record it holds, so
    a reader can see a table's own lag; a table behind its freshness arrives here as a straggler and
    counts in the same share as the symbols, because it is one more thing the dataset owes.

    ``tokens`` names every mutable input the cutoff depends on, so a reader can tell that the stored copy
    has moved since the cutoff was published: the per-symbol ends digest, the source's
    ``adj_refreshed_date`` (a vendor restatement rewrites history in place), and, for futures, the rolls
    file. ``holes`` names symbols with a gap inside the span: reaching the cutoff is not the same as being
    complete up to it.
    """
    short = sorted({str(name) for name in stragglers})
    covered_tables = {str(key): (None if value is None else str(value))
                      for key, value in dict(tables or {}).items()}
    owed = (len(symbols) if expected is None else int(expected)) + len(covered_tables)
    limit = straggler_limit(owed, straggler_share)
    if len(short) > limit:
        raise TooManyStragglers(
            f"{dataset}: {len(short)} of {owed} symbols owed data are short of {complete_through}, "
            f"over the limit of {limit}; the cutoff stays where it was")
    target = pd.Timestamp(complete_through)
    previous = cutoff(root, dataset)
    if previous is not None and target < previous:
        raise CutoffWentBackwards(
            f"{dataset}: refusing to move the cutoff back from {previous.isoformat()} to {target.isoformat()}")
    now = pd.Timestamp.now(tz="UTC")
    manifest = {
        "dataset": dataset,
        "complete_through": target.isoformat(),
        "stragglers": short,
        "holes": sorted({str(name) for name in holes}),
        "retired": sorted({str(name) for name in retired}),
        "expected": owed,
        # The inputs this cutoff covers, so it cannot be used to certify another source or timeframe.
        "source": source,
        "timeframes": list(timeframes),
        "tables": covered_tables,
        "tokens": {str(key): str(value) for key, value in dict(tokens).items()},
        "symbols": len(symbols),
        "run_id": str(run_id),
        "started_at": pd.Timestamp(started_at or now).isoformat(),
        "finished_at": pd.Timestamp(finished_at or now).isoformat(),
    }
    path = manifest_path(root, dataset)
    with atomic_replace(path) as tmp:
        Path(tmp).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def moved_tokens(root, dataset: str, current: dict, *, manifest: Optional[dict] = None) -> list[str]:
    """The recorded tokens this store does not match: the copy moved, or was never the certified one.

    Every recorded token is compared, so a token that has gone missing counts as moved. ``manifest``
    lets a caller pass the manifest it already read, so a publish between two reads cannot produce an
    old run id with a clean verdict.
    """
    recorded = ((manifest if manifest is not None else read_manifest(root, dataset)) or {}).get("tokens") or {}
    now = dict(current)
    return sorted(key for key, value in recorded.items() if str(now.get(key)) != str(value))


def state_token(root, source: str, *, timeframe: str, symbols: Iterable[str] = ()) -> str:
    """``content_token`` over the per-symbol ends and row counts recorded in a source's ``state.json``."""
    store = ParquetStore(Path(root).expanduser())
    state = _read_state(store, source)
    keys = exclude_sync_conflict_artifacts(state, context=f"sync token for {source}")
    wanted = {str(name).strip() for name in symbols} or None
    ends = {}
    for name in keys:
        lanes = state.get(name)
        if wanted is not None and str(name).strip() not in wanted:
            continue
        lane = (lanes or {}).get(timeframe) or {}
        entry = lane.get("adjusted") or lane.get("raw") or {}
        if entry.get("end"):
            ends[str(name)] = (str(entry["end"]), int(entry.get("rows") or 0))
    return content_token(ends)


# ── one run at a time ────────────────────────────────────────────────

@contextmanager
def run_lock(root, dataset: str):
    """Yield True when this run holds the dataset, False when another run already does.

    A second run stands down instead of waiting: two syncs of one dataset would fight over the same
    symbol files and could publish a cutoff for a half-finished pass.
    """
    path = Path(root).expanduser() / MANIFEST_DIR / f"{dataset}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            log.warning("sync %s is already running elsewhere; standing down", dataset)
            yield False
            return
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(f"{os.getpid()} {pd.Timestamp.now(tz='UTC').isoformat()}\n")
            handle.flush()
            yield True
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


# ── the roster ───────────────────────────────────────────────────────

def roster(root, entry: SyncEntry, *, listed: Iterable[str]) -> tuple[list[str], list[str]]:
    """(expected, retired) for a dataset.

    ``expected`` is what the vendor lists as trading: those symbols owe data up to the cutoff.
    ``retired`` is stored but unlisted, which is the vendor saying the instrument does not trade. A
    retired name never counts against the cutoff; a read of one still warns that its history ends
    early. This is the best delisting signal the store has without another vendor, and it is a vendor
    statement rather than a silence heuristic.
    """
    listed_names = {str(name).strip() for name in listed if str(name).strip()}
    stored = set(kept_universe(root, source=entry.source, timeframe=entry.timeframes[0], listed=()))
    return sorted(listed_names), sorted(stored - listed_names)


def lane_ends(root, entry: SyncEntry, timeframe: str) -> dict:
    """{symbol: (stored end, rows)} for one timeframe, from ``state.json``."""
    store = ParquetStore(Path(root).expanduser())
    state = _read_state(store, entry.source)
    out = {}
    for name in exclude_sync_conflict_artifacts(state, context=f"sync ends for {entry.source}"):
        lane = (state.get(name) or {}).get(timeframe) or {}
        found = lane.get("adjusted") or lane.get("raw") or {}
        if found.get("end"):
            out[str(name)] = (str(found["end"]), int(found.get("rows") or 0))
    return out


def late_lanes(root, entry: SyncEntry, *, expected: Iterable[str],
               target: pd.Timestamp) -> tuple[list[str], list[str]]:
    """(one problem per advertised timeframe past the first that lags, names with no lane at all).

    Certifying on the first timeframe alone would let a stale crypto 1h lane publish under a current
    daily cutoff, so a lane that EXISTS and lags is a fault.

    A name the store has never held in that timeframe is not that fault, it is a new listing
    (REVIEW-1129 2026-12-10). It comes back as a straggler instead: the straggler share still bounds
    how many a cutoff tolerates, the dataset names it where a person reads it, and one new contract no
    longer throws a night away. It would otherwise be silent as well as fatal, because the incremental
    updater reports a symbol it skipped for having no lane as a success.
    """
    problems, no_lane = [], set()
    for timeframe in entry.timeframes[1:]:
        ends = lane_ends(root, entry, timeframe)
        missing = sorted(name for name in expected if name not in ends)
        no_lane.update(missing)
        short = sorted(name for name in expected
                       if name in ends and pd.Timestamp(ends[name][0]) < target)
        if short:
            named = ", ".join(short[:5]) + (f" (+{len(short) - 5} more)" if len(short) > 5 else "")
            problems.append(f"the {timeframe} lane is short of {target.date()} for "
                            f"{len(short)} symbols: {named}")
    return problems, sorted(no_lane)


def stored_ends(root, entry: SyncEntry) -> dict:
    """{symbol: (stored end, rows)} for the dataset's first timeframe, from ``state.json``."""
    store = ParquetStore(Path(root).expanduser())
    state = _read_state(store, entry.source)
    out = {}
    for name in exclude_sync_conflict_artifacts(state, context=f"sync ends for {entry.source}"):
        lane = (state.get(name) or {}).get(entry.timeframes[0]) or {}
        found = lane.get("adjusted") or lane.get("raw") or {}
        if found.get("end"):
            out[str(name)] = (str(found["end"]), int(found.get("rows") or 0))
    return out


def target_time(entry: SyncEntry, *, now=None) -> pd.Timestamp:
    """The time this dataset can be complete up to: the last closed session, or the last complete UTC day."""
    moment = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    if moment.tzinfo is None:
        moment = moment.tz_localize("UTC")
    if entry.market in ("crypto", "crypto-spot"):
        return moment.tz_convert("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    from photondata.sessions import last_closed_us_equity_session

    return pd.Timestamp(last_closed_us_equity_session(moment)).normalize()


def holes_in(root, entry: SyncEntry, *, symbols: Iterable[str]) -> list[str]:
    """Symbols with a gap inside their stored span, from the coverage report that already exists."""
    from photondata.coverage import coverage_report

    wanted = sorted({str(name) for name in symbols})
    if not wanted:
        return []
    report = coverage_report(root, sources=[entry.source], symbols=wanted,
                             timeframe=entry.timeframes[0])
    if report.empty:
        return []
    gappy = report[(report["missing_days"] > 0) | (report["missing_ranges"].astype(bool))]
    return sorted(str(name) for name in gappy["symbol"])


# ── one run ──────────────────────────────────────────────────────────

def _client(root):   # pragma: no cover - the live object; tests pass their own
    import photondata as fd

    return fd.open(root)


def _listing(client, entry: SyncEntry) -> list[str]:
    """What this dataset owes data for: its explicit roster, else what the vendor lists as trading.

    Never "everything stored": the store keeps delisted names for ever, so that roster would make every
    dead name a straggler and no run could certify anything.
    """
    if entry.symbols:
        return list(entry.symbols)
    if entry.market in ("crypto", "crypto-spot"):
        trading = trading_contracts(client.path)
        # Binance Vision lists every contract it ever archived, delisted ones included, so the
        # archive's listing is a history, not an obligation.
        return trading if trading else list(client.crypto_symbols())
    listed = client._get_connector(entry.source).list_symbols()
    return sorted({str(row["symbol"]).strip() if isinstance(row, dict) else str(row).strip()
                   for row in listed} - {""})


class OutOfTime(RuntimeError):
    """The night's time is spent; the run stopped between batches."""


def _out_of_time(entry: SyncEntry, deadline, clock, step: str) -> None:
    if deadline is None:
        return
    now = pd.Timestamp((clock or (lambda: pd.Timestamp.now(tz="UTC")))())
    if now >= pd.Timestamp(deadline):
        raise OutOfTime(f"{entry.name} ran out of time before {step}; nothing is certified")


def _batches(symbols: list[str], size: Optional[int]) -> list[list[str]]:
    if not size or size <= 0 or len(symbols) <= size:
        return [symbols]
    return [symbols[i:i + size] for i in range(0, len(symbols), size)]


#: The crypto roster's contract family. REVIEW-1129 2026-12-09 19:17: Binance's USDT-M futures
#: endpoint lists three other families in the same ``specs`` snapshot, and all of them reached the
#: roster: ``TRADIFI_PERPETUAL`` tokenised equities, commodities and FX (255 names on 12-09),
#: ``CURRENT_QUARTER``/``NEXT_QUARTER`` dated futures, and USDC-margined copies of the same coins.
#: A name the store has never held cannot reach the cutoff, so those families held the crypto cutoff
#: back for good: 138 of 826 roster names were short against a 1% straggler share.
CRYPTO_CONTRACT_TYPE = "PERPETUAL"
#: USDT-margined, by the suffix the venue names them with. The margin asset is not in ``specs``, and
#: the same endpoint serves both margins, so the suffix is the only statement of it the store has.
CRYPTO_MARGIN_SUFFIX = "USDT"


def trading_contracts(root) -> list[str]:
    """The active crypto roster from the store: USDT-margined perpetuals the venue lists as TRADING.

    The ``specs`` catalog dataset is an exchangeInfo change log the nightly run already refreshes, so
    this needs no vendor call. A dropped family is not deleted: whatever is stored becomes ``retired``
    in ``roster``, so it keeps its history and its reads still warn, it just stops owing data.
    """
    from photondata import datasets as ds

    out = []
    for symbol in ds.stored_symbols(root, "specs"):
        if not str(symbol).endswith(CRYPTO_MARGIN_SUFFIX):
            continue
        try:
            frame = pd.read_parquet(ds._path(root, "specs", symbol),
                                    columns=["time", "status", "contract_type"])
        except (OSError, ValueError, KeyError):
            continue
        rows = frame.dropna(subset=["status"]).sort_values("time")
        if rows.empty:
            continue
        newest = rows.iloc[-1]
        if (str(newest["status"]).upper() == "TRADING"
                and str(newest["contract_type"]).upper() == CRYPTO_CONTRACT_TYPE):
            out.append(str(symbol))
    return sorted(out)


def _update(client, entry: SyncEntry, symbols: list[str], *, batch_size=None, deadline=None,
            clock=None) -> list[dict]:
    """Call the verbs that already exist for this dataset's market.

    A ``live_adjusted_lane`` dataset calls nothing at all. ``update()`` writes the adjusted files that
    live and paper read, and a live read or the live prep's own ``refresh_adjusted`` can overlap those
    writes, so for that lane this run only certifies what its owner has already produced.

    The night's spend is bounded by the clock, checked between symbol batches. Counting vendor requests
    instead would mean hooking the connectors, which the live stack shares.
    """
    def out_of_time(step: str) -> None:
        _out_of_time(entry, deadline, clock, step)

    out = []
    if entry.live_adjusted_lane:
        return out
    if entry.market in ("crypto", "crypto-spot"):
        # The specs snapshot first, so the catalog tables are cut at tonight's delivery dates, exactly
        # as code/ops/flexdata_datasets_nightly does. ccxt=False keeps the run off the live API, whose
        # ban file is shared with the live stack.
        out_of_time("the specs snapshot")
        out.append(client.update_dataset("specs"))
        from photondata.datasets import deliveries_from_specs

        try:
            deliveries = deliveries_from_specs(client.path)
        except Exception as exc:
            log.warning("sync %s: delivery dates unavailable (%s); updating without new cuts", entry.name, exc)
            deliveries = None
        for timeframe in entry.timeframes:
            for batch in _batches(symbols, batch_size):
                out_of_time(f"the {timeframe} batch after {len(out)} calls")
                out.append(client.update_crypto(batch, timeframe=timeframe, ccxt=False,
                                                deliveries=deliveries))
        # One table per call, so the clock reaches inside the pass. update_datasets is a loop over
        # independent rows, and the 5-minute metrics table alone is over 7 GB: a single call for all
        # of them could not be stopped, and an overrun still held the dataset at the next timer.
        for table in entry.tables:
            out_of_time(f"the {table} table")
            out.append(client.update_datasets(names=[table], deliveries=deliveries))
        return out
    if entry.market == "futures":
        out_of_time("the futures update")
        out.append(client.update_futures(symbols or None))
        return out
    for timeframe in entry.timeframes:
        for batch in _batches(symbols, batch_size):
            out_of_time(f"the {timeframe} batch after {len(out)} calls")
            out.append(client.update(batch, timeframe=timeframe, source=entry.source))
    return out


def update_failures(results: Iterable) -> tuple[list[str], list[str]]:
    """What the updaters reported, split into what stops the night and which symbols merely failed.

    The real ones return {'failed': n} or {'error': ...}; they do not raise. ``update_datasets``
    nests one result per catalog table, so that shape is unwrapped too.

    A failure the updater NAMES does not stop the dataset: that symbol's own stored end decides
    whether it is short of the cutoff, and the straggler share already bounds how many may be. Two
    delisted Binance tickers with no archive at all (ANTUSDT, NUUSDT) would otherwise have held
    ``crypto_daily`` back every night for good. A failure with no name, and any updater-level error,
    stays fatal: nothing says which symbols those were, so nothing can decide they are stragglers.
    """
    problems, named = [], []
    for result in results:
        if not isinstance(result, dict):
            continue
        nested = {key: value for key, value in result.items() if isinstance(value, dict)}
        if nested and not {"success", "failed", "error", "written"} & set(result):
            for name, inner in nested.items():
                inner_problems, inner_named = update_failures([inner])
                problems += [f"{name}: {problem}" for problem in inner_problems]
                named += inner_named
            continue
        if result.get("error"):
            problems.append(str(result["error"]))
        failed = int(result.get("failed") or 0)
        if failed:
            symbols = [str(name) for name in (result.get("failed_symbols") or ())]
            if len(symbols) >= failed:
                named += symbols
                continue
            shown = ", ".join(symbols[:5])
            problems.append(f"{failed} symbols failed" + (f" ({shown})" if shown else ""))
    return problems, sorted(set(named))


def table_ends(root, entry: SyncEntry, *, today=None) -> tuple[dict, list[str]]:
    """({table: its newest stored record end, or None}, the tables behind their own freshness).

    The cutoff covers a dataset's catalog tables as well as its bar lanes, so a backtest cannot read
    funding weeks stale under a current cutoff without a word. Each table is judged on ITS OWN
    freshness, taken from its catalog row: funding is published a month at a time, so the end of the
    last complete month is current for it, while ``mark_1h`` owes yesterday. Measuring every table
    against the dataset's bar target instead would mark funding behind on every day of the month.
    """
    if not entry.tables:
        return {}, []
    from photondata import datasets as catalog

    rows = {row.name: row for row in catalog.CATALOG}
    stored = {row["name"]: row.get("last") for row in catalog.datasets(root)}
    ends, behind = {}, []
    for name in entry.tables:
        last = stored.get(name)
        ends[name] = None if last is None else str(last)
        row = rows.get(name)
        if last is None or row is None:
            behind.append(name)
            continue
        if catalog._record_day(row, pd.Timestamp(last)).date() < catalog.freshness_target(row, today):
            behind.append(name)
    return ends, sorted(behind)


def _free_bytes(root) -> int:
    stats = os.statvfs(str(Path(root).expanduser()))
    return stats.f_bavail * stats.f_frsize


def _adjusted_lane_problems(root, entry: SyncEntry, target: pd.Timestamp) -> list[str]:
    """A shared adjusted lane is the live prep's job; the sync only says whether it is current."""
    if not entry.live_adjusted_lane:
        return []
    meta = ParquetStore(Path(root).expanduser()).read_meta(entry.source)
    stamp = meta.get("adj_refreshed_date")
    if not stamp:
        return [f"{entry.source} has no adjusted-refresh stamp; the live prep has never run here"]
    problems = []
    if pd.Timestamp(stamp) < target:
        problems.append(f"{entry.source} adjusted data is stamped {stamp}, behind {target.date()}; "
                        f"the live prep owns that refresh")
    pending = sorted(meta.get("adj_refresh_failed_symbols") or ())
    if pending:
        named = ", ".join(pending[:5]) + (f" (+{len(pending) - 5} more)" if len(pending) > 5 else "")
        problems.append(f"{entry.source}'s adjusted pass could not refresh {len(pending)} symbols: {named}")
    return problems


def files_token(root, entry: SyncEntry) -> str:
    """A digest of every certified bar file's name and size, from the directory listing alone.

    State metadata can replicate ahead of the bars, and a price correction keeps the same stored end,
    so a token over state alone would call an unfinished or rewritten copy ready. Size is stable across
    machines, where mtime is not, and no parquet is parsed.
    """
    store = ParquetStore(Path(root).expanduser())
    rows = []
    for timeframe in entry.timeframes:
        for tf, adjusted in store._resolve_adj_variants(entry.source, timeframe, None):
            directory = store._bars_dir(entry.source, tf, adjusted)
            if not directory.is_dir():
                continue
            for parquet in exclude_sync_conflict_artifacts(
                    sorted(directory.glob("*.parquet")),
                    context=f"sync files token for {entry.source}/{tf}"):
                rows.append(f"{tf}/{'adjusted' if adjusted else 'raw'}/{parquet.name}:"
                            f"{parquet.stat().st_size}")
    return hashlib.sha256("|".join(sorted(rows)).encode("utf-8")).hexdigest()


def _tokens(root, entry: SyncEntry) -> dict:
    tokens = {"state": state_token(root, entry.source, timeframe=entry.timeframes[0]),
              "files": files_token(root, entry)}
    stamp = ParquetStore(Path(root).expanduser()).read_meta(entry.source).get("adj_refreshed_date")
    if stamp:
        tokens["adj_refreshed_date"] = str(stamp)
    rolls = Path(root).expanduser() / entry.source / "rolls"
    if rolls.is_dir():
        names = []
        for parquet in sorted(rolls.glob("*.parquet")):
            try:
                names.append(f"{parquet.name}:{parquet.stat().st_size}")
            except OSError:   # a staging file that vanished between the glob and the stat
                continue
        tokens["rolls"] = hashlib.sha256("|".join(names).encode("utf-8")).hexdigest()
    return tokens


def run(root, *, client=None, datasets: Optional[Iterable[str]] = None, listings: Optional[dict] = None,
        now=None, free_reserve_bytes: int = 2 * 1024 ** 3, batch_size: Optional[int] = 500,
        max_minutes: Optional[float] = None, clock=None) -> dict:
    """Sync the kept datasets and publish one cutoff each. Returns one result row per dataset.

    Per dataset, in order: stand down if another run holds it; defer if the disk is below the reserve;
    report (never fix) a shared adjusted lane that is behind; call the dataset's existing updaters; then,
    last of all, publish the cutoff. A dataset that fails publishes nothing, so its previous cutoff stands.
    """
    root = Path(root).expanduser()
    entries = {entry.name: entry for entry in load_list(root)}
    chosen = list(datasets) if datasets is not None else list(entries)
    unknown = [name for name in chosen if name not in entries]
    if unknown:
        raise SyncListError(f"not in the kept list: {unknown}; it has {sorted(entries)}")
    client = client if client is not None else _client(root)
    # One deadline for the whole run, so a long first dataset cannot give the next one a fresh budget.
    deadline = None
    if max_minutes is not None:
        deadline = pd.Timestamp((clock or (lambda: pd.Timestamp.now(tz="UTC")))()) \
            + pd.Timedelta(minutes=float(max_minutes))
    results = {}
    for name in chosen:
        entry = entries[name]
        results[name] = _run_one(root, entry, client=client, listings=listings or {}, now=now,
                                 free_reserve_bytes=free_reserve_bytes, batch_size=batch_size,
                                 deadline=deadline, clock=clock)
    return results


def _run_one(root, entry: SyncEntry, *, client, listings: dict, now, free_reserve_bytes: int,
             batch_size=None, deadline=None, clock=None) -> dict:
    started = pd.Timestamp((clock or (lambda: pd.Timestamp.now(tz="UTC")))())
    run_id = f"{entry.name}-{started.strftime('%Y%m%dT%H%M%SZ')}"
    target = target_time(entry, now=now)
    row = {"status": "ok", "dataset": entry.name, "run_id": run_id,
           "target": target.isoformat(), "problems": []}
    holes, tokens, ends = [], {}, {}
    tables, tables_behind = {}, []
    with run_lock(root, entry.name) as held:
        if not held:
            return {**row, "status": "busy", "problems": [f"{entry.name} is already running"]}
        free = _free_bytes(root)
        if free < free_reserve_bytes:
            return {**row, "status": "deferred",
                    "problems": [f"{free / 1024 ** 3:.1f} GB free is under the "
                                 f"{free_reserve_bytes / 1024 ** 3:.1f} GB reserve"]}
        fatal = _adjusted_lane_problems(root, entry, target)
        listed = listings.get(entry.name)
        try:
            if listed is None:
                listed = _listing(client, entry)
            expected, retired = roster(root, entry, listed=listed)
            if not expected:
                fatal.append(f"{entry.name} has no symbols to certify; the roster is empty")
            row["updates"] = _update(client, entry, expected, batch_size=batch_size,
                                     deadline=deadline, clock=clock)
            update_problems, failed_symbols = update_failures(row["updates"])
            fatal += update_problems
            if failed_symbols:
                # Named, so each one's own stored end decides whether it is short of the cutoff.
                log.warning("sync %s: the updater failed for %s", entry.name,
                            ", ".join(failed_symbols[:10]))
            lane_problems, no_lane = late_lanes(root, entry, expected=expected, target=target)
            fatal += lane_problems
            ends = stored_ends(root, entry)
            holes = holes_in(root, entry, symbols=expected)
            tokens = _tokens(root, entry)
            # No clock check here: every update step checks before it starts, so a check in front of
            # the publish can only fire once all the work is done, and it threw that night away.
            when = pd.Timestamp(now) if now is not None else started
            tables, tables_behind = table_ends(
                root, entry, today=(when.tz_convert("UTC") if when.tzinfo else when).date())
        except Exception as exc:
            log.warning("sync %s failed: %s", entry.name, exc)
            return {**row, "status": "error", "problems": fatal + [f"{type(exc).__name__}: {exc}"]}
        if fatal:
            return {**row, "status": "error", "problems": fatal}
        short = sorted({name for name in expected
                        if pd.Timestamp(ends.get(name, ("1970-01-01", 0))[0]) < target}
                       | set(no_lane) | set(tables_behind))
        try:
            publish(root, entry.name, complete_through=target, symbols=ends, stragglers=short,
                    retired=retired, expected=len(expected), holes=holes, tokens=tokens,
                    source=entry.source, timeframes=entry.timeframes, tables=tables,
                    run_id=run_id, started_at=started, straggler_share=entry.straggler_share)
        except (TooManyStragglers, CutoffWentBackwards) as exc:
            return {**row, "status": "error", "problems": [str(exc)]}
        row.update(symbols=len(ends), expected=len(expected), stragglers=short, retired=len(retired),
                   cutoff=target.isoformat())
        if row["problems"]:
            row["status"] = "problems"
        return row


# ── the certified read ───────────────────────────────────────────────

def read_plan(root, dataset: str, *, requested_end, source=None, timeframe=None,
              universe=None) -> dict:
    """What a ``get(cutoff=...)`` read must do, worked out before any data is touched.

    The truncation test compares the **requested** end with the cutoff, not the clamped one: clamping
    first would make a missed night pass every staleness check, since every symbol then ends exactly at
    the (older) cutoff. The manifest is read once here and carried, so a publish between two reads
    cannot give an old run id a clean verdict.
    """
    entries = {entry.name: entry for entry in load_list(root)}
    if dataset not in entries:
        raise SyncListError(f"cutoff={dataset!r} is not in the kept list; it has {sorted(entries)}")
    entry = entries[dataset]
    manifest = read_manifest(root, dataset)
    if not manifest or not manifest.get("complete_through"):
        raise NoCutoff(f"{dataset} has no cutoff yet; run `photondata sync --dataset {dataset}` first")
    certified_source = manifest.get("source") or entry.source
    if source is not None and str(source) != str(certified_source):
        raise NotCertified(f"{dataset} certifies {certified_source}, not {source}")
    certified_timeframes = [str(t) for t in (manifest.get("timeframes") or entry.timeframes)]
    if timeframe is not None and str(timeframe) not in certified_timeframes:
        raise NotCertified(f"{dataset} certifies {certified_timeframes}, not {timeframe}")
    if universe not in (None, "", []):
        # An index universe can still refresh its constituents from the vendor under sync=False.
        raise ValueError(f"cutoff={dataset!r} does not cover universe= yet: the membership read is not "
                         f"offline. Pass an explicit symbol list.")
    through = pd.Timestamp(manifest["complete_through"])
    wanted = None if requested_end in (None, "") else pd.Timestamp(requested_end)
    if wanted is not None and wanted.tzinfo is not None:
        wanted = wanted.tz_convert("UTC").tz_localize(None)
    # get()'s range contract: a date-only end is inclusive, a timestamp end exclusive. A midnight
    # cutoff means "through that day", so the request is only past the cutoff once it reaches the
    # next day.
    last_covered = through + pd.Timedelta(days=1) if through == through.normalize() else through
    truncated = wanted is None or wanted > last_covered
    if truncated:
        end = through.date().isoformat() if through == through.normalize() else through
        effective = through
    else:
        end = requested_end
        effective = wanted
    return {
        "dataset": dataset,
        "complete_through": through.isoformat(),
        "run_id": manifest.get("run_id"),
        "requested_end": "now" if wanted is None else wanted.isoformat(),
        "effective_end": effective.isoformat(),
        "truncated": truncated,
        "end": end,
        "manifest": manifest,
        "tokens_moved": moved_tokens(root, dataset, _tokens(root, entry), manifest=manifest),
    }


def read_notes(plan: dict, symbols: Iterable[str]) -> dict:
    """The plan plus what this read's symbols touch; the dict that goes into ``df.attrs``.

    ``symbols`` must include what the caller ASKED for, not only what came back: a straggler with no
    rows in the window would otherwise drop out of the warning entirely. A ``TICKER@entity`` request
    matches its bare ticker.
    """
    touched = {str(name).strip().split("@", 1)[0] for name in symbols if str(name).strip()}
    manifest = plan.get("manifest") or {}
    note = {key: value for key, value in plan.items() if key not in ("end", "manifest")}
    for key, field_name in (("stragglers_touched", "stragglers"), ("holes_touched", "holes"),
                            ("retired_touched", "retired")):
        names = {str(name).strip() for name in (manifest.get(field_name) or ())}
        note[key] = sorted(names & touched) if touched else sorted(names)
    return note


def read_warning(note: dict) -> Optional[str]:
    """One line naming everything wrong with the copy this read got, or None when it is clean."""
    parts = []
    if note.get("truncated"):
        parts.append(f"asked for {note['requested_end']} but {note['dataset']} is complete only to "
                     f"{note['complete_through']}")
    for key, what in (("stragglers_touched", "short of the cutoff"),
                      ("holes_touched", "a gap inside the span"),
                      ("retired_touched", "retired (the vendor no longer lists them)")):
        names = note.get(key) or []
        if names:
            shown = ", ".join(names[:5]) + (f" (+{len(names) - 5} more)" if len(names) > 5 else "")
            parts.append(f"{what}: {shown}")
    if note.get("tokens_moved"):
        parts.append(f"the stored copy moved since the cutoff was published "
                     f"({', '.join(note['tokens_moved'])})")
    if not parts:
        return None
    return f"photondata cutoff {note['dataset']} (run {note['run_id']}): " + "; ".join(parts)


# ── what a second machine checks before trusting a cutoff ────────────

def verify(root, dataset: str) -> list[str]:
    """The manifest tokens this machine's own files do not match; empty means the copy is ready.

    Replication gives no ordering: a manifest can arrive before the parquet it certifies, and the
    previous cutoff cannot undo a file already replaced. So a machine that did not publish the cutoff
    checks it against what is actually on its disk before a certified read trusts it.
    """
    entries = {entry.name: entry for entry in load_list(root)}
    if dataset not in entries:
        raise SyncListError(f"{dataset!r} is not in the kept list; it has {sorted(entries)}")
    manifest = read_manifest(root, dataset)
    if not manifest or not manifest.get("complete_through"):
        raise NoCutoff(f"{dataset} has no cutoff here yet")
    return moved_tokens(root, dataset, _tokens(root, entries[dataset]))


# ── replication leftovers ────────────────────────────────────────────

CONFLICT_GLOB = "*.sync-conflict-*"


def conflict_files(root) -> list[Path]:
    """Every Syncthing conflict artifact file under the store. Reads only."""
    return sorted(p for p in Path(root).expanduser().rglob(CONFLICT_GLOB) if p.is_file())


def conflict_state_keys(root) -> dict:
    """Per source, the ``state.json`` entries whose symbol is a conflict name.

    This is where the residue actually is. On the live store on 2026-12-07 the conflict parquet files
    were already gone, but 5966 of ``alpaca/state.json``'s 11957 top-level keys were still conflict
    names from one event on 2026-08-28. Every read path filters them out
    (``utils.exclude_sync_conflict_artifacts``), so they are dead weight, not data.
    """
    found = {}
    for path in sorted(Path(root).expanduser().glob("*/state.json")):
        try:
            state = json.loads(path.read_text() or "{}")
        except (OSError, ValueError) as exc:
            log.warning("could not read %s: %s", path, exc)
            continue
        dead = [key for key in state if is_sync_conflict_artifact(str(key))]
        if dead:
            found[path.parent.name] = len(dead)
    return found


def conflict_residue(root) -> tuple[int, int, dict]:
    """(files, bytes, {source: dead state entries}). Reads only."""
    files = conflict_files(root)
    return len(files), sum(p.stat().st_size for p in files), conflict_state_keys(root)


def remove_conflict_residue(root, *, confirm: bool = False) -> tuple[int, int, dict]:
    """What the cleanup would remove; it removes it only with ``confirm=True``.

    The state file is rewritten through the store's own ``mutate_state``, which holds ``state.lock``
    and replaces the file atomically: a live writer may be merging its own entries at the same moment.
    """
    files, total, keys = conflict_residue(root)
    if not confirm:
        return files, total, keys
    for path in conflict_files(root):
        try:
            path.unlink()
        except OSError as exc:
            log.warning("could not remove %s: %s", path, exc)

    def drop(state):
        for key in [k for k in state if is_sync_conflict_artifact(str(k))]:
            del state[key]

    store = ParquetStore(Path(root).expanduser())
    for source in keys:
        store.mutate_state(source, drop)
    return files, total, keys
