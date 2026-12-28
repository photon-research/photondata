"""Public orchestration for the fundamentals subsystem (spec §7, plan T6).

These functions take a live ``FlexData`` instance as their first argument (``fd``)
and drive the connector + store + engine. They are wired into ``FlexData`` as
thin delegate methods and into ``photondata/__init__.py`` as module-level
wrappers. This module imports ``core`` lazily / not at all so there is no import
cycle (``fd`` is always passed in).

Frozen signatures (plan "api.py"):

    download_fundamentals(fd, symbols=None, *, universe=None, source="eodhd",
                          min_age_days=1, force=False) -> status DataFrame
    update_fundamentals(fd, symbols=None, *, universe=None, source="eodhd",
                        max_age_days=30) -> status DataFrame
    fundamentals(fd, symbols=None, *, universe=None, start=None, end=None,
                 fields=(...), source="eodhd", bar_source=None,
                 report_lag=None, staleness_days=455, ttm_fallback_annual=False,
                 sync=True) -> stacked (Date, symbol) panel
    fundamental_profile(fd, symbols=None, *, universe=None, source="eodhd")
    clear_fundamentals(fd, symbols=None, *, source="eodhd")
    fundamental_fields(source="eodhd") -> discovery table
    join_fundamentals(fd, bars_df, fundamentals, *, symbols, universe, source,
                      bar_source, opts) -> bars_df + fundamental columns
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from photondata._fundamentals import engine as _engine
from photondata._fundamentals import fields as _fields
from photondata._fundamentals import ratios as _ratios
from photondata._fundamentals.store import FundamentalsStore
from photondata.source_spec import resolve_source_spec
from photondata.utils import log

try:  # progress bar, matching core's optional-tqdm pattern
    from tqdm import tqdm as _tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable
    def _tqdm(iterable, *args, **kwargs):
        return iterable


# ── universe / selection helpers ─────────────────────────────────────────────

# Index-universe shorthands accepted by the standalone fundamentals API. These
# mirror the small mapping FlexData.get uses for kind='index' universes.
_SP500_INDEX = "GSPC.INDX"


def _canonicalize_symbols(symbols) -> list[str]:
    """Uppercase + strip + dedupe (order-preserving) a symbol list (F6).

    Applied at every fundamentals API boundary so casing/duplication never
    splits a symbol's cache or double-fetches it. Local convention (dot-form
    class shares, e.g. ``BRK.B``) is preserved; the connector converts to the
    vendor dash-form on the download path.
    """
    out: list[str] = []
    seen: set[str] = set()
    for s in symbols:
        tok = str(s or "").strip().upper()
        if not tok or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _calendar_symbol_to_local(sym) -> str:
    """Normalize an earnings-calendar symbol to the local convention (F6).

    The connector's earnings_calendar returns bare local tickers already
    dash-normalized for US class shares (``BRK-B``). Fundamentals symbols use
    the local dot-form (``BRK.B``), so convert dash→dot to make the calendar ∩
    requested intersection hit. This is the inverse of the connector's
    local→vendor conversion on the download path.
    """
    return str(sym or "").strip().upper().replace("-", ".")


def _resolve_index_spec(universe) -> dict:
    """Normalize an index-universe spec/shorthand into a dict with an index and
    provider. Raises ValueError for ranked specs (they belong to fd.get) and for
    unknown shorthands.
    """
    spec = universe
    if isinstance(spec, str):
        raw = spec.strip()
        key = raw.lower()
        if key in {"sp500", "sp5", "s&p500", "s&p 500"}:
            return {"kind": "index", "index": _SP500_INDEX, "provider": "eodhd"}
        if key.endswith(".indx") or key.endswith(".index"):
            idx = raw.upper().replace(".INDEX", ".INDX")
            return {"kind": "index", "index": idx, "provider": "eodhd"}
        raise ValueError(f"Unknown universe shorthand: {spec!r}")
    if not isinstance(spec, dict):
        raise ValueError("universe must be a string shorthand or a dict spec")
    kind = str(spec.get("kind") or "").lower().strip()
    if kind == "ranked":
        raise ValueError(
            "ranked universes are not supported by the standalone fundamentals "
            "API; use fd.get(universe=..., fundamentals=[...]) to attach "
            "fundamentals to a ranked-universe panel."
        )
    if kind != "index":
        raise ValueError("universe.kind must be 'index' for the fundamentals API")
    idx = str(spec.get("index") or "").strip()
    if not idx:
        raise ValueError("universe.index is required for kind='index'")
    out = dict(spec)
    out.setdefault("provider", "eodhd")
    return out


def _universe_symbols(fd, universe, *, start=None, end=None) -> list[str]:
    """Historical member union for an index universe (survivorship-safe)."""
    spec = _resolve_index_spec(universe)
    return list(fd.index_symbols(
        spec["index"], start=start, end=end, provider=spec.get("provider", "eodhd")))


def _resolve_symbol_set(fd, symbols, universe, *, allow_both_none=False,
                        start=None, end=None) -> list[str]:
    """Enforce the exactly-one-of contract and resolve to a symbol list.

    ``allow_both_none`` (used by update_fundamentals) permits both being None,
    meaning "everything I have in the store".
    """
    has_syms = symbols not in (None, [], "")
    has_univ = universe is not None
    if has_syms and has_univ:
        raise ValueError("Provide exactly one of symbols= or universe=")
    if has_univ:
        return _canonicalize_symbols(_universe_symbols(fd, universe, start=start, end=end))
    if has_syms:
        if isinstance(symbols, str):
            return _canonicalize_symbols([symbols])
        return _canonicalize_symbols(symbols)
    if allow_both_none:
        return []  # caller substitutes stored symbols
    raise ValueError("Provide exactly one of symbols= or universe=")


def _store(fd, source: str) -> FundamentalsStore:
    return FundamentalsStore(fd.path, source=source)


def _connector(fd, source: str):
    return fd._get_connector(source)


# ── download ─────────────────────────────────────────────────────────────────

def download_fundamentals(fd, symbols=None, *, universe=None, source="eodhd",
                          min_age_days=1, force=False) -> pd.DataFrame:
    """Fetch + parse + store fundamentals for a symbol set (spec §7/§9).

    Exactly one of ``symbols``/``universe``. Per symbol: skip when
    ``state.last_fetched`` is within ``min_age_days`` (unless ``force``); fetch
    the vendor payload; empty -> status 'empty'; else digest-gate the raw save
    and, when changed, parse statements/profile/splits and upsert. Returns a
    status DataFrame with columns [symbol, status, changed, n_rows]. Sequential;
    a per-symbol exception is caught and recorded as status 'error'.
    """
    syms = _resolve_symbol_set(fd, symbols, universe)
    store = _store(fd, source)
    conn = _connector(fd, source)
    today = pd.Timestamp.now().normalize()

    syms = _canonicalize_symbols(syms)
    rows: list[dict] = []
    zero_row_syms: list[str] = []
    disable = not getattr(fd, "_show_progress", True)
    for sym in _tqdm(syms, desc="Downloading fundamentals", disable=disable):
        # The whole per-symbol ingest runs under the reentrant state lock so a
        # concurrent refresh of the SAME symbol serializes (F8); inner
        # get_state/set_state/save_payload reuse the held lock.
        try:
            with store.state_lock():
                state = store.get_state(sym) or {}
                if not force and _within_age(state.get("last_fetched"), min_age_days, today):
                    rows.append({"symbol": sym, "status": state.get("status", "ok"),
                                 "changed": False, "n_rows": int(state.get("n_rows", 0) or 0)})
                    continue

                # A transport/HTTP error here PROPAGATES (F4): the per-symbol
                # except below records status='error' WITHOUT advancing
                # last_fetched, so the next run retries the symbol. Only a
                # genuine empty/404 payload returns {}.
                payload = conn.download_fundamentals(sym)
                if not payload:
                    entry = dict(state)
                    entry.update({"last_fetched": str(today.date()), "status": "empty"})
                    store.set_state(sym, entry)
                    rows.append({"symbol": sym, "status": "empty", "changed": False,
                                 "n_rows": int(state.get("n_rows", 0) or 0)})
                    zero_row_syms.append(sym)
                    continue

                saved = store.save_payload(sym, payload, fetch_date=str(today.date()))
                if saved.get("changed"):
                    parsed = _fields.parse_eodhd_payload(payload, symbol=sym)
                    store.upsert_statements(sym, parsed, first_seen=today)
                    profile = _fields.parse_eodhd_profile(payload, symbol=sym)
                    store.write_profile(sym, profile)

                # F3: fetch splits on EVERY successful fundamentals fetch (the
                # splits endpoint is cheap), not only when the payload digest
                # changed. write_splits preserves the last good file on a
                # transient empty result (it does not overwrite with empty).
                try:
                    splits_raw = conn.download_splits(sym)
                    splits = _fields.parse_eodhd_splits(splits_raw, symbol=sym)
                    store.write_splits(sym, splits)
                except Exception as e:  # splits are best-effort
                    log.warning("download_fundamentals: splits fetch failed for %s: %s", sym, e)

                stored = store.read_statements([sym]).get(sym)
                total_rows = int(len(stored)) if stored is not None else 0
                if total_rows == 0:
                    zero_row_syms.append(sym)

                vendor_updated = _vendor_updated_at(payload)
                entry = dict(state)
                entry.update({
                    "last_fetched": str(today.date()),
                    "vendor_updated_at": vendor_updated,
                    "payload_digest": saved.get("digest"),
                    "n_rows": total_rows,
                    "status": "ok",
                })
                store.set_state(sym, entry)
                rows.append({"symbol": sym, "status": "ok",
                             "changed": bool(saved.get("changed")), "n_rows": total_rows})
        except Exception as e:  # per-symbol isolation (spec §7) + F4 error status
            # last_fetched is NOT advanced here, so an errored symbol is retried
            # by the next run instead of being masked as fresh.
            log.warning("download_fundamentals: error for %s: %s", sym, e)
            rows.append({"symbol": sym, "status": "error", "changed": False, "n_rows": 0})

    if zero_row_syms:
        log.warning(
            "download_fundamentals: %d symbol(s) yielded zero statement rows "
            "(e.g. %s)", len(zero_row_syms), ", ".join(sorted(set(zero_row_syms))[:10]),
        )
    return pd.DataFrame(rows, columns=["symbol", "status", "changed", "n_rows"])


def _within_age(last_fetched, min_age_days: int, today: pd.Timestamp) -> bool:
    if not last_fetched:
        return False
    lf = pd.to_datetime(last_fetched, errors="coerce")
    if pd.isna(lf):
        return False
    return (today - lf.normalize()).days < int(min_age_days)


def _vendor_updated_at(payload: dict) -> Optional[str]:
    general = payload.get("General") if isinstance(payload, dict) else None
    if isinstance(general, dict):
        upd = general.get("UpdatedAt")
        if upd:
            return str(upd)
    return None


# ── update ───────────────────────────────────────────────────────────────────

def update_fundamentals(fd, symbols=None, *, universe=None, source="eodhd",
                        max_age_days=30) -> pd.DataFrame:
    """Refresh stale/changed fundamentals (spec §9).

    Selection = (earnings-calendar reports since the earliest last-fetch ∩
    requested) ∪ symbols whose ``last_fetched`` is older than ``max_age_days`` ∪
    never-fetched requested symbols. Downloads the selected set with
    ``force=True``; no duplicate fetches. When both ``symbols`` and ``universe``
    are None the requested set is everything already in the store.
    """
    store = _store(fd, source)
    requested = _resolve_symbol_set(fd, symbols, universe, allow_both_none=True)
    state = store.read_state()
    if not requested:
        # All-store update: enumerate union(statement symbols, state keys) so
        # empty/error symbols (state present, no statements file yet) are not
        # orphaned from the refresh (F4).
        requested = _canonicalize_symbols(
            sorted(set(store.list_symbols()) | set(state.keys())))
    requested_set = set(requested)
    today = pd.Timestamp.now().normalize()

    age_expired: set[str] = set()
    never_fetched: set[str] = set()
    last_fetch_dates: list[pd.Timestamp] = []
    for sym in requested:
        entry = state.get(sym) or {}
        lf = pd.to_datetime(entry.get("last_fetched"), errors="coerce")
        if pd.isna(lf):
            never_fetched.add(sym)
            continue
        last_fetch_dates.append(lf.normalize())
        if (today - lf.normalize()).days > int(max_age_days):
            age_expired.add(sym)

    # Earnings-calendar reporters since the earliest last-fetch ∩ requested.
    calendar_match: set[str] = set()
    if last_fetch_dates:
        cal_start = min(last_fetch_dates)
        try:
            conn = _connector(fd, source)
            cal = conn.earnings_calendar(str(cal_start.date()), str(today.date()))
            if cal is not None and not cal.empty and "symbol" in cal.columns:
                cal_syms = {_calendar_symbol_to_local(s) for s in cal["symbol"].tolist()}
                calendar_match = cal_syms & requested_set
        except Exception as e:
            log.warning("update_fundamentals: earnings_calendar failed: %s", e)

    selected = sorted(calendar_match | age_expired | never_fetched)
    if not selected:
        return pd.DataFrame(columns=["symbol", "status", "changed", "n_rows"])
    return download_fundamentals(fd, selected, source=source, force=True)


# ── read: panel of fields/ratios ─────────────────────────────────────────────

def fundamentals(fd, symbols=None, *, universe=None, start=None, end=None,
                 fields=("pe_ttm", "pb", "roe_ttm"), source="eodhd",
                 bar_source=None, report_lag=None, staleness_days=455,
                 ttm_fallback_annual=False, sync=True) -> pd.DataFrame:
    """Daily stacked ``(Date, symbol)`` PIT panel of canonical fields/ratios.

    Grid = the bar store's trading days over ``[start, end]``. ``sync=True``
    downloads MISSING symbols only (never refreshes stale ones); ``sync=False``
    is fully offline. Exactly one of ``symbols``/``universe``; index universes
    only (ranked -> ValueError). ``bar_source`` default: of Polygon (the longest
    history) and the source ``fd.get`` uses, the one that holds more of the symbols.
    No prices at all: an empty panel and one warning.
    """
    syms = _resolve_symbol_set(fd, symbols, universe, start=start, end=end)
    store = _store(fd, source)

    # sync=True downloads MISSING symbols only (spec §9).
    if sync:
        stored = set(store.list_symbols())
        missing = [s for s in syms if s not in stored]
        if missing:
            download_fundamentals(fd, missing, source=source)

    if bar_source is None:
        from photondata.core import _default_price_source
        held = {s: len(set(syms).intersection(fd._store.list_symbols(s, "1d", adjusted=False)))
                for s in ("polygon", _default_price_source(syms))}
        bar_source = max(held, key=held.get) if any(held.values()) else _default_price_source(syms)
    # F5: resolve the bar source once so the reuse-map lookup uses the same
    # source the bars were read from.
    resolved_bar_source = fd._resolve_source(bar_source, None)

    # Build the daily bar grid (close_raw = unadjusted close, stacked).
    bars = fd.get(symbols=sorted(set(syms)), start=start, end=end, timeframe="1d",
                  adjusted=False, stack=True, realtime=False,
                  source=resolved_bar_source, sync=sync)
    if bars.empty:
        log.warning("fundamentals: no %s daily prices for %s in this span; bar_source= names another source",
                    resolved_bar_source, ", ".join(syms[:10]))
        return pd.DataFrame(columns=list(fields), dtype="float64",
                            index=pd.MultiIndex.from_arrays([[], []], names=["time", "symbol"]))
    row_index = bars.index
    close_raw = _pivot_close(bars)

    result = _compute(fd, store, row_index=row_index, fields=list(fields),
                      close_raw=close_raw, source=source, report_lag=report_lag,
                      staleness_days=staleness_days,
                      ttm_fallback_annual=ttm_fallback_annual,
                      bar_source=resolved_bar_source)
    return result


def _pivot_close(bars: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Wide ``Date x symbol`` close frame from a stacked bar panel."""
    if bars is None or bars.empty or "close" not in bars.columns:
        return None
    if not isinstance(bars.index, pd.MultiIndex):
        return None
    close = bars["close"].copy()
    date_name, sym_name = bars.index.names[0], bars.index.names[1]
    frame = close.rename("close").reset_index()
    wide = frame.pivot_table(index=date_name, columns=sym_name, values="close",
                             aggfunc="last")
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index))
    return wide


def _reuse_start_map(fd, symbols, bar_source: str) -> dict:
    """Best-effort current-entity start dates from the reuse map.

    Keyed by the RESOLVED bar source (F5): fundamentals bars are read from that
    source, so its reuse map is the one that masks pre-entity dates. Previously
    this hardcoded polygon and silently ignored databento-style sources.
    """
    out: dict = {}
    try:
        reuse_map = fd._store.read_reuse_map(bar_source)
    except Exception:
        return out
    for sym in symbols:
        entry = reuse_map.get(sym)
        if isinstance(entry, dict):
            cur = entry.get("current")
            if isinstance(cur, dict) and cur.get("start"):
                ts = pd.to_datetime(cur["start"], errors="coerce")
                if not pd.isna(ts):
                    out[sym] = ts
    return out


def _trading_currency(store: FundamentalsStore, symbols) -> dict:
    """Per-symbol trading currency (profile ``currency_code``) for the guard."""
    profiles = store.read_profiles(symbols)
    out: dict = {}
    if profiles is None or profiles.empty:
        return out
    if "symbol" not in profiles.columns or "currency_code" not in profiles.columns:
        return out
    for _, r in profiles.iterrows():
        sym = r.get("symbol")
        ccy = r.get("currency_code")
        if sym is not None and ccy is not None and not (isinstance(ccy, float) and pd.isna(ccy)):
            out[str(sym)] = ccy
    return out


def _compute(fd, store, *, row_index, fields, close_raw, source, report_lag,
             staleness_days, ttm_fallback_annual, bar_source) -> pd.DataFrame:
    """Shared engine call for fundamentals() and join_fundamentals()."""
    symbols = sorted({s for _, s in row_index})
    trading_currency = _trading_currency(store, symbols)
    bar_source = fd._resolve_source(bar_source or "polygon", None)
    reuse_start = _reuse_start_map(fd, symbols, bar_source)
    close_basis = None
    if resolve_source_spec(bar_source).provider == "ibkr":   # "raw" is split-adjusted as of the last download
        state = fd._store.read_state(bar_source)
        close_basis = {s: state.get(s, {}).get("1d", {}).get("raw", {}).get("last_updated") for s in symbols}
    return _engine.compute_for_index(
        row_index=row_index,
        fields=fields,
        store=store,
        close_raw=close_raw,
        trading_currency=trading_currency,
        report_lag=report_lag,
        staleness_days=staleness_days,
        ttm_fallback_annual=ttm_fallback_annual,
        reuse_start=reuse_start,
        close_basis=close_basis,
    )


# ── profile / discovery / clear ──────────────────────────────────────────────

def fundamental_profile(fd, symbols=None, *, universe=None, source="eodhd") -> pd.DataFrame:
    """Current-only reference (sector/industry/is_delisted/…). Exactly one of
    symbols/universe."""
    syms = _resolve_symbol_set(fd, symbols, universe)
    store = _store(fd, source)
    return store.read_profiles(syms)


def earnings_events(fd, symbols=None, *, universe=None, source="eodhd") -> pd.DataFrame:
    """Earnings reports with announcement timing, read from the cached raw
    payloads (no network). Exactly one of symbols/universe. Symbols without a
    cached payload are skipped."""
    syms = _resolve_symbol_set(fd, symbols, universe)
    store = _store(fd, source)
    frames = []
    for sym in syms:
        path = store._raw_path(sym)
        if not path.exists():
            continue
        frames.append(_fields.parse_eodhd_earnings_events(store._read_json_gz(path), symbol=sym))
    if not frames:
        return _fields.parse_eodhd_earnings_events({}, symbol="")
    return pd.concat(frames, ignore_index=True)


def clear_fundamentals(fd, symbols=None, *, source="eodhd") -> None:
    """Delete fundamentals data (raw/archive/statements/splits/profile + state)
    for the given symbols, or all fundamentals for the source when None."""
    store = _store(fd, source)
    store.clear(symbols)


def fundamental_fields(source="eodhd") -> pd.DataFrame:
    """Discovery table of every canonical field and registered ratio."""
    return _ratios.fundamental_fields_table()


# ── fd.get join ──────────────────────────────────────────────────────────────

def join_fundamentals(fd, bars_df, fundamentals, *, symbols, universe,
                      source, bar_source, market=None, opts=None) -> pd.DataFrame:
    """Append fundamental columns to a finalized ``(Date, symbol)`` bar panel.

    The bars panel is already fully finalized by ``fd.get`` (membership, entity
    filtering, realtime, ranked-cache load). We never reuse the bars' close for
    close_raw (bars are commonly adjusted); instead a targeted raw read is
    pivoted. Fundamental columns are left-joined; a name collision with an
    existing bar column gets a ``_fund`` suffix and a warning.
    """
    if not isinstance(bars_df.index, pd.MultiIndex):
        raise ValueError(
            "fundamentals= requires a stacked MultiIndex(Date, symbol) panel; "
            "the fd.get support matrix should have enforced this."
        )
    opts = opts or {}
    fields = list(fundamentals)
    row_index = bars_df.index
    panel_symbols = sorted({s for _, s in row_index})

    # F5: resolve the effective bar source ONCE (market → store source) and use
    # that exact source for both the raw-close re-read and the reuse-map lookup,
    # so a databento-style resolved source is honored instead of a raw alias.
    b_source = opts.get("bar_source") or bar_source or "polygon"
    resolved_bar_source = fd._resolve_source(b_source, market)
    close_raw = _raw_close_for_index(fd, panel_symbols, row_index,
                                     bar_source=resolved_bar_source, source=source)

    store = _store(fd, source)
    fund = _compute(
        fd, store, row_index=row_index, fields=fields, close_raw=close_raw,
        source=source, report_lag=opts.get("report_lag"),
        staleness_days=opts.get("staleness_days", 455),
        ttm_fallback_annual=opts.get("ttm_fallback_annual", False),
        bar_source=resolved_bar_source,
    )

    out = bars_df.copy()
    for col in fund.columns:
        target = col
        if target in out.columns:
            target = f"{col}_fund"
            log.warning(
                "join_fundamentals: fundamental column %r collides with an "
                "existing bar column; storing it as %r", col, target)
        out[target] = fund[col].to_numpy()
    return out


def _raw_close_for_index(fd, symbols, row_index, *, bar_source, source) -> Optional[pd.DataFrame]:
    """Targeted unadjusted-close read for the join, pivoted to Date x symbol.

    Uses the panel's date span so the read is bounded. Never reuses possibly
    adjusted bars. ``sync=False`` — fundamentals never trigger a bar download.
    """
    if len(row_index) == 0:
        return None
    dates = pd.to_datetime([d for d, _ in row_index])
    start = dates.min()
    end = dates.max()
    # bar_source is already the resolved store source (F5); pass it verbatim.
    read_source = bar_source or source
    try:
        # Date-only end is inclusive; a Timestamp end would drop the last panel day.
        raw = fd.get(symbols=sorted(set(symbols)), start=start, end=str(end.date()),
                     timeframe="1d", adjusted=False, stack=True, realtime=False,
                     source=read_source, sync=False)
    except Exception as e:
        log.warning("join_fundamentals: raw close read failed (%s); market_cap "
                    "ratios will be NaN", e)
        return None
    return _pivot_close(raw)
