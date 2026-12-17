"""PIT panel engine (spec §4 + §6, plan T5 — the correctness heart).

``compute_for_index`` resolves requested fields/ratios onto a finalized
``(Date, symbol)`` MultiIndex with strict next-session visibility. The frozen
algorithm (plan "engine.py — PIT algorithm"):

Per symbol, per base field, per freq an *event-based* resolution runs:

1. Knowledge date per version row: ``observed`` -> ``first_seen``;
   ``imputed_lag`` -> ``period_end + lag`` (recomputed when ``report_lag`` is
   given); ``vendor_filing``/``vendor_report`` -> stored ``available_date``.
2. Sort version rows by knowledge date. Maintain ``current[period_end] = value``
   (a later version of ANY period supersedes only that period). After each
   event, materialize the four views (MRQ / TTM / YoY / TTM-YoY) and emit a
   ``(knowledge_date, view_value, selected_period_end)`` event series.
3. Step-join events to the per-symbol dates of ``row_index`` with a STRICT
   inequality (``merge_asof(allow_exact_matches=False)``): a value known on date
   D is first usable on the next trading day.
4. Staleness at evaluation: NaN when ``D - selected_period_end > staleness_days``.
5. ``reuse_start`` masks all values before the entity's start for that symbol.

``market_cap`` is computed here (needs the splits series to correct a stale
share count); ratios are evaluated in topological order via
``ratios.resolve_order``; the currency guard fails valuation ratios closed on a
statement/trading currency mismatch. See the module docstring of ``ratios`` for
the input-name contract the engine fulfils.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from photondata._fundamentals import ratios as R
from photondata._fundamentals.store import FundamentalsStore
from photondata.utils import log

# ── view suffix grammar ──────────────────────────────────────────────────────
_SUFFIXES = ("_ttm_yoy", "_ttm", "_yoy")  # longest-first so parsing is unambiguous
_MARKET_CAP = "market_cap"
_CLOSE_RAW = "close_raw"

# TTM adjacent-quarter spacing (spec §6): 80–100 days between consecutive ends.
_TTM_MIN_GAP = 80
_TTM_MAX_GAP = 100
# YoY same-quarter tolerance (spec §6): prior period_end within 365 ± 20 days.
_YOY_TARGET = 365
_YOY_TOL = 20

# Current-only / profile fields the PIT path must refuse (spec §5).
_PROFILE_FIELDS = frozenset({
    "sector", "industry", "gic_sector", "ipo_date", "is_delisted",
    "currency_code",
})

# Base statement field names (from the ratio registry's canonical list).
_BASE_FIELDS = frozenset(R._CANONICAL_FIELDS)


# ── currency normalization (spec §6) ─────────────────────────────────────────
_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP"}


def _normalize_currency(tok) -> Optional[str]:
    """Normalize a vendor currency token: symbols -> ISO code, upper-cased.

    fields.py stores vendor strings verbatim (e.g. ``"$"``), so both the
    statement currency and the caller's trading currency are normalized before
    comparison. Returns None for a missing/blank token.
    """
    if tok is None or (isinstance(tok, float) and pd.isna(tok)):
        return None
    s = str(tok).strip()
    if not s:
        return None
    if s in _CURRENCY_SYMBOLS:
        return _CURRENCY_SYMBOLS[s]
    return s.upper()


# ── field-name grammar ───────────────────────────────────────────────────────
def _split_field(name: str) -> tuple[str, str]:
    """Split ``'<base><suffix>'`` -> ``(base, view)`` where view is one of
    ``'mrq' | 'ttm' | 'yoy' | 'ttm_yoy'``."""
    for suf in _SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)], suf[1:]  # strip leading underscore
    return name, "mrq"


def _validate_and_collect(fields: Sequence[str]) -> tuple[list[str], set[tuple[str, str]]]:
    """Resolve the requested fields into the ratios to evaluate and the base
    ``(base_field, view)`` inputs the engine must materialize.

    Returns ``(ratio_order, base_views)``. Raises ``ValueError`` for an unknown
    or profile-only field name.
    """
    ratio_names = [f for f in fields if f in R.REGISTRY]
    ratio_order = R.resolve_order(ratio_names)

    # Every input name reachable from a requested ratio, plus the directly
    # requested non-ratio fields. Registry members are expanded to their leaves.
    needed: set[str] = set()
    for rname in ratio_order:
        for inp in R.REGISTRY[rname].inputs:
            if inp not in R.REGISTRY:
                needed.add(inp)
    for f in fields:
        if f not in R.REGISTRY:
            needed.add(f)

    base_views: set[tuple[str, str]] = set()
    for name in needed:
        if name in (_MARKET_CAP, _CLOSE_RAW):
            continue
        base, view = _split_field(name)
        if base in _PROFILE_FIELDS:
            raise ValueError(
                f"{name!r} is a current-only profile field; the PIT read path "
                f"refuses it. Use fd.fundamental_profile() for sector/industry/"
                f"currency_code/etc."
            )
        if base not in _BASE_FIELDS:
            valid = _valid_names()
            raise ValueError(
                f"unknown fundamental field {name!r}. Valid names: {valid}"
            )
        base_views.add((base, view))

    # Validate the top-level requested names too (a bare unknown like 'foo').
    for f in fields:
        if f in R.REGISTRY or f in (_MARKET_CAP, _CLOSE_RAW):
            continue
        base, view = _split_field(f)
        if base in _PROFILE_FIELDS:
            raise ValueError(
                f"{f!r} is a current-only profile field; the PIT read path "
                f"refuses it."
            )
        if base not in _BASE_FIELDS:
            raise ValueError(
                f"unknown fundamental field {f!r}. Valid names: {_valid_names()}"
            )
    return ratio_order, base_views


def _valid_names() -> str:
    bases = sorted(_BASE_FIELDS)
    ratios = sorted(R.REGISTRY.keys())
    return (
        "base fields " + ", ".join(bases)
        + " (each also with _ttm/_yoy/_ttm_yoy suffix); ratios "
        + ", ".join(ratios) + "; plus close_raw, market_cap"
    )


# ── per-symbol event resolution ──────────────────────────────────────────────
def _knowledge_dates(sub: pd.DataFrame, report_lag: Optional[tuple[int, int]]
                     ) -> pd.Series:
    """Knowledge date per version row (spec §4).

    ``observed`` -> first_seen; ``imputed_lag`` -> period_end + lag (recomputed
    from ``report_lag=(q_days, y_days)`` when provided); ``vendor_*`` -> stored
    available_date.
    """
    kd = sub["available_date"].copy()
    basis = sub["available_basis"].astype("object")

    obs = basis == "observed"
    kd = kd.mask(obs, sub["first_seen"])

    if report_lag is not None:
        q_days, y_days = report_lag
        imp = basis == "imputed_lag"
        lag_days = np.where(sub["freq"].to_numpy() == "q", q_days, y_days)
        recomputed = sub["period_end"] + pd.to_timedelta(lag_days, unit="D")
        kd = kd.mask(imp, recomputed)
    return pd.to_datetime(kd)


def _view_events(sub: pd.DataFrame, *, ttm_fallback_annual: bool
                 ) -> pd.DataFrame:
    """Event series for one (symbol, base_field). Returns a long frame with
    columns [knowledge_date, view, value, sel_period_end] where ``view`` is one
    of mrq/ttm/yoy/ttm_yoy.

    The rows are the distinct materializations after each knowledge event. The
    quarterly ``q`` versions drive MRQ/TTM/YoY; the yearly ``y`` versions supply
    the optional annual TTM fallback.
    """
    # Split by freq. Quarterly is the primary view driver.
    q = sub[sub["freq"] == "q"].copy()
    y = sub[sub["freq"] == "y"].copy()

    # Order all quarterly version rows by knowledge date (stable on period_end).
    q = q.sort_values(["kdate", "period_end"], kind="mergesort")
    # Yearly versions ordered by knowledge date for the running latest annual.
    y = y.sort_values(["kdate", "period_end"], kind="mergesort")

    # Merge the two event streams so a yearly filing updates the annual fallback
    # at its own knowledge date. Each event carries which stream fired.
    # first_seen of each version row travels with the event so the MRQ view can
    # expose the split basis of the *observation* that supplied its value
    # (market_cap correction; see _cumulative_split_factor).
    events = []
    for r in q.itertuples(index=False):
        events.append((r.kdate, "q", r.period_end, r.value, r.first_seen))
    for r in y.itertuples(index=False):
        events.append((r.kdate, "y", r.period_end, r.value, r.first_seen))
    # Stable sort by knowledge date; within a tie process yearly before
    # quarterly so an annual restated the same day is visible to a q event's
    # fallback (order is immaterial to correctness, only to same-day ties).
    events.sort(key=lambda e: (e[0], 0 if e[1] == "y" else 1, e[2]))

    current: dict[pd.Timestamp, float] = {}        # quarterly period_end -> value
    current_fs: dict[pd.Timestamp, pd.Timestamp] = {}  # quarterly period_end -> first_seen
    annual: dict[pd.Timestamp, float] = {}         # yearly period_end -> value
    out_rows: list[dict] = []

    for kd, stream, period_end, value, first_seen in events:
        if stream == "q":
            current[period_end] = value
            current_fs[period_end] = pd.Timestamp(first_seen) if first_seen is not None and not pd.isna(first_seen) else pd.NaT
        else:
            annual[period_end] = value

        # Visible quarterly period_ends, newest first.
        periods = sorted(current.keys())
        if not periods and not annual:
            continue

        mrq_pe = periods[-1] if periods else pd.NaT
        mrq_val = current.get(mrq_pe, np.nan) if periods else np.nan
        mrq_fs = current_fs.get(mrq_pe, pd.NaT) if periods else pd.NaT

        ttm_val, ttm_pe = _ttm(current, periods)
        if np.isnan(ttm_val) and ttm_fallback_annual and annual:
            ay = sorted(annual.keys())
            ttm_pe = ay[-1]
            ttm_val = annual[ttm_pe]

        yoy_val, yoy_pe = _yoy(current, periods, mrq_pe)
        ttm_yoy_val, ttm_yoy_pe = _ttm_yoy(current, periods)

        out_rows.append({"knowledge_date": kd, "view": "mrq",
                         "value": mrq_val, "sel_period_end": mrq_pe,
                         "sel_first_seen": mrq_fs})
        out_rows.append({"knowledge_date": kd, "view": "ttm",
                         "value": ttm_val, "sel_period_end": ttm_pe,
                         "sel_first_seen": pd.NaT})
        out_rows.append({"knowledge_date": kd, "view": "yoy",
                         "value": yoy_val, "sel_period_end": yoy_pe,
                         "sel_first_seen": pd.NaT})
        out_rows.append({"knowledge_date": kd, "view": "ttm_yoy",
                         "value": ttm_yoy_val, "sel_period_end": ttm_yoy_pe,
                         "sel_first_seen": pd.NaT})

    if not out_rows:
        return pd.DataFrame(
            columns=["knowledge_date", "view", "value", "sel_period_end",
                     "sel_first_seen"])
    return pd.DataFrame(out_rows)


def _consecutive_run(periods: list[pd.Timestamp], end_idx: int
                     ) -> Optional[list[pd.Timestamp]]:
    """Return the 4 period_ends ending at ``periods[end_idx]`` iff they form a
    consecutive fiscal sequence (adjacent spacing 80–100 days), else None.

    ``periods`` is sorted ascending.
    """
    if end_idx < 3:
        return None
    window = periods[end_idx - 3: end_idx + 1]
    for a, b in zip(window[:-1], window[1:]):
        gap = (b - a).days
        if not (_TTM_MIN_GAP <= gap <= _TTM_MAX_GAP):
            return None
    return window


def _ttm(current: dict, periods: list[pd.Timestamp]
         ) -> tuple[float, pd.Timestamp]:
    """Sum of the 4 newest visible consecutive quarters; NaN otherwise. Selected
    period_end is the newest constituent (drives staleness)."""
    if len(periods) < 4:
        return np.nan, pd.NaT
    window = _consecutive_run(periods, len(periods) - 1)
    if window is None:
        return np.nan, pd.NaT
    total = float(np.sum([current[p] for p in window]))
    return total, window[-1]


def _yoy(current: dict, periods: list[pd.Timestamp], mrq_pe) -> tuple[float, pd.Timestamp]:
    """Value of the same-quarter prior-year period (365 ± 20 days before MRQ)."""
    if mrq_pe is pd.NaT or pd.isna(mrq_pe):
        return np.nan, pd.NaT
    lo = mrq_pe - pd.Timedelta(days=_YOY_TARGET + _YOY_TOL)
    hi = mrq_pe - pd.Timedelta(days=_YOY_TARGET - _YOY_TOL)
    cands = [p for p in periods if lo <= p <= hi]
    if not cands:
        return np.nan, pd.NaT
    # Closest to exactly one year prior.
    target = mrq_pe - pd.Timedelta(days=_YOY_TARGET)
    prior = min(cands, key=lambda p: abs((p - target).days))
    # Staleness must reflect the *current* period, not the year-old prior.
    return current[prior], mrq_pe


def _ttm_yoy(current: dict, periods: list[pd.Timestamp]) -> tuple[float, pd.Timestamp]:
    """TTM built from the 4 quarters one year earlier than the current TTM.

    The prior-year TTM window ends at the period whose end is one year before
    the current TTM's newest constituent (same 80–100d consecutive rule).
    """
    if len(periods) < 4:
        return np.nan, pd.NaT
    cur_window = _consecutive_run(periods, len(periods) - 1)
    if cur_window is None:
        return np.nan, pd.NaT
    cur_newest = cur_window[-1]
    lo = cur_newest - pd.Timedelta(days=_YOY_TARGET + _YOY_TOL)
    hi = cur_newest - pd.Timedelta(days=_YOY_TARGET - _YOY_TOL)
    # Find the period one year before cur_newest and its consecutive run.
    cands = [i for i, p in enumerate(periods) if lo <= p <= hi]
    if not cands:
        return np.nan, pd.NaT
    target = cur_newest - pd.Timedelta(days=_YOY_TARGET)
    end_idx = min(cands, key=lambda i: abs((periods[i] - target).days))
    prior_window = _consecutive_run(periods, end_idx)
    if prior_window is None:
        return np.nan, pd.NaT
    total = float(np.sum([current[p] for p in prior_window]))
    # Staleness keyed on the current TTM period (this is a "now vs year-ago"
    # comparison value attached to the current knowledge state).
    return total, cur_newest


# ── step-join one event series to the symbol's dates ─────────────────────────
def _step_join(events: pd.DataFrame, dates: pd.DatetimeIndex, *,
               staleness_days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict-inequality as-of join of a single view's events to ``dates``.

    Returns ``(values, sel_period_end, sel_first_seen)`` aligned to ``dates``. A
    value with knowledge date D is first usable on the next date
    (allow_exact_matches=False). Staleness (``date - sel_period_end >
    staleness_days``) is applied here. ``sel_first_seen`` is the observation date
    of the version that supplied the joined value (NaT for views that do not
    carry it); market_cap uses it to correct the share count for splits.
    """
    n = len(dates)
    nat = np.array([np.datetime64("NaT")] * n, dtype="datetime64[ns]")
    if events.empty:
        return np.full(n, np.nan), nat.copy(), nat.copy()

    ev = events.sort_values("knowledge_date", kind="mergesort")
    # pandas 3 preserves input resolution; merge_asof requires matching units.
    ev = ev.assign(knowledge_date=ev["knowledge_date"].astype("datetime64[ns]"))
    left = pd.DataFrame({"date": dates.as_unit("ns")})
    joined = pd.merge_asof(
        left, ev.rename(columns={"knowledge_date": "date"}),
        on="date", direction="backward", allow_exact_matches=False,
    )
    vals = pd.to_numeric(joined["value"], errors="coerce").to_numpy(dtype="float64")
    sel = pd.to_datetime(joined["sel_period_end"]).to_numpy()
    if "sel_first_seen" in joined.columns:
        sel_fs = pd.to_datetime(joined["sel_first_seen"]).to_numpy()
    else:
        sel_fs = nat.copy()

    # Staleness cutoff.
    age = (dates.to_numpy().astype("datetime64[ns]") - sel).astype("timedelta64[D]").astype("float64")
    stale = age > float(staleness_days)
    vals = np.where(stale, np.nan, vals)
    return vals, sel, sel_fs


# ── market_cap ───────────────────────────────────────────────────────────────
def _cumulative_split_factor(splits: pd.DataFrame, share_first_seen: pd.Series,
                             dates: pd.DatetimeIndex) -> np.ndarray:
    """De-adjust the stored (snapshot-basis) share count back to date D's basis.

    EODHD ``commonStockSharesOutstanding`` is retroactively split-adjusted to the
    vendor-snapshot basis of the *observation* that supplied the version, i.e.
    the version's ``first_seen``. A version observed at ``first_seen`` therefore
    already reflects every split up to ``first_seen``. To value it at an earlier
    date D we must UNDO the splits that occurred in ``(D, first_seen]``:

        shares_true(D) = shares_stored / prod(split ratios in (D, first_seen])

    so ``market_cap = close_raw(D) × shares_stored × factor`` with

        factor = 1 / prod(split ratios in (D, first_seen]).

    Correct for both eras: in the backfilled era ``first_seen`` is the snapshot
    date, so every split since D is undone; in the live era a version observed
    before a later split has ``first_seen`` before that split, the interval
    ``(D, first_seen]`` excludes it, and the factor is 1 (value already on D's
    basis). ``share_first_seen`` is the MRQ shares version's first_seen per date.
    """
    n = len(dates)
    if splits is None or splits.empty:
        return np.ones(n)
    s = splits.dropna(subset=["date", "ratio"]).sort_values("date")
    sdates = s["date"].to_numpy().astype("datetime64[ns]")
    sratios = s["ratio"].to_numpy(dtype="float64")
    d_arr = dates.to_numpy().astype("datetime64[ns]")
    fs_arr = pd.to_datetime(share_first_seen).to_numpy().astype("datetime64[ns]")

    # Prefix product of split ratios ordered by split date.
    prefix = np.concatenate([[1.0], np.cumprod(sratios)])  # prefix[k] = prod first k
    # For each date: divide by prod(ratios with D < split_date <= first_seen)
    #   prod = prefix[#(split<=first_seen)] / prefix[#(split<=D)]
    #   factor = 1 / prod
    out = np.ones(n)
    for i in range(n):
        fs = fs_arr[i]
        d = d_arr[i]
        if np.isnat(fs) or np.isnat(d):
            out[i] = 1.0
            continue
        n_le_fs = int(np.searchsorted(sdates, fs, side="right"))
        n_le_d = int(np.searchsorted(sdates, d, side="right"))
        ratio_prod = prefix[n_le_fs] / prefix[n_le_d]
        # A version observed before D (fs < D) has no splits in (D, fs];
        # guard against a negative interval producing a spurious < 1 factor.
        if n_le_fs <= n_le_d:
            out[i] = 1.0
        else:
            out[i] = 1.0 / ratio_prod
    return out


# ── main entry point ─────────────────────────────────────────────────────────
def compute_for_index(*, row_index: pd.MultiIndex,
                      fields: Sequence[str], store: FundamentalsStore,
                      close_raw: Optional[pd.DataFrame],
                      trading_currency: Optional[dict],
                      report_lag: Optional[tuple[int, int]] = None,
                      staleness_days: int = 455,
                      ttm_fallback_annual: bool = False,
                      reuse_start: Optional[dict] = None,
                      ) -> pd.DataFrame:
    """Compute PIT fundamental fields/ratios for a finalized ``(Date, symbol)``
    index (frozen interface, plan T5). See the module docstring for the contract.
    """
    fields = list(fields)
    ratio_order, base_views = _validate_and_collect(fields)

    symbols = sorted({s for _, s in row_index})
    reuse_start = reuse_start or {}
    trading_currency = trading_currency or {}

    statements = store.read_statements(symbols)

    # Per-symbol resolved series: dict[symbol] -> dict[input_name] -> np.ndarray
    # aligned to that symbol's dates (order preserved from row_index).
    per_symbol_dates: dict[str, pd.DatetimeIndex] = {}
    per_symbol_pos: dict[str, np.ndarray] = {}  # positions into the output frame

    # Precompute the position of each (date, symbol) row for fast scatter.
    idx_frame = row_index.to_frame(index=False)
    idx_frame.columns = ["_date", "_sym"]
    idx_frame["_pos"] = np.arange(len(idx_frame))
    for sym, grp in idx_frame.groupby("_sym", sort=False):
        d = pd.DatetimeIndex(pd.to_datetime(grp["_date"].to_numpy()))
        per_symbol_dates[sym] = d
        per_symbol_pos[sym] = grp["_pos"].to_numpy()

    n_out = len(row_index)
    out = pd.DataFrame(index=range(n_out))

    # Warn-once currency accounting.
    assumed_match_syms: list[str] = []
    mismatch_syms: list[str] = []
    multi_ccy_syms: list[str] = []
    # Warn-once missing-shares accounting (F10): symbols where market_cap was
    # requested but no shares_outstanding value was ever available.
    missing_shares_syms: list[str] = []

    needs_ccy = any(R.REGISTRY[r].needs_currency_match for r in ratio_order)

    for sym in symbols:
        dates = per_symbol_dates[sym]
        pos = per_symbol_pos[sym]
        st = statements.get(sym)
        if st is None:
            st = pd.DataFrame(columns=store.read_statements([sym])[sym].columns)

        # reuse-map masking: everything before the entity start is NaN.
        rstart = reuse_start.get(sym)
        reuse_mask = None
        if rstart is not None and len(dates):
            reuse_mask = dates.to_numpy() < np.datetime64(pd.Timestamp(rstart))

        # Statement currencies present for this symbol (normalized, deduped).
        # F2: the guard is PIT-safe by construction — "more than one distinct
        # normalized currency anywhere in the symbol's rows" is a symbol-level
        # property, so no future row can flip a historical value on or off.
        distinct_ccy: list = []
        stmt_ccy = None
        if st is not None and not st.empty:
            ccy_norm = st["currency"].map(_normalize_currency).dropna()
            distinct_ccy = sorted(set(ccy_norm))
            if distinct_ccy:
                stmt_ccy = distinct_ccy[0]

        # Currency guard resolution for this symbol.
        currency_ok = True
        if needs_ccy:
            if len(distinct_ccy) > 1:
                # Mixed statement currencies: fail all valuation ratios closed
                # for the whole window (F2 fail-closed ambiguity rule).
                multi_ccy_syms.append(sym)
                currency_ok = False
            else:
                tc = _normalize_currency(trading_currency.get(sym)) if sym in trading_currency else None
                if sym not in trading_currency:
                    assumed_match_syms.append(sym)
                    currency_ok = True
                elif stmt_ccy is not None and tc is not None and stmt_ccy != tc:
                    mismatch_syms.append(sym)
                    currency_ok = False

        # Resolve every needed base view for this symbol.
        resolved: dict[str, np.ndarray] = {}
        # Also track selected period_end for shares_outstanding (market_cap).
        shares_pe = None

        # Group statement rows by base field once, attaching knowledge dates.
        st_kd = None
        if st is not None and not st.empty:
            st_kd = st.copy()
            st_kd["kdate"] = _knowledge_dates(st_kd, report_lag)

        events_cache: dict[str, pd.DataFrame] = {}

        def _events_for(base: str) -> pd.DataFrame:
            if base in events_cache:
                return events_cache[base]
            if st_kd is None:
                ev = _view_events(
                    pd.DataFrame(columns=list(st.columns) + ["kdate"]),
                    ttm_fallback_annual=ttm_fallback_annual)
            else:
                sub = st_kd[st_kd["field"] == base]
                ev = _view_events(sub, ttm_fallback_annual=ttm_fallback_annual)
            events_cache[base] = ev
            return ev

        # market_cap needs shares_outstanding mrq value + its period_end.
        need_market_cap = any(
            _MARKET_CAP in R._input_closure(r) or r == _MARKET_CAP
            for r in ratio_order
        ) or (_MARKET_CAP in fields)

        for base, view in base_views:
            ev_all = _events_for(base)
            ev_view = ev_all[ev_all["view"] == view] if not ev_all.empty else ev_all
            vals, sel, _sel_fs = _step_join(ev_view, dates, staleness_days=staleness_days)
            if reuse_mask is not None:
                vals = np.where(reuse_mask, np.nan, vals)
            resolved[f"{base}" if view == "mrq" else f"{base}_{view}"] = vals

        need_per_share = any("shares_outstanding" in R.REGISTRY[r].inputs
                             for r in ratio_order if r != _MARKET_CAP)
        date_d_shares = None
        # Both valuation and per-share ratios use the same date-D share basis.
        if need_market_cap or need_per_share:
            ev_shares = _events_for("shares_outstanding")
            ev_shares_mrq = ev_shares[ev_shares["view"] == "mrq"] if not ev_shares.empty else ev_shares
            sh_vals, sh_pe, sh_fs = _step_join(ev_shares_mrq, dates,
                                               staleness_days=staleness_days)
            if reuse_mask is not None:
                sh_vals = np.where(reuse_mask, np.nan, sh_vals)
            # F10: market_cap requested but no shares available anywhere.
            if need_market_cap and len(dates) and not np.isfinite(sh_vals).any():
                missing_shares_syms.append(sym)
            splits = store.read_splits(sym)
            factor = _cumulative_split_factor(splits, pd.Series(sh_fs), dates)
            date_d_shares = sh_vals * factor
            if need_market_cap:
                close_series = _close_for(close_raw, sym, dates)
                mc = close_series * date_d_shares
                if not currency_ok:
                    mc = np.full(len(dates), np.nan)
                if reuse_mask is not None:
                    mc = np.where(reuse_mask, np.nan, mc)
                resolved[_MARKET_CAP] = mc

        # close_raw as a directly requestable input.
        if _CLOSE_RAW in fields or any(
                _CLOSE_RAW in R.REGISTRY[r].inputs for r in ratio_order):
            resolved[_CLOSE_RAW] = _close_for(close_raw, sym, dates)

        # Evaluate ratios in topo order on aligned Series.
        sym_index = pd.RangeIndex(len(dates))
        series_pool: dict[str, pd.Series] = {
            k: pd.Series(v, index=sym_index) for k, v in resolved.items()
        }
        for rname in ratio_order:
            spec = R.REGISTRY[rname]
            if spec.func is None:  # market_cap already in resolved/pool
                continue
            args = []
            for inp in spec.inputs:
                if inp == "shares_outstanding" and date_d_shares is not None:
                    args.append(pd.Series(date_d_shares, index=sym_index))
                elif inp in series_pool:
                    args.append(series_pool[inp])
                else:
                    # Missing input (e.g. a base view we did not pre-collect) ->
                    # all-NaN; keeps ratios total.
                    args.append(pd.Series(np.nan, index=sym_index))
            result = spec.func(*args)
            result = pd.to_numeric(pd.Series(result, index=sym_index),
                                   errors="coerce")
            if spec.needs_currency_match and not currency_ok:
                result = pd.Series(np.nan, index=sym_index)
            series_pool[rname] = result

        # Scatter requested fields into the output frame for this symbol.
        for f in fields:
            if f not in out.columns:
                out[f] = np.nan
            src = series_pool.get(f)
            if src is None:
                # Direct base field (no ratio, no market_cap) is in resolved.
                if f in resolved:
                    src = pd.Series(resolved[f], index=sym_index)
                else:
                    src = pd.Series(np.nan, index=sym_index)
            out.loc[pos, f] = src.to_numpy()

    # Warn-once summaries (spec §6).
    if assumed_match_syms:
        log.warning(
            "fundamentals currency guard: assumed currency match for %d symbol(s) "
            "with no trading_currency entry (e.g. %s)",
            len(assumed_match_syms), ", ".join(assumed_match_syms[:5]),
        )
    if mismatch_syms:
        log.warning(
            "fundamentals currency guard: %d symbol(s) failed valuation ratios "
            "closed on statement/trading currency mismatch (e.g. %s)",
            len(mismatch_syms), ", ".join(mismatch_syms[:5]),
        )
    if multi_ccy_syms:
        log.warning(
            "fundamentals currency guard: %d symbol(s) failed valuation ratios "
            "closed on MIXED statement currencies (more than one distinct "
            "currency in the statement rows; e.g. %s)",
            len(multi_ccy_syms), ", ".join(multi_ccy_syms[:5]),
        )
    if missing_shares_syms:
        log.warning(
            "fundamentals market_cap: %d symbol(s) had market_cap requested but "
            "no shares_outstanding available; market_cap/valuation ratios are "
            "NaN for them (e.g. %s)",
            len(missing_shares_syms), ", ".join(missing_shares_syms[:5]),
        )

    out.index = row_index
    return out[list(fields)]


def _close_for(close_raw: Optional[pd.DataFrame], sym: str,
               dates: pd.DatetimeIndex) -> np.ndarray:
    """Unadjusted close aligned to ``dates`` for ``sym`` from the wide frame.

    Missing frame/column -> all-NaN (market_cap becomes NaN, ratios follow).
    """
    n = len(dates)
    if close_raw is None or sym not in close_raw.columns:
        return np.full(n, np.nan)
    col = close_raw[sym]
    col = col[~col.index.duplicated(keep="last")]
    return col.reindex(dates).to_numpy(dtype="float64")
