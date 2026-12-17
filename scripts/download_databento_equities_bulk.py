"""Bulk download of Databento equities 1m OHLCV for all XNAS.ITCH symbols.

Chunks by month, resolves instrument_id → ticker via symbology API,
stores per-symbol parquet files in the FlexData store.

Usage:
    python3 -m photondata.scripts.download_databento_equities_bulk [--start 2018-05-01] [--end 2026-03-31] [--resume] [--daily] [--with-adjustments] [--with-reference]
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path
import pandas as pd

log = logging.getLogger("flexdata.bulk_download")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DATASET = "XNAS.ITCH"
SOURCE = "databento/equities"
PROGRESS_FILE = "databento_bulk_progress.json"


def _get_api_key():
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        from photondata.config import get_secret
        key = get_secret("databento_api_key", "DATABENTO_API_KEY")
    return key


def _month_ranges(start: str, end: str) -> list[tuple[str, str]]:
    s = pd.Timestamp(start).normalize()
    e = pd.Timestamp(end).normalize()
    ranges = []
    cur = s
    while cur <= e:
        month_end = (cur + pd.offsets.MonthEnd(1)).normalize()
        chunk_end = min(month_end, e)
        ranges.append((str(cur.date()), str(chunk_end.date())))
        cur = (month_end + pd.Timedelta(days=1)).normalize()
    return ranges


def _resolve_symbols(hist, instrument_ids: list[int], start: str, end: str,
                     *, batch_size: int = 200, max_retries: int = 5) -> pd.DataFrame:
    """Resolve all ticker intervals in the requested inclusive date range."""
    end_exclusive = str((pd.Timestamp(end) + pd.Timedelta(days=1)).date())
    intervals = []
    for i in range(0, len(instrument_ids), batch_size):
        batch = instrument_ids[i:i + batch_size]
        for attempt in range(1, max_retries + 1):
            try:
                result = hist.symbology.resolve(
                    dataset=DATASET, symbols=batch,
                    stype_in="instrument_id", stype_out="raw_symbol",
                    start_date=start, end_date=end_exclusive,
                )
                for iid_str, entries in result.get("result", {}).items():
                    for entry in entries:
                        intervals.append((int(iid_str), pd.Timestamp(entry["d0"]),
                                          pd.Timestamp(entry["d1"]), entry["s"]))
                break
            except Exception as exc:
                if attempt == max_retries:
                    log.error("  Symbology batch %d-%d failed after %d attempts: %s",
                              i, i + len(batch), max_retries, exc)
                    raise
                wait = 15 * attempt
                log.warning("  Symbology batch %d-%d attempt %d/%d failed (%s), retrying in %ds",
                            i, i + len(batch), attempt, max_retries, exc, wait)
                time.sleep(wait)
    return pd.DataFrame(intervals, columns=["instrument_id", "d0", "d1", "ticker"])


def _load_progress(store_root: Path) -> dict:
    path = store_root / PROGRESS_FILE
    if path.exists():
        return json.loads(path.read_text())
    return {"completed_months": []}


def _save_progress(store_root: Path, progress: dict):
    path = store_root / PROGRESS_FILE
    path.write_text(json.dumps(progress, indent=2))


def _fetch_month_raw(hist, month_start: str, month_end: str) -> pd.DataFrame:
    """Download raw OHLCV data for one month. Separated so retries don't re-download."""
    end_exclusive = str((pd.Timestamp(month_end) + pd.Timedelta(days=1)).date())
    log.info("  Downloading %s to %s ...", month_start, month_end)
    t0 = time.time()
    data = hist.timeseries.get_range(
        dataset=DATASET, schema="ohlcv-1m", stype_in="raw_symbol",
        symbols="ALL_SYMBOLS", start=month_start, end=end_exclusive,
    )
    df = data.to_df().reset_index()
    log.info("  Got %s rows in %.1fs", f"{len(df):,}", time.time() - t0)
    return df


def _resolve_and_store(hist, store, df: pd.DataFrame, month_start: str, month_end: str) -> dict:
    """Resolve instrument_ids and store per-symbol. Retried independently of download."""
    unique_iids = df["instrument_id"].unique().tolist()
    log.info("  Resolving %d instrument_ids...", len(unique_iids))
    intervals = _resolve_symbols(hist, unique_iids, month_start, month_end)
    df = df.copy()
    df["_date"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(None).dt.normalize().astype("datetime64[ns]")
    if intervals.empty:
        df["ticker"] = None
    else:
        # Join only distinct id/day pairs, rather than every intraday bar.
        pairs = df[["instrument_id", "_date"]].drop_duplicates().sort_values("_date")
        intervals["instrument_id"] = intervals["instrument_id"].astype(df["instrument_id"].dtype)
        intervals[["d0", "d1"]] = intervals[["d0", "d1"]].astype("datetime64[ns]")   # one resolution for merge_asof
        mapped = pd.merge_asof(pairs, intervals.sort_values("d0"),
                               left_on="_date", right_on="d0", by="instrument_id")
        mapped.loc[mapped["_date"] >= mapped["d1"], "ticker"] = None
        df = df.merge(mapped[["instrument_id", "_date", "ticker"]],
                      on=["instrument_id", "_date"], how="left", validate="many_to_one")
    unresolved = sorted(int(iid) for iid in df.loc[df["ticker"].isna(), "instrument_id"].unique())
    if unresolved:
        log.warning("  Unresolved instrument_ids for %s: %s", month_start, unresolved)
    df = df.dropna(subset=["ticker"])
    if df.empty:
        log.warning("  No symbols resolved for %s", month_start)
        return {"rows": 0, "symbols": 0, "failed": len(unresolved),
                "failed_symbols": [], "unresolved_instrument_ids": unresolved}
    out = pd.DataFrame()
    out["time"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(None)
    out["symbol"] = df["ticker"].str.upper()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(df[col], errors="coerce")
    out["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    symbols_stored, failed_symbols = 0, []
    for sym, grp in out.groupby("symbol"):
        grp_sorted = grp.sort_values("time").reset_index(drop=True)
        try:
            store.upsert_symbol(SOURCE, sym, grp_sorted, "1m", False)
            symbols_stored += 1
        except Exception as exc:
            failed_symbols.append(sym)
            log.warning("  Failed to store %s: %s", sym, exc)
    symbols_failed = len(failed_symbols)
    if symbols_failed:
        log.warning("  %d symbols failed to store for %s", symbols_failed, month_start)
    log.info("  Stored %d symbols (%d failed), %s rows for %s",
             symbols_stored, symbols_failed, f"{len(out):,}", month_start)
    return {"rows": len(out), "symbols": symbols_stored,
            "failed": symbols_failed + len(unresolved), "failed_symbols": failed_symbols,
            "unresolved_instrument_ids": unresolved}


def download_month(hist, store, month_start: str, month_end: str) -> dict:
    """Download one month, resolve symbols, store per-symbol.
    Download and resolve+store are separated so retries don't re-download ~20M+ rows.
    """
    df = _fetch_month_raw(hist, month_start, month_end)
    if df.empty:
        log.info("  No data for %s", month_start)
        return {"rows": 0, "symbols": 0, "failed": 0}
    resolve_retries = 3
    for attempt in range(1, resolve_retries + 1):
        try:
            return _resolve_and_store(hist, store, df, month_start, month_end)
        except Exception as exc:
            if attempt == resolve_retries:
                raise
            wait = 30 * attempt
            log.warning("  Resolve+store attempt %d/%d failed (%s), retrying in %ds",
                        attempt, resolve_retries, exc, wait)
            time.sleep(wait)


def _post_process_symbols(
    fd,  # noqa: ARG001
    db_conn,
    store,
    symbols: list[str],
    start: str,
    end: str,
    *,
    daily: bool = False,
    with_adjustments: bool = False,
    with_reference: bool = False,
):
    """Merge new raw/reference rows and rebuild adjusted from the complete inputs."""
    from photondata.core import _compute_cum_factors

    def merge_reference(kind, sym, new):
        path = store._reference_path(SOURCE, kind, sym)
        with store.file_lock(SOURCE, path):
            old = store.read_reference(SOURCE, kind, symbol=sym)
            merged = pd.concat([old, new], ignore_index=True)
            if not merged.empty:
                keys = [c for c in ("time", "symbol", "event", "event_subtype", "detail")
                        if c in merged.columns]
                merged = merged.drop_duplicates(subset=keys, keep="last").sort_values("time")
                store.write_reference(SOURCE, kind, merged, symbol=sym)
            return merged

    for sym in symbols:
        if daily:
            try:
                df = db_conn.download_equities_bars([sym], start, end, schema="ohlcv-1d", dataset=DATASET)
                if not df.empty:
                    store.upsert_symbol(SOURCE, sym, df, "1d", False)
                    log.info("  [daily] %s: %d rows", sym, len(df))
            except Exception as exc:
                log.warning("  [daily] %s failed: %s", sym, exc)
        if with_adjustments:
            try:
                factors = merge_reference("adjustment_factors", sym,
                                          db_conn.download_adjustment_factors([sym], start, end))
                if store._symbol_path(SOURCE, "1d", False, sym).exists():
                    raw = store.read_symbol(SOURCE, sym, "1d", False).reset_index()
                    dates = pd.to_datetime(raw["time"]).dt.normalize()
                    factor_end = pd.to_datetime(factors["time"]).max() if not factors.empty else dates.max()
                    cum = _compute_cum_factors(factors.rename(columns={"time": "ex_date"}),
                                               dates.min(), max(dates.max(), factor_end))
                    adj = raw.copy()
                    mapped = dates.map(cum)
                    for col in ("open", "high", "low", "close"):
                        adj[col] = raw[col] * mapped.values
                    store.write_symbol(SOURCE, sym, adj, "1d", True)
                log.info("  [adj] %s: %d factors", sym, len(factors))
            except Exception as exc:
                log.warning("  [adj] %s failed: %s", sym, exc)
        if with_reference:
            try:
                actions = db_conn.download_corporate_actions([sym], start, end)
                merge_reference("corporate_actions", sym, actions)
                log.info("  [ref] %s: %d actions", sym, len(actions))
            except Exception as exc:
                log.warning("  [ref] %s failed: %s", sym, exc)


def main():
    parser = argparse.ArgumentParser(description="Bulk download Databento equities 1m")
    parser.add_argument("--start", default="2018-05-01")
    parser.add_argument("--end", default=str(pd.Timestamp.now().date()))
    parser.add_argument("--resume", action="store_true", help="Resume from last completed month")
    parser.add_argument("--daily", action="store_true",
                        help="Also download daily OHLCV (raw + adjusted via Reference API)")
    parser.add_argument("--with-adjustments", action="store_true",
                        help="Download adjustment factors for each symbol")
    parser.add_argument("--with-reference", action="store_true",
                        help="Download corporate actions for each symbol")
    args = parser.parse_args()
    import databento as db
    from photondata import FlexData
    api_key = _get_api_key()
    hist = db.Historical(key=api_key)
    fd = FlexData(show_progress=False)
    fd._store.set_intraday_time_basis_utc(SOURCE)
    store_root = fd.path
    progress = _load_progress(store_root)
    months = _month_ranges(args.start, args.end)
    total_rows, total_syms = 0, 0
    max_retries = 5
    t_start = time.time()
    log.info("Starting bulk download: %s to %s (%d months)", args.start, args.end, len(months))
    failed_months = []
    for i, (ms, me) in enumerate(months):
        month_key = f"{ms[:7]}"
        if args.resume and month_key in progress["completed_months"]:
            log.info("Skipping %s (already completed)", month_key)
            continue
        # A rerun invalidates an old completion until this attempt succeeds.
        progress["completed_months"] = [m for m in progress["completed_months"] if m != month_key]
        _save_progress(store_root, progress)
        log.info("=== Month %d/%d: %s ===", i + 1, len(months), month_key)
        for attempt in range(1, max_retries + 1):
            try:
                result = download_month(hist, fd._store, ms, me)
                total_rows += result["rows"]
                total_syms = max(total_syms, result["symbols"])
                if result["failed"] == 0 and result["symbols"] > 0:
                    progress["completed_months"].append(month_key)
                    progress.get("failed_months", {}).pop(month_key, None)
                else:
                    failed_months.append(month_key)
                    progress.setdefault("failed_months", {})[month_key] = result
                _save_progress(store_root, progress)
                break
            except Exception as exc:
                log.error("Attempt %d/%d failed on %s: %s", attempt, max_retries, month_key, exc)
                if attempt < max_retries:
                    wait = 30 * attempt
                    log.info("  Retrying in %ds...", wait)
                    time.sleep(wait)
                else:
                    log.error("  Giving up on %s after %d attempts", month_key, max_retries)
                    failed_months.append(month_key)
                    progress.setdefault("failed_months", {})[month_key] = {"error": str(exc)}
                    _save_progress(store_root, progress)
    elapsed = time.time() - t_start
    if args.daily or args.with_adjustments or args.with_reference:
        from photondata.connectors.databento import DatabentoConnector
        db_conn = DatabentoConnector(api_key=api_key)
        all_symbols = sorted(fd._store.list_symbols(SOURCE, "1m", adjusted=False))
        log.info("Post-processing %d symbols (daily=%s, adjustments=%s, reference=%s)",
                 len(all_symbols), args.daily, args.with_adjustments, args.with_reference)
        _post_process_symbols(fd, db_conn, fd._store, all_symbols,
                              args.start, args.end,
                              daily=args.daily,
                              with_adjustments=args.with_adjustments,
                              with_reference=args.with_reference)
    if failed_months:
        log.warning("Failed months: %s — rerun with --resume to retry", ", ".join(failed_months))
    log.info("=== DONE === %s total rows, %d max symbols/month, %d failed months, %.1f min elapsed",
             f"{total_rows:,}", total_syms, len(failed_months), elapsed / 60)


if __name__ == "__main__":
    main()
