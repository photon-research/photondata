"""Small benchmark helper for flexdata workflows.

Usage:
    python -m photondata.benchmark --symbols AAPL,MSFT,GOOG --start 2018-01-01 --timeframe 1d
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import pandas as pd
from photondata.core import FlexData
from photondata.utils import is_daily_timeframe


def _parse_symbols(raw: str) -> list[str]:
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


def _timed(name: str, fn):
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    return {"step": name, "seconds": dt, "result": out}


def run_benchmark(
    *,
    path: str | None,
    source: str,
    symbols: list[str],
    start: str,
    end: str | None,
    timeframe: str,
    top: int,
    window: int,
    skip_download: bool,
    show_progress: bool,
) -> pd.DataFrame:
    db = FlexData(path, show_progress=show_progress)
    rows: list[dict] = []
    if not skip_download:
        r = _timed(
            "download",
            lambda: db.download(symbols, start=start, end=end, timeframe=timeframe, source=source),
        )
        rows.append({"step": r["step"], "seconds": r["seconds"], "details": str(r["result"])})
    r = _timed(
        "get_stacked",
        lambda: db.get(symbols, start=start, end=end, timeframe=timeframe, source=source),
    )
    n = len(r["result"]) if isinstance(r["result"], pd.DataFrame) else -1
    rows.append({"step": r["step"], "seconds": r["seconds"], "details": f"rows={n}"})
    r = _timed(
        "get_wide_close",
        lambda: db.get(symbols, start=start, end=end, timeframe=timeframe, columns="close", stack=False, source=source),
    )
    shape = r["result"].shape if isinstance(r["result"], pd.DataFrame) else None
    rows.append({"step": r["step"], "seconds": r["seconds"], "details": f"shape={shape}"})
    if is_daily_timeframe(timeframe):
        r = _timed(
            "universe_top",
            lambda: db.universe(top=top, window=window, timeframe=timeframe, source=source),
        )
        n = len(r["result"]) if isinstance(r["result"], pd.DataFrame) else -1
        rows.append({"step": r["step"], "seconds": r["seconds"], "details": f"rows={n}"})
    else:
        rows.append({"step": "universe_top", "seconds": 0.0, "details": "skipped (non-daily timeframe)"})
    r = _timed("sql_count", lambda: db.sql("SELECT count(*) AS n FROM data", timeframe=timeframe, source=source))
    n = int(r["result"]["n"].iloc[0]) if isinstance(r["result"], pd.DataFrame) and not r["result"].empty else -1
    rows.append({"step": r["step"], "seconds": r["seconds"], "details": f"n={n}"})
    r = _timed("size", lambda: db.size(source=source))
    rows.append({"step": r["step"], "seconds": r["seconds"], "details": f"rows={len(r['result'])}"})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description="Benchmark flexdata operations.")
    p.add_argument("--path", default=None, help="Local flexdata path (defaults to FLEXDATA_PATH or ~/flexdata).")
    p.add_argument("--source", default="polygon", help="Data source name.")
    p.add_argument("--symbols", default="AAPL,MSFT,GOOG", help="Comma-separated symbols.")
    p.add_argument("--start", default="2018-01-01", help="Start date.")
    p.add_argument("--end", default=None, help="End date.")
    p.add_argument("--timeframe", default="1d", help="Timeframe, e.g. 1d,1h,5m.")
    p.add_argument("--top", type=int, default=100, help="Universe top-N.")
    p.add_argument("--window", type=int, default=63, help="Universe rolling window.")
    p.add_argument("--skip-download", action="store_true", help="Skip download and benchmark reads only.")
    p.add_argument("--hide-progress", action="store_true", help="Disable progress bars.")
    args = p.parse_args()
    symbols = _parse_symbols(args.symbols)
    if not symbols:
        raise SystemExit("No symbols provided.")
    out = run_benchmark(
        path=args.path,
        source=args.source,
        symbols=symbols,
        start=args.start,
        end=args.end,
        timeframe=args.timeframe,
        top=args.top,
        window=args.window,
        skip_download=args.skip_download,
        show_progress=not args.hide_progress,
    )
    print("\nflexdata benchmark")
    print(f"path={args.path or 'default'} source={args.source} timeframe={args.timeframe} symbols={len(symbols)}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
