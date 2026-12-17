"""Read-only scan: stored Binance USD-M bars at or after a contract's delisting.

Delisting date = exchangeInfo deliveryDate for contracts whose status is not TRADING (one public
fapi call, skipped while the host-wide Binance ban file says banned; or pass --exchange-info FILE).
Symbols stored here but absent from exchangeInfo have no official date; for them the scan reports
a trailing run of flat zero-volume bars of at least --min-flat-days as "inferred".
"padding_bars" (flat zero-volume bars at or after the cut) is what the repair removes; the few
real settlement trades just after deliveryDate stay. Nothing in the store is written.

    python -m photondata.scripts.scan_post_delisting_bars [--path ROOT] [--exchange-info FILE] [--csv OUT]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from photondata.connectors.binance_vision import (
    BinanceVisionConnector, delisted_from_exchange_info, delisting_padding,
)

SOURCE = Path("binance/crypto")
COLUMNS = ["time", "open", "high", "low", "close", "volume"]


def default_root() -> Path:
    return Path(os.environ.get("FLEXDATA_PATH") or Path.home() / "data" / "flexdata")


def load_exchange_info(path=None) -> dict:
    if path:
        return json.loads(Path(path).read_text())
    return BinanceVisionConnector()._fetch_um_exchange_info()


def _flat(bars: pd.DataFrame) -> pd.Series:
    return delisting_padding(bars, bars["time"].min())


def bar_files(root: Path):
    """(timeframe, symbol, path) for every stored raw bar file; funding is not bars."""
    for tf_dir in sorted((root / SOURCE / "bars").iterdir()):
        if tf_dir.name == "funding" or not (tf_dir / "raw").is_dir():
            continue
        for path in sorted((tf_dir / "raw").glob("*.parquet")):
            yield tf_dir.name, path.stem, path


def cut_points(info: dict, symbols: set[str], now=None) -> dict[str, tuple[pd.Timestamp, str]]:
    """{symbol: (cut, basis)} for official delistings; absent symbols are handled per file."""
    listed = {str(s["symbol"]).upper() for s in info.get("symbols", [])}
    cuts = {sym: (ts, "exchangeInfo") for sym, ts in delisted_from_exchange_info(info, now).items()}
    return {s: cuts[s] for s in symbols if s in cuts} | {s: (None, "absent") for s in symbols - listed}


def scan(root: Path, info: dict, min_flat_days: float = 7.0, now=None) -> pd.DataFrame:
    files = list(bar_files(root))
    cuts = cut_points(info, {sym for _, sym, _ in files}, now)
    rows = []
    for tf, sym, path in files:
        if sym not in cuts:
            continue
        cut, basis = cuts[sym]
        bars = pd.read_parquet(path, columns=COLUMNS).sort_values("time")
        if cut is None:  # absent from exchangeInfo: trailing flat zero-volume run, if long enough
            live = np.flatnonzero(~_flat(bars).to_numpy())
            start = live[-1] + 1 if len(live) else 0
            if start >= len(bars):
                continue
            first_flat = bars["time"].iloc[start]
            if bars["time"].iloc[-1] - first_flat < pd.Timedelta(days=min_flat_days):
                continue
            cut, basis = first_flat, "inferred_trailing_flat"
        post = bars[bars["time"] >= cut]
        if post.empty:
            continue
        rows.append({
            "symbol": sym, "timeframe": tf, "delisting": cut, "basis": basis,
            "first_post_bar": post["time"].iloc[0], "last_post_bar": post["time"].iloc[-1],
            "post_bars": len(post), "all_flat_zero_volume": bool(_flat(post).all()),
            "non_flat_post_bars": int((~_flat(post)).sum()),
            "padding_bars": int(delisting_padding(bars, cut).sum()), "rows_total": len(bars),
            "file_bytes": path.stat().st_size, "path": str(path),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--path", type=Path, default=default_root(), help="FlexData root")
    p.add_argument("--exchange-info", help="saved fapi exchangeInfo JSON (default: one live call)")
    p.add_argument("--min-flat-days", type=float, default=7.0)
    p.add_argument("--csv", type=Path, help="write the full table here")
    args = p.parse_args(argv)
    table = scan(args.path, load_exchange_info(args.exchange_info), args.min_flat_days)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.csv, index=False)
    if table.empty:
        print("No stored bars after a delisting.")
        return table
    print(f"{table['symbol'].nunique()} symbols, {len(table)} files, {table['post_bars'].sum():,} post-delisting bars")
    print(table.groupby(["basis", "timeframe"]).agg(
        symbols=("symbol", "nunique"), bars=("post_bars", "sum"), padding=("padding_bars", "sum"),
        all_flat=("all_flat_zero_volume", "all")).to_string())
    return table


if __name__ == "__main__":
    main()
