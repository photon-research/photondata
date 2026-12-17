"""Remove the flat zero-volume padding bars stored after a Binance USD-M contract's delisting.

Uses the scan in scan_post_delisting_bars (same delisting dates). Default is a dry run that only
reports files, rows and bytes. --write first copies each affected file to
<root>/_backups/post_delisting_<YYYYMMDD>/<same relative path>, then rewrites it without the
padding rows and updates state.json. Symbols absent from exchangeInfo (inferred cut) are left
alone unless --include-inferred is given.

    python -m photondata.scripts.repair_post_delisting_bars [--path ROOT] [--exchange-info FILE] [--write]
"""
import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from photondata.connectors.binance_vision import delisting_padding
from photondata.scripts.scan_post_delisting_bars import SOURCE, default_root, load_exchange_info, scan
from photondata.storage import ParquetStore


def repair(root: Path, info: dict, *, write=False, include_inferred=False, min_flat_days=7.0):
    table = scan(root, info, min_flat_days)
    if not include_inferred and not table.empty:
        table = table[table["basis"] == "exchangeInfo"]
    store = ParquetStore(root)
    source = str(SOURCE)
    backup_root = root / "_backups" / f"post_delisting_{datetime.now(timezone.utc):%Y%m%d}"
    rows = []
    for item in table.itertuples():
        path = Path(item.path)
        with store.file_lock(source, path):
            bars = pd.read_parquet(path)
            drop = delisting_padding(bars, item.delisting)
            kept = bars[~drop].reset_index(drop=True)
            if not drop.any() or kept.empty:
                continue
            rows.append({"symbol": item.symbol, "timeframe": item.timeframe, "rows_before": len(bars),
                         "rows_removed": int(drop.sum()), "new_last_bar": kept["time"].max(),
                         "bytes_before": path.stat().st_size})
            if write:
                backup = backup_root / path.relative_to(root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup)
                store.write_parquet_atomic(path, kept)
                rows[-1]["bytes_after"] = path.stat().st_size
        if write:
            store.apply_state_updates(source, [(item.symbol, item.timeframe, False,
                                                str(kept["time"].min()), str(kept["time"].max()))])
    return pd.DataFrame(rows), backup_root


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--path", type=Path, default=default_root(), help="FlexData root")
    p.add_argument("--exchange-info", help="saved fapi exchangeInfo JSON (default: one live call)")
    p.add_argument("--include-inferred", action="store_true",
                   help="also cut symbols absent from exchangeInfo at their trailing flat run")
    p.add_argument("--min-flat-days", type=float, default=7.0)
    p.add_argument("--write", action="store_true", help="back up and rewrite (default: dry run)")
    p.add_argument("--csv", type=Path, help="write the per-file plan here")
    args = p.parse_args(argv)
    plan, backup_root = repair(args.path, load_exchange_info(args.exchange_info), write=args.write,
                               include_inferred=args.include_inferred, min_flat_days=args.min_flat_days)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        plan.to_csv(args.csv, index=False)
    mode = "WROTE" if args.write else "DRY RUN (nothing changed)"
    if plan.empty:
        print(f"{mode}: no padding bars to remove.")
        return plan
    print(f"{mode}: {len(plan)} files, {plan['symbol'].nunique()} symbols, "
          f"{plan['rows_removed'].sum():,} of {plan['rows_before'].sum():,} rows removed, "
          f"{plan['bytes_before'].sum() / 1e6:.1f} MB of files rewritten")
    print(plan.groupby("timeframe")[["rows_removed", "bytes_before"]].sum().to_string())
    if args.write:
        print(f"Backups: {backup_root}")
    return plan


if __name__ == "__main__":
    main()
