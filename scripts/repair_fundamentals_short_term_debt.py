"""One-off B3 repair: change only parsed short_term_debt values, preserving PIT dates.

Back up <path>/eodhd/fundamentals/statements first. The default is a dry run;
--write atomically replaces affected statement files. No network calls.
"""
import argparse
from pathlib import Path

import pandas as pd

from photondata._fundamentals.fields import parse_eodhd_payload
from photondata._fundamentals.store import FundamentalsStore


def repair(root, *, write=False):
    store = FundamentalsStore(root, source="eodhd")
    counts = {"files_changed": 0, "rows_changed": 0, "rows_dropped": 0}
    for path in sorted((Path(root) / "eodhd/fundamentals/statements").glob("*.parquet")):
        symbol = path.stem
        with store._pq.file_lock("eodhd", path):
            original = pd.read_parquet(path)
            mask = original["field"].eq("short_term_debt")
            if not mask.any():
                continue
            payload = store._read_json_gz(store._raw_path(symbol))
            parsed = parse_eodhd_payload(payload, symbol=symbol)
            values = parsed.loc[parsed["field"].eq("short_term_debt")].set_index(["freq", "period_end"])["value"]
            keys = pd.MultiIndex.from_frame(original.loc[mask, ["freq", "period_end"]])
            corrected = original.copy()
            corrected.loc[mask, "value"] = values.reindex(keys).to_numpy()
            dropped = mask & corrected["value"].isna()
            changed = mask & original["value"].ne(corrected["value"])
            if not changed.any():
                continue
            counts["files_changed"] += 1
            counts["rows_changed"] += int((changed & ~dropped).sum())
            counts["rows_dropped"] += int(dropped.sum())
            if write:
                store._pq.write_parquet_atomic(path, corrected.loc[~dropped].reset_index(drop=True))
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, help="FlexData store root")
    parser.add_argument("--write", action="store_true", help="Apply after backing up statements; otherwise dry run")
    args = parser.parse_args(argv)
    counts = repair(args.path, write=args.write)
    print("write" if args.write else "dry-run", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
