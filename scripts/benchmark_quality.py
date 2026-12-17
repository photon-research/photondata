"""Measure warm read overhead of opt-in quality modes."""
import argparse
import statistics
import time

import pandas as pd

import photondata as fd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    db = fd.open(args.path)
    common = dict(
        source=args.source,
        start=args.start,
        end=args.end,
        sync=False,
        realtime=False,
    )
    baseline = db.get(args.symbols, **common)
    source = db.get(args.symbols, quality="source", **common)
    db.get(args.symbols, quality="strict", **common)
    pd.testing.assert_frame_equal(source, baseline)

    timings = {mode: [] for mode in (None, "source", "strict")}
    for _ in range(args.repeat):
        for mode in timings:
            started = time.perf_counter()
            db.get(args.symbols, quality=mode, **common)
            timings[mode].append(time.perf_counter() - started)
    medians = {mode: statistics.median(values) for mode, values in timings.items()}
    overhead = (medians["strict"] / medians[None] - 1) * 100
    print(f"default_median_s={medians[None]:.6f}")
    print(f"source_median_s={medians['source']:.6f}")
    print(f"strict_median_s={medians['strict']:.6f}")
    print(f"strict_overhead_pct={overhead:.2f}")


if __name__ == "__main__":
    main()
