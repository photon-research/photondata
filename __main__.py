"""CLI entry point: python -m photondata <command>"""
import argparse
import json
import sys
import logging
import os
import uuid
from pathlib import Path


def _add_archive_common(parser, *, dataset=True):
    if dataset:
        parser.add_argument("dataset", nargs="?", default=None)
    parser.add_argument("--path", default=None, help="FlexData root (default: FLEXDATA_PATH or ~/data/flexdata)")
    parser.add_argument("--remote-root", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--work-root", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--source", default=None)
    parser.add_argument("--timeframe", default=None)
    adjustment = parser.add_mutually_exclusive_group()
    adjustment.add_argument("--raw", dest="adjusted", action="store_false")
    adjustment.add_argument("--adjusted", dest="adjusted", action="store_true")
    parser.set_defaults(adjusted=None)
    parser.add_argument("--symbols", nargs="*", default=None)


def _archive_selection(args):
    from photondata.archive import resolve_selection

    return resolve_selection(
        getattr(args, "dataset", None),
        source=getattr(args, "source", None),
        timeframe=getattr(args, "timeframe", None),
        adjusted=getattr(args, "adjusted", None),
        symbols=getattr(args, "symbols", None),
    )


def _run_archive(args):
    from photondata.archive import (
        ArchiveConfig,
        ArchiveManager,
        BUILTIN_DATASETS,
        _sha256_file,
    )

    path = Path(
        args.path
        or os.environ.get("FLEXDATA_PATH")
        or Path.home() / "data" / "flexdata"
    ).expanduser()
    if args.archive_command == "list":
        for name, selection in BUILTIN_DATASETS.items():
            if selection.kind == "all":
                description = "entire FlexData store"
            else:
                adjustment = "adjusted" if selection.adjusted else "raw"
                description = (
                    f"{selection.source} {selection.timeframe} {adjustment}"
                )
            print(f"{name:28s} {description}")
        return 0
    config = ArchiveConfig.defaults(
        path,
        remote_root=args.remote_root,
        work_root=Path(args.work_root).expanduser() if args.work_root else None,
    )
    manager = ArchiveManager(path, config)
    try:
        if args.archive_command == "doctor":
            print(f"archive remote reachable: {manager.adapter.remote_root}")
            for journal in manager.unfinished_journals():
                try:
                    operation_id = json.loads(journal.read_text()).get(
                        "operation_id", journal.stem
                    )
                except Exception:
                    operation_id = journal.stem
                print(
                    f"unfinished archive operation {operation_id}; "
                    f"recover with: photondata archive recover {operation_id}"
                )
            if args.write_test:
                work = Path(config.work_root) / "doctor"
                work.mkdir(parents=True, exist_ok=True)
                probe = work / "flexdata-archive-doctor-v1.txt"
                # Unique payload per run: the bucket is immutable and the writer
                # has no delete right, so a fixed probe can only be uploaded once.
                probe.write_text(f"flexdata archive doctor v1 {uuid.uuid4().hex}\n")
                digest = _sha256_file(probe)
                remote_path = f"doctor/sha256/{digest}"
                manager.adapter.copy_file(
                    probe,
                    remote_path,
                )
                if manager.adapter.read_text(remote_path) != probe.read_text():
                    raise RuntimeError("archive doctor read-back verification failed")
                print("archive write test object uploaded and read back successfully")
            return 0
        if args.archive_command == "recover":
            manager.recover_eviction(args.operation_id)
            print(f"recovered interrupted eviction: {args.operation_id}")
            return 0
        selection = _archive_selection(args)
        if args.archive_command == "status":
            status = manager.status(selection)
            if args.json:
                print(
                    json.dumps(
                        {
                            "dataset": status.dataset,
                            "local_files": status.local_files,
                            "local_bytes": status.local_bytes,
                            "remote_manifest": status.remote_manifest,
                            "remote_verified": status.remote_verified,
                        },
                        sort_keys=True,
                    )
                )
            else:
                print(
                    f"{status.dataset}: local_files={status.local_files} "
                    f"local_bytes={status.local_bytes} "
                    f"remote_manifest={status.remote_manifest or '-'} "
                    f"verified={status.remote_verified}"
                )
            return 0
        if args.archive_command == "push":
            if args.dry_run:
                files = manager._selection_paths(selection)
                print(
                    f"push preview: files={len(files)} "
                    f"bytes={sum(file.stat().st_size for file in files)}"
                )
                return 0
            result = manager.push(selection)
            print(
                f"pushed and verified: files={result.files} bytes={result.bytes} "
                f"archive_id={result.manifest.archive_id}"
            )
            return 0
        if args.archive_command == "restore":
            result = manager.restore(
                selection, replace=args.replace, archive_id=args.archive_id
            )
            print(
                f"restored and verified: files={result.files} bytes={result.bytes} "
                f"archive_id={result.manifest.archive_id}"
            )
            if args.sync:
                if selection.kind != "bars":
                    raise ValueError("--sync is supported for bars datasets only")
                import photondata as fd

                symbols = sorted(
                    {
                        item.symbol
                        for item in result.manifest.files
                        if item.symbol
                        and (
                            selection.symbols is None
                            or item.symbol in selection.symbols
                        )
                    }
                )
                sync_result = fd.open(path).update(
                    symbols,
                    timeframe=selection.timeframe,
                    source=selection.source,
                )
                print(f"normal FlexData sync result: {json.dumps(sync_result, sort_keys=True)}")
            return 0
        if args.archive_command == "evict":
            if not args.confirm:
                files = manager._selection_paths(selection)
                print(
                    f"eviction preview: files={len(files)} "
                    f"bytes={sum(file.stat().st_size for file in files)}; "
                    "rerun with --confirm after stopping readers/writers"
                )
                return 0
            result = manager.evict(selection, confirm=True)
            print(
                f"evicted after remote verification: files={result.files} "
                f"bytes={result.bytes}"
            )
            return 0
        raise ValueError("archive subcommand is required")
    finally:
        manager.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="photondata", description="photondata CLI")
    sub = parser.add_subparsers(dest="command")
    ref = sub.add_parser("refresh", help="Refresh adjusted daily data for all/specified sources")
    ref.add_argument("--sources", nargs="*", default=None,
                     help="Sources to refresh (default: all with local data)")
    ref.add_argument("--workers", type=int, default=8)
    ref.add_argument("--force", action="store_true",
                     help="Force refresh even if already done today")
    ref.add_argument("--second-source", choices=("yahoo", "none"), default=None,
                     help="Remembered per store: write a changed history only when Yahoo confirms its ex-date steps")
    ref.add_argument("-v", "--verbose", action="store_true")
    chk = sub.add_parser("check-adjusted", help="Read-only: compare stored ex-date steps with Yahoo, one line")
    chk.add_argument("symbols", nargs="+")
    chk.add_argument("--source", default="alpaca")
    chk.add_argument("--sessions", type=int, default=10)
    syn = sub.add_parser(
        "sync",
        help="Bring the kept datasets up to date and record one cutoff each",
        description=(
            "Walks the kept list (sync.json at the store root, else the built-in defaults) and calls the "
            "updaters that already exist for each dataset, then publishes that dataset's cutoff last. It "
            "never refreshes adjusted data shared with a trading system: its own updater owns that, and a "
            "sync-side pass would stamp the day and make the live prep skip its own. Non-zero on a problem."
        ),
    )
    syn.add_argument("--path", default=None,
                     help="FlexData root (default: FLEXDATA_PATH or ~/data/flexdata)")
    syn.add_argument("--dataset", action="append", dest="datasets", default=None,
                     help="Only this kept dataset (repeatable; default: every listed dataset)")
    syn.add_argument("--reserve-gb", type=float, default=2.0,
                     help="Defer a dataset when the store has less free space than this (default 2)")
    syn.add_argument("--list", action="store_true", help="Print the kept list and do nothing else")
    syn.add_argument("--clean-conflicts", action="store_true",
                     help="List the replication conflict artifacts; delete them with --confirm")
    syn.add_argument("--confirm", action="store_true",
                     help="With --clean-conflicts: actually delete the files it lists")
    syn.add_argument("--verify", action="store_true",
                     help="Check the recorded cutoffs against this machine's own files and sync nothing")
    syn.add_argument("--batch-size", type=int, default=500,
                     help="Symbols per updater call, so a run can stop between batches (default 500)")
    syn.add_argument("--max-minutes", type=float, default=None,
                     help="Stop between batches after this long; the run then certifies nothing")
    syn.add_argument("-v", "--verbose", action="store_true")
    audit = sub.add_parser(
        "audit-quality", help="Audit locally stored bars without downloading"
    )
    audit.add_argument("symbols", nargs="*", default=None)
    audit.add_argument("--path", default=None)
    audit.add_argument("--source", required=True)
    audit.add_argument("--peer-source", default=None)
    audit.add_argument("--market", default=None)
    audit.add_argument("--timeframe", default="1d")
    audit.add_argument(
        "--adjusted", action=argparse.BooleanOptionalAction, default=True
    )
    audit.add_argument("--start", default=None)
    audit.add_argument("--end", default=None)
    audit.add_argument("--output", default=None)
    cov = sub.add_parser(
        "coverage",
        help="Read-only per-symbol coverage: first/last bar, rows, gaps, state missing_ranges",
        description=(
            "Read-only. Equity sources are checked against XNYS sessions (2000 onwards). "
            "Futures and crypto sources have no holiday calendar here, so only gaps longer "
            "than 4 business days are shown. Symbols with problems are listed first. "
            "Without --source and --symbols, each catalog dataset adds one line."
        ),
    )
    cov.add_argument("--path", default=None, help="FlexData root (default: FLEXDATA_PATH or ~/data/flexdata)")
    cov.add_argument("--source", default=None, help="e.g. databento/futures, alpaca (default: all)")
    cov.add_argument("--symbols", default=None, help="Comma-separated symbols (default: all stored)")
    cov.add_argument("--timeframe", default="1d")
    cov.add_argument("--csv", default=None, help="Write the full table to this CSV")
    market_cap = sub.add_parser(
        "sync-crypto-market-cap",
        help="Incrementally sync the explicit CoinMarketCap sidecar",
    )
    market_cap.add_argument("--exchange", default="binanceusdm")
    market_cap.add_argument("--quote", default="USDT")
    market_cap.add_argument(
        "--path",
        default=None,
        help="FlexData root (default: FLEXDATA_PATH or ~/data/flexdata)",
    )
    market_cap.add_argument(
        "--seed-from",
        default=None,
        help="Legacy CMC-enriched CSV used only when the sidecar does not exist",
    )
    earn = sub.add_parser("earnings", help="Store Yahoo earnings dates for the due symbols")
    earn.add_argument("--path", default=None, help="FlexData root (default: FLEXDATA_PATH or ~/data/flexdata)")
    earn.add_argument("--symbols", default=None, help="Comma-separated symbols (default: S&P 500 members)")
    earn.add_argument("--max-failed-share", type=float, default=0.05,
                      help="Exit 1 when more than this share of the asked symbols failed")
    sp5 = sub.add_parser("sp500-membership",
                         help="Continue the stored S&P 500 events from State Street's daily SPY holdings")
    sp5.add_argument("--path", default=None, help="FlexData root (default: FLEXDATA_PATH or ~/data/flexdata)")
    ends = sub.add_parser("index-end-dates",
                          help="One-time: store EODHD index end dates as the last member day (skips converted files)")
    ends.add_argument("--path", required=True, help="FlexData root whose indices/eodhd files are converted")
    rep = sub.add_parser("repair-adjusted",
                         help="Correct known wrong and impossible (<= 0) factor steps in stored daily adjusted bars")
    rep.add_argument("--path", required=True, help="FlexData root whose <source>/bars/1d/adjusted files are checked")
    rep.add_argument("--source", default="alpaca")
    ren = sub.add_parser("copy-renames",
                         help="Copy <from>/<source>/symbol_renames.json into <to> (refuses a broken or much smaller map)")
    ren.add_argument("--from", dest="src", required=True, help="Root whose rename map is current")
    ren.add_argument("--to", dest="dst", required=True, help="Root that reads the map")
    ren.add_argument("--source", default="alpaca")
    archive = sub.add_parser("archive", help="Archive, restore, and safely evict local data")
    archive_sub = archive.add_subparsers(dest="archive_command")
    archive_list = archive_sub.add_parser("list", help="List built-in archive datasets")
    _add_archive_common(archive_list, dataset=False)
    archive_doctor = archive_sub.add_parser("doctor", help="Check archive prerequisites")
    _add_archive_common(archive_doctor, dataset=False)
    archive_doctor.add_argument("--write-test", action="store_true")
    archive_recover = archive_sub.add_parser(
        "recover", help="Roll back an interrupted eviction"
    )
    _add_archive_common(archive_recover, dataset=False)
    archive_recover.add_argument("operation_id")
    archive_status = archive_sub.add_parser("status", help="Compare local and remote coverage")
    _add_archive_common(archive_status)
    archive_status.add_argument("--json", action="store_true")
    archive_push = archive_sub.add_parser("push", help="Upload and verify a dataset")
    _add_archive_common(archive_push)
    archive_push.add_argument("--dry-run", action="store_true")
    archive_restore = archive_sub.add_parser("restore", help="Restore a verified dataset")
    _add_archive_common(archive_restore)
    archive_restore.add_argument("--replace", action="store_true")
    archive_restore.add_argument("--archive-id", default=None)
    archive_restore.add_argument("--sync", action="store_true")
    archive_evict = archive_sub.add_parser("evict", help="Verify then remove local data")
    _add_archive_common(archive_evict)
    archive_evict.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    if args.command == "archive":
        if args.archive_command is None:
            archive.print_help()
            return 1
        try:
            return _run_archive(args)
        except Exception as exc:
            print(f"archive error: {exc}", file=sys.stderr)
            return 2
    if args.command == "earnings":
        import photondata as fd
        root = args.path or os.environ.get("FLEXDATA_PATH") or Path.home() / "data" / "flexdata"
        symbols = [x.strip() for x in args.symbols.split(",") if x.strip()] if args.symbols else None
        out = fd.open(root).update_earnings(symbols)
        failed = out["failed"]
        named = ", ".join(f"{k} ({v})" for k, v in list(failed.items())[:5])
        print(f"earnings: asked={out['asked']} stored={out['stored']} not_due={out['not_due']} "
              f"failed={len(failed)}" + (f": {named}" + (" ..." if len(failed) > 5 else "") if failed else ""))
        return int(len(failed) > args.max_failed_share * out["asked"])
    if args.command == "sp500-membership":
        import photondata as fd
        root = args.path or os.environ.get("FLEXDATA_PATH") or Path.home() / "data" / "flexdata"
        out = fd.open(root).continue_sp500_membership()
        print("sp500-membership:", out)
        return int(bool(out.get("unresolved")))
    if args.command == "index-end-dates":
        from photondata._index_end_dates import convert_store
        print("index-end-dates:", convert_store(args.path))
        return 0
    if args.command == "repair-adjusted":
        from photondata._adjusted_repair import repair_store
        print("repair-adjusted:", repair_store(args.path, source=args.source))
        return 0
    if args.command == "copy-renames":
        from photondata._rename_copy import copy_rename_map
        print("copy-renames:", copy_rename_map(args.src, args.dst, source=args.source))
        return 0
    if args.command == "sync-crypto-market-cap":
        from photondata.connectors.coinmarketcap import sync_crypto_market_cap

        try:
            result = sync_crypto_market_cap(
                exchange=args.exchange,
                quote=args.quote,
                data_root=args.path,
                seed_from=args.seed_from,
            )
        except Exception as exc:
            print(f"market-cap sync error: {exc}", file=sys.stderr)
            return 2
        print(
            f"market-cap sidecar: path={result.path} rows={result.rows} "
            f"fetched_sundays={len(result.fetched_dates)} changed={result.changed}"
        )
        return 0
    if args.command == "refresh":
        if args.verbose:
            logging.basicConfig(level=logging.DEBUG)
        else:
            logging.basicConfig(level=logging.INFO)
        import photondata as fd
        result = fd.refresh_adjusted(
            sources=args.sources, max_workers=args.workers, force=args.force,
            second_source=args.second_source)
        for src, info in result.items():
            status = info.get("status", "?")
            refreshed = info.get("refreshed", 0)
            checked = info.get("checked", "?")
            failed = info.get("failed", 0)
            print(f"  {src}: status={status}  refreshed={refreshed}  "
                  f"checked={checked}  failed={failed}")
        return int(any(info.get("failed", 0) or info.get("status") in {"error", "incomplete"}
                       for info in result.values()))
    elif args.command == "check-adjusted":
        logging.basicConfig(level=logging.INFO)
        import photondata as fd
        result = fd.check_adjusted(args.symbols, source=args.source, sessions=args.sessions)
        return int(bool(result["wrong"] or result["outside"] or result["unchecked"]))
    elif args.command == "sync":
        logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
        from photondata import sync as fdsync

        root = Path(
            args.path or os.environ.get("FLEXDATA_PATH") or Path.home() / "data" / "flexdata"
        ).expanduser()
        if args.list:
            for entry in fdsync.load_list(root):
                tables = ",".join(entry.tables) or "-"
                print(f"{entry.name:16s} source={entry.source:20s} "
                      f"timeframes={','.join(entry.timeframes):8s} tables={tables} "
                      f"live_adjusted_lane={entry.live_adjusted_lane}")
            return 0
        if args.clean_conflicts:
            files, size, keys = fdsync.remove_conflict_residue(root, confirm=args.confirm)
            dead = sum(keys.values())
            verb = "removed" if args.confirm else "would remove"
            print(f"  replication conflict residue: {verb} {files} file"
                  f"{'' if files == 1 else 's'} ({size / 1024 ** 2:.1f} MB) and "
                  f"{dead} dead state entr{'y' if dead == 1 else 'ies'}")
            for source, count in sorted(keys.items()):
                print(f"    {source}/state.json: {count}")
            if (files or dead) and not args.confirm:
                print("    rerun with --confirm to remove them")
            return 0
        if args.verify:
            try:
                entries = fdsync.load_list(root)
                known = {entry.name for entry in entries}
                unknown = sorted(set(args.datasets or ()) - known)
                if unknown:
                    raise fdsync.SyncListError(
                        f"not in the kept list: {unknown}; it has {sorted(known)}")
            except fdsync.SyncListError as exc:
                print(f"sync error: {exc}", file=sys.stderr)
                return 2
            problems = 0
            for entry in entries:
                if args.datasets and entry.name not in args.datasets:
                    continue
                try:
                    moved = fdsync.verify(root, entry.name)
                except fdsync.NoCutoff as exc:
                    print(f"  {entry.name}: no cutoff here ({exc})")
                    problems += 1
                    continue
                print(f"  {entry.name}: " + ("ready" if not moved else f"NOT READY, moved: {', '.join(moved)}"))
                problems += bool(moved)
            return int(problems > 0)
        try:
            results = fdsync.run(root, datasets=args.datasets,
                                 free_reserve_bytes=int(args.reserve_gb * 1024 ** 3),
                                 batch_size=args.batch_size, max_minutes=args.max_minutes)
        except fdsync.SyncListError as exc:
            print(f"sync error: {exc}", file=sys.stderr)
            return 2
        for name, row in results.items():
            print(f"  {name}: status={row['status']}  cutoff={row.get('cutoff', '-')}  "
                  f"symbols={row.get('symbols', '-')}  expected={row.get('expected', '-')}  "
                  f"stragglers={len(row.get('stragglers') or ())}  retired={row.get('retired', '-')}")
            for problem in row.get("problems") or ():
                print(f"    PROBLEM {problem}")
        # "non-zero on a problem" covers a dataset that did not finish, not only one that failed.
        return int(any(row["status"] != "ok" for row in results.values()))
    elif args.command == "coverage":
        from photondata.coverage import coverage_report

        root = args.path or os.environ.get("FLEXDATA_PATH") or Path.home() / "data" / "flexdata"
        report = coverage_report(
            root,
            sources=[args.source] if args.source else None,
            symbols=[s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None,
            timeframe=args.timeframe,
        )
        if args.csv:
            report.to_csv(args.csv, index=False)
        problems = int(report["problem"].sum()) if not report.empty else 0
        print(f"coverage: symbols={len(report)} with_problems={problems}")
        if not report.empty:
            shown = report.drop(columns=["problem"]).head(50)
            print(shown.to_string(index=False))
            if len(report) > len(shown):
                print(f"... {len(report) - len(shown)} more rows; use --csv for all")
        if not args.source and not args.symbols:
            from photondata.coverage import dataset_coverage

            datasets = dataset_coverage(root)
            if not datasets.empty:
                print(f"datasets: {len(datasets)}")
                print(datasets.to_string(index=False))
    elif args.command == "audit-quality":
        import photondata as fd

        result = fd.open(args.path).audit_quality(
            args.symbols or None,
            source=args.source,
            peer_source=args.peer_source,
            market=args.market,
            timeframe=args.timeframe,
            adjusted=args.adjusted,
            start=args.start,
            end=args.end,
        )
        manifest = result.attrs["manifest"]
        if args.output:
            output = Path(args.output)
            result.to_csv(output, index=False)
            Path(str(output) + ".manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
        else:
            print(json.dumps(manifest, indent=2, sort_keys=True))
            print(result.head(50).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
