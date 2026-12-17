# Known data defects

## Fixes that may require updating an existing store

- **Databento continuous futures roll dates and adjustment.** Earlier versions dated
  rolls by the New York calendar date of the switch. When the contract switched in
  the evening or at a Sunday open, the daily bar could still be on the old contract.
  This created false moves in adjusted daily and intraday bars. The November 2026
  fix uses the first daily bar on the new contract and applies intraday factors
  at the actual switch time. Rebuild derived futures data from raw minute bars if
  the store predates the fix.
- **Binance perpetual futures after delisting.** Binance Vision can publish flat,
  zero-volume bars after delivery. Downloads now use the exchange's delivery date
  when available. Old rows stay on disk until repaired. Run
  `python -m photondata.scripts.scan_post_delisting_bars` to find them and
  `python -m photondata.scripts.repair_post_delisting_bars` to preview repairs.
- **EODHD short-term debt.** Earlier versions could read total debt as short-term
  debt. Rebuild affected fields or preview a repair with
  `python -m photondata.scripts.repair_fundamentals_short_term_debt --path ~/data/flexdata`.
- **Polygon META history.** Older stores can miss the FB portion of the series.
  Use `stitch_renames("META", source="polygon")` to join the earlier history.

## Open issues

- **Databento live equity bars.** The opt-in `source_opts={"live": True}` route can
  merge UTC live times with New York historical times, fail when merging several
  symbols, or miss subscriptions added after the collector starts.
- **Databento minute equity archives.** Older bulk downloads used month-start
  instrument IDs, which can change during the month. These bars lack the IDs
  needed to repair them in place. The downloader now checks the mapping across
  the month. Affected data needs a fresh download.
- **EODHD S&P 500 membership.** Historical membership is incomplete before 2019.
  Supply a separately sourced membership file for earlier research.
- **Polygon US equity coverage.** The full-US history misses many stocks
  delisted before around 2016, which can introduce survivorship bias.
- **Futures rolls across market closures.** A roll spanning a weekend or holiday
  can fold the price move during the closure into the adjustment ratio.
- **Brief futures contract switches.** Some Databento `.n.0` series switch to a new
  contract and then back at the Sunday open. The daily bar stays on the old contract
  in these cases.
- **Futures contract labels.** Some raw minute bars have the wrong `contract`
  label despite correct prices. Known examples include NQ from 2016-12-15 to
  2017-03-14, labelled HGZ3 instead of NQH7, and SI from April to June 2019,
  labelled 6CU5 instead of SIN9.
