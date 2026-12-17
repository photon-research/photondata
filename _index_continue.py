"""S&P 500 membership continued from State Street's daily SPY holdings, after EODHD.

When EODHD's membership feed is no longer read, its last GSPC.INDX history stays the base:
``<root>/indices/eodhd/GSPC.INDX.parquet``, the file every reader already uses. Each run reads the holdings file
State Street publishes for SPY (a fund that holds exactly the index), takes its stock tickers as the member set
at the close of its as-of day D, and changes the stored events only where the two differ:

- a ticker the stored events (read the normal way, ticker translation included) do not list for the next
  trading day N starts on N, unless the vendor already dated its join later;
- a member listed for N but missing from the holdings ends on D, except a join the vendor dated after D
  (holdings may show a scheduled change a day late; the next run settles it).

Then the membership for N is read back: names that still differ (a stored correction that keeps a ticker open,
say) are listed as `unresolved` in the result and the meta file, and the CLI exits 1. Rerunning after a partial
write finds the rows already there and adds nothing.

Nothing changes when the download fails, when D is not newer than the last applied holdings day, when the
member count is outside 480-520, or when more than 20 names would change at once (a parse or ticker-form fault,
not an index event). Each applied change is listed in the meta file. When EODHD answers again, its own refresh
replaces the file as before (dropping these changes); the next run here re-applies any difference from N on.
A join date is the holdings date, so a member the vendor history lacked (DD) is added from N, not from its
real join.

On 2026-12-14 the holdings of 10-Dec-2026 matched EODHD's 2026-12-09 members except DD (DuPont), a member that
EODHD's history lacks; the first run adds it.
"""
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd

from photondata.sessions import is_us_equity_trading_day
from photondata.storage import atomic_replace


INDEX, PROVIDER = "GSPC.INDX", "eodhd"
SPY_HOLDINGS_URL = ("https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/"
                    "holdings-daily-us-en-spy.xlsx")
MIN_MEMBERS, MAX_MEMBERS, MAX_CHANGES = 480, 520, 20
TICKER = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")   # stock tickers in the CQS form (BRK.B); drops cash and odd codes
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _xlsx_rows(content: bytes) -> list[dict[str, str]]:
    """The first sheet of an .xlsx as rows of {column letter: text} (standard library only)."""
    z = zipfile.ZipFile(io.BytesIO(content))
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        shared = ["".join(t.text or "" for t in si.iter(f"{_NS}t"))
                  for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{_NS}si")]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{_NS}row"):
        cells = {}
        for c in row.findall(f"{_NS}c"):
            v, kind = c.find(f"{_NS}v"), c.get("t")
            if kind == "s" and v is not None:
                text = shared[int(v.text)]
            elif kind == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(f"{_NS}t"))
            else:
                text = v.text if v is not None else ""
            cells[re.match(r"[A-Z]+", c.get("r")).group()] = (text or "").strip()
        rows.append(cells)
    return rows


def parse_spy_holdings(content: bytes) -> tuple[pd.Timestamp, dict[str, str]]:
    """(as-of day, {ticker: name}) from State Street's SPY holdings .xlsx."""
    rows = _xlsx_rows(content)
    as_of = None
    for cells in rows:
        found = re.search(r"As of (\d{1,2}-[A-Za-z]{3}-\d{4})", " ".join(cells.values()))
        if found:
            as_of = pd.Timestamp(pd.to_datetime(found.group(1), format="%d-%b-%Y")).normalize()
            break
    header_at = next((i for i, cells in enumerate(rows) if "Ticker" in cells.values()), None)
    if as_of is None or header_at is None:
        raise ValueError("SPY holdings: no 'As of' date or no Ticker header")
    names = {text: col for col, text in rows[header_at].items()}
    members = {}
    for cells in rows[header_at + 1:]:
        ticker = cells.get(names["Ticker"], "").upper().replace("/", ".").replace("-", ".")
        if TICKER.match(ticker):
            members[ticker] = cells.get(names.get("Name", ""), "")
    return as_of, members


def _download() -> bytes:
    import requests
    r = requests.get(SPY_HOLDINGS_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.content


def _next_session(day: pd.Timestamp) -> pd.Timestamp:
    nxt = day + pd.Timedelta(days=1)
    while not is_us_equity_trading_day(nxt):
        nxt += pd.Timedelta(days=1)
    return nxt


def continue_sp500(db, *, download=None) -> dict:
    """Apply today's SPY holdings to the stored GSPC.INDX events (see the module text). Returns what it did;
    `unresolved` lists names whose read-back membership still differs from the holdings (the CLI exits 1)."""
    data_p, meta_p = db._index_cache_paths(provider=PROVIDER, index=INDEX)
    if not data_p.exists():
        raise FileNotFoundError(f"no stored {INDEX} events at {data_p}: nothing to continue")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    as_of, holdings = parse_spy_holdings((download or _download)())
    if not MIN_MEMBERS <= len(holdings) <= MAX_MEMBERS:
        raise ValueError(f"SPY holdings of {as_of.date()} list {len(holdings)} stocks; not applied")
    last = meta.get("spy_holdings_as_of")
    if last and as_of <= pd.Timestamp(last):
        return {"as_of": str(as_of.date()), "applied": False, "reason": f"already applied up to {last}",
                "unresolved": list(meta.get("spy_unresolved", []))}

    nxt = _next_session(as_of)

    def members(day):   # the normal reader, ticker translation and corrections included
        return set(db.index_members(INDEX, as_of=day, provider=PROVIDER, refresh=False, cache=True, offline=True))

    events = pd.read_parquet(data_p)
    norm = db._normalize_index_event_dates(events, start_col="start_date", end_col="end_date")
    scheduled = set(norm.loc[norm["start_date"] > as_of, "symbol"])   # joins the vendor already dated after D
    current = members(nxt)
    added = sorted(set(holdings) - current - scheduled)
    leaving = sorted(current - set(holdings))
    if len(added) + len(leaving) > MAX_CHANGES:
        raise ValueError(f"SPY holdings of {as_of.date()} would change {len(added)} + {len(leaving)} members "
                         f"(limit {MAX_CHANGES}); not applied: added {added[:10]} removed {leaving[:10]}")

    out = events.copy()
    # A leaver's stored rows that started by D end on D; a vendor-scheduled join (start after D) is left alone.
    ending = (norm["symbol"].isin(leaving) & (norm["start_date"] <= as_of) & (norm["end_date"] >= as_of))
    out.loc[ending, "end_date"] = as_of
    if "is_active_now" in out.columns:   # an active flag re-opens the end date on read
        out.loc[ending, "is_active_now"] = 0
    removed = sorted(set(norm.loc[ending, "symbol"]))
    new = pd.DataFrame({"symbol": added, "vendor_code": added, "start_date": nxt, "end_date": pd.NaT,
                        "name": [holdings[s] for s in added], "is_active_now": 1, "is_delisted": 0})
    out = pd.concat([out, new.reindex(columns=out.columns)], ignore_index=True)
    for col in ("start_date", "end_date"):
        out[col] = pd.to_datetime(out[col])

    changes = list(meta.get("spy_changes", []))
    if added or removed:
        changes.append({"as_of": str(as_of.date()), "added": added, "removed": removed})
    with atomic_replace(data_p) as tmp:
        out.to_parquet(tmp, index=False)
    after = members(nxt)
    unresolved = sorted((set(holdings) - after - scheduled) | ((after - set(holdings)) - scheduled))
    meta = {**meta, "fetched_at": pd.Timestamp.now("UTC").isoformat(),
            "spy_holdings_as_of": str(as_of.date()), "spy_changes": changes, "spy_unresolved": unresolved}
    with atomic_replace(meta_p) as tmp:
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2, default=str)
    return {"as_of": str(as_of.date()), "applied": True, "members": len(holdings), "added": added,
            "removed": removed, "added_from": str(nxt.date()), "unresolved": unresolved}
