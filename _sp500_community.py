"""Free S&P 500 membership history from the community list at github.com/fja05680/sp500 (MIT).

Approximate and community-maintained: a published list of members from 1996 to 2019, continued
from Wikipedia and news reports. It starts on 1996-01-02 and its first years may miss a few
members. Before 2019 a company is named by its ticker as of 2019 (bankrupt companies by their
final OTC ticker, such as LEHMQ); from 2019 on each member is named by its ticker on that day, so
a company that changed its ticker leaves under the old one and returns under the new one.

The file is read at a pinned commit, so every user gets the same list; its last change is
``LAST_CHANGE`` and later index changes are missing until the pin moves. Its MIT licence is saved
beside the stored copy.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

REPO = "fja05680/sp500"
COMMIT = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"   # the 2026-09-07 update
LAST_CHANGE = "2026-08-18"                              # the newest change date in that version
FILE = "sp500_ticker_start_end.csv"
LICENSE_FILE = "LICENSE-fja05680-sp500.txt"


def url(name: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}"


def fetch(name: str, timeout: float = 60.0) -> bytes:
    resp = requests.get(url(name), timeout=timeout)
    resp.raise_for_status()
    return resp.content


def parse(data: bytes) -> pd.DataFrame:
    """Rows of (ticker, start_date, end_date) with an inclusive end; NaT means still a member.

    The file's ``end_date`` is the first day out of the index.
    """
    raw = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    missing = {"ticker", "start_date", "end_date"} - set(raw.columns)
    if missing:
        raise ValueError(f"{FILE} lacks columns {sorted(missing)}")
    first_out = pd.to_datetime(raw["end_date"].str.strip().replace("", None), format="%Y-%m-%d")
    return pd.DataFrame({
        "ticker": raw["ticker"].str.strip(),
        "start_date": pd.to_datetime(raw["start_date"].str.strip(), format="%Y-%m-%d"),
        "end_date": first_out - pd.Timedelta(days=1),
    })


def download(folder: Path) -> pd.DataFrame:
    """Read the pinned list and save its licence in ``folder``."""
    rows = parse(fetch(FILE))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / LICENSE_FILE).write_bytes(fetch("LICENSE"))
    return rows
