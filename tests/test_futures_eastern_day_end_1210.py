"""The futures update fetches to the end of the Eastern day, not to midnight UTC.

REVIEW-1129 2026-12-10 00:17 (1). The store keys futures by UTC day, but every reader of this lane
works in Eastern calendar days: ``core._bound_to_utc_naive(end, local_tz="US/Eastern", is_end=True)``
ends a day at 04:59:59.999 UTC the next morning, and the daily rebuild moves post-close bars to the
next trade date. A window that ends at midnight UTC therefore always stops four or five hours before
the Eastern day it is meant to complete, so 19:00-23:59 ET was absent from every stored day and
recorded as a missing range for ever.

With the 13:30 UTC slot the vendor's rolling delay already covers that tail, so the fetch asks for it.
The window also stops at a COMPLETE Eastern day: a partial day stored as whole is the fault this
lane cannot have.
"""
from unittest.mock import patch

import pandas as pd
import pytest

from photondata import core
from photondata.core import FlexData


@pytest.mark.parametrize("now, day, end", [
    # 08:30 ET on 12-09, winter: 12-08 is the newest complete Eastern day and it ended 05:00 UTC today.
    ("2026-12-09 13:30:00+00:00", "2026-12-08", "2026-12-09 05:00:00+00:00"),
    # One minute into the Eastern day: the day before yesterday is still the newest complete one.
    ("2026-12-09 05:01:00+00:00", "2026-12-08", "2026-12-09 05:00:00+00:00"),
    # Just before the Eastern day turns: nothing new is complete yet.
    ("2026-12-09 04:59:00+00:00", "2026-12-07", "2026-12-08 05:00:00+00:00"),
    # Summer, UTC-4: the boundary moves with the offset, it is not a fixed five hours.
    ("2026-07-15 13:30:00+00:00", "2026-07-14", "2026-07-15 04:00:00+00:00"),
])
def test_the_window_ends_when_the_eastern_day_ends(now, day, end):
    last_day, end_excl = core._futures_fetch_end(pd.Timestamp(now))
    assert str(last_day) == day
    assert end_excl == pd.Timestamp(end), "the exclusive end is New York midnight, in UTC"


class _Recorder:
    """Serves one bar and records the window it was asked for."""

    def __init__(self, *args, **kwargs):
        self.calls = []

    def download_1min(self, tickers, start, end):
        self.calls.append((start, end))
        return pd.DataFrame({
            "time": [pd.Timestamp("2026-12-08 15:00:00")], "symbol": [tickers[0]],
            "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
            "volume": [100.0], "instrument_id": [1],
        })


def test_the_update_asks_the_vendor_for_the_eastern_day_end(tmp_path, monkeypatch):
    monkeypatch.setattr(core.pd.Timestamp, "now", staticmethod(
        lambda tz=None: pd.Timestamp("2026-12-09 13:30:00+00:00")), raising=False)
    db = FlexData(str(tmp_path), show_progress=False)
    fake = _Recorder()
    db._connectors["databento"] = fake
    with patch("photondata.connectors.databento.DatabentoConnector", _Recorder), \
         patch("photondata.futures.resolve_and_cache", return_value={1: "ESZ6"}):
        db.update_futures(["ES"], chunk_days=None, max_workers=1, retries=1)

    assert fake.calls, "the updater asked for nothing"
    start, end = fake.calls[-1]
    assert pd.Timestamp(end) == pd.Timestamp("2026-12-09 05:00:00+00:00"), \
        f"the last window must end when the Eastern day ends, got {end}"
