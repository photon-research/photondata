"""Databento licence-lag 422 (2026-12-05): when the clamped retry is refused too, try once more to 00:00 UTC.

On the live host the clamped retry (named end minus one minute) got the same licence 422, so the whole
multi-day chunk (2026-11-29..2026-12-04) failed and nothing was stored, although the earlier days are licensed.
download_futures now makes ONE more retry with end = 00:00 UTC of the named end's day and keeps those bars.
"""
import logging
from unittest.mock import patch

import pandas as pd
from photondata.core import FlexData

LICENCE_END = "2026-12-04T14:30:04.266701000Z"
DAY_EDGE = pd.Timestamp("2026-12-04T00:00:00Z")
LICENCE_TEXT = (
    "422 dataset_unavailable_range\n"
    "Part or all of your request for dataset 'GLBX.MDP3' requires a subscription and/or license to access. "
    f"Try again with an end time before {LICENCE_END}.\n"
    "documentation: https://databento.com/pricing#cme"
)


class _FakeConnector:
    """Refuses any end after `allowed_end` with the licence text; serves one bar on 2026-12-03 otherwise."""

    allowed_end = DAY_EDGE

    def __init__(self, *args, **kwargs):
        self.calls = []

    def download_1min(self, tickers, start, end):
        self.calls.append((tickers[0], start, end))
        end_ts = pd.Timestamp(end)
        end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
        if self.allowed_end is None or end_ts > self.allowed_end:
            raise RuntimeError(LICENCE_TEXT)
        return pd.DataFrame({
            "time": [pd.Timestamp("2026-12-03 15:00:00")], "symbol": [tickers[0]],
            "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
            "volume": [100.0], "instrument_id": [1],
        })


class _FakeRefusedConnector(_FakeConnector):
    allowed_end = None


def _download(tmp_path, connector_cls):
    db = FlexData(str(tmp_path), show_progress=False)
    fake = connector_cls()
    with patch("photondata.connectors.databento.DatabentoConnector", connector_cls):
        db._connectors["databento"] = fake
        with patch("photondata.futures.resolve_and_cache", return_value={1: "ESZ6"}):
            res = db.download_futures(["ES"], start="2026-11-29", end="2026-12-04", build=False,
                                      chunk_days=None, retries=1, backoff_base_seconds=0.0)
    return db, res, fake


def test_day_edge_retry_keeps_the_licensed_days(tmp_path):
    """RED: clamped retry refused again -> one retry to 00:00 UTC of the named day; its bars are stored."""
    db, res, fake = _download(tmp_path, _FakeConnector)
    print(f"FACTS calls={fake.calls} res={res}")
    assert len(fake.calls) == 3, "NO DAY-EDGE RETRY AFTER THE CLAMPED RETRY WAS REFUSED"
    assert pd.Timestamp(fake.calls[1][2]) == pd.Timestamp("2026-12-04 14:29:04.266701+00:00")
    assert pd.Timestamp(fake.calls[2][2]) == DAY_EDGE, "DAY-EDGE END IS NOT 00:00 UTC OF THE NAMED DAY"
    assert res["success"] == 1 and res["failed"] == 0, "DAY-EDGE DOWNLOAD COUNTED AS FAILED"
    path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
    assert pd.to_datetime(pd.read_parquet(path)["time"]).max() == pd.Timestamp("2026-12-03 15:00:00")


def test_day_edge_refused_fails_the_chunk_and_logs_the_end(tmp_path, caplog):
    """TWIN: day-edge retry refused too -> today's failure; the warning names the end tried and the error."""
    with caplog.at_level(logging.WARNING):
        db, res, fake = _download(tmp_path, _FakeRefusedConnector)
    print(f"FACTS calls={fake.calls} res={res}")
    assert len(fake.calls) == 3, "NO DAY-EDGE RETRY AFTER THE CLAMPED RETRY WAS REFUSED"
    assert res["success"] == 0 and res["failed"] == 1
    warnings = [r.getMessage() for r in caplog.records if "Chunk failed for ES" in r.getMessage()]
    assert warnings, "NO CHUNK FAILURE WARNING"
    assert str(DAY_EDGE.isoformat()) in warnings[0], "WARNING DOES NOT NAME THE END TRIED"
    assert "dataset_unavailable_range" in warnings[0], "WARNING DOES NOT CARRY THE RETRY'S ERROR"


# --- Review 1205 (Codex lic422): unrecovered day, licence-only gate, accepted cutoff, update_futures ---

LAST_BAR = pd.Timestamp("2026-12-03 23:59:00")  # 18:59 ET Thursday: sync counts it as Friday's Globex session


class _FakeLateBarConnector(_FakeConnector):
    """Day-edge request served; its last bar is 23:59 UTC of the prior day."""

    def download_1min(self, tickers, start, end):
        df = super().download_1min(tickers, start, end)
        df["time"] = [LAST_BAR]
        return df


class _FakeOtherRefusalConnector(_FakeConnector):
    """The clamped retry is refused by a different 422 (not the licence one) naming an earlier end."""

    def download_1min(self, tickers, start, end):
        self.calls.append((tickers[0], start, end))
        if len(self.calls) == 1:
            raise RuntimeError(LICENCE_TEXT)
        raise RuntimeError("422 data_end_after_available_end: data available up to '2026-12-04T10:00:00Z'")


def test_day_edge_records_the_named_day_as_missing(tmp_path):
    """RED (MUST): after a day-edge success the named day (00:00 UTC to the chunk end) stays a missing range,
    so a later sync does not treat Friday's session (started by the 23:59Z bar) as covered."""
    db, res, fake = _download(tmp_path, _FakeLateBarConnector)
    state = db._store.read_state("databento/futures").get("ES", {})
    print(f"FACTS calls={fake.calls} res={res} state={state}")
    assert len(fake.calls) == 3 and res["success"] == 1, "HARNESS: day-edge retry did not succeed"
    assert ["2026-12-04", "2026-12-04"] in state.get("missing_ranges", []), "UNRECOVERED NAMED DAY NOT RECORDED"


def test_day_edge_cap_reports_the_accepted_cutoff(tmp_path):
    """RED (SHOULD): the cap record names the accepted cutoff (00:00Z) next to the vendor's named end."""
    _db, res, _fake = _download(tmp_path, _FakeConnector)
    cap = (res.get("capped") or {}).get("ES") or {}
    assert pd.Timestamp(cap.get("available_end")) == pd.Timestamp(LICENCE_END)
    assert cap.get("accepted_end") and pd.Timestamp(cap["accepted_end"]) == DAY_EDGE, "ACCEPTED CUTOFF NOT REPORTED"


def test_other_422_on_clamp_makes_no_day_edge_request(tmp_path):
    """RED (SHOULD): only the licence 422 on the clamped retry earns the third request; others fail as today."""
    _db, res, fake = _download(tmp_path, _FakeOtherRefusalConnector)
    print(f"FACTS calls={fake.calls} res={res}")
    assert len(fake.calls) == 2, "THIRD REQUEST AFTER A NON-LICENCE 422"
    assert res["failed"] == 1


def _update(tmp_path, connector_cls):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.upsert_symbol("databento/futures", "ES", pd.DataFrame({
        "time": [pd.Timestamp("2026-11-28 23:59:00")],
        "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0], "instrument_id": [1],
    }), "1m", False)
    fake = connector_cls()
    with patch("photondata.connectors.databento.DatabentoConnector", connector_cls):
        db._connectors["databento"] = fake
        with patch("photondata.futures.resolve_and_cache", return_value={1: "ESZ6"}):
            with patch("photondata.futures.rebuild_futures", lambda *a, **k: {}):
                res = db.update_futures(products=["ES"], chunk_days=None, retries=1, backoff_base_seconds=0.0)
    return db, res, fake


def test_update_futures_day_edge_keeps_bars_and_records_the_day(tmp_path):
    """RED (4): the stale-cache refresh path (update_futures) gets the same day-edge retry."""
    db, res, fake = _update(tmp_path, _FakeLateBarConnector)
    state = db._store.read_state("databento/futures").get("ES", {})
    print(f"FACTS calls={fake.calls} res={res} state={state}")
    assert len(fake.calls) == 3, "NO DAY-EDGE RETRY IN update_futures"
    assert pd.Timestamp(fake.calls[2][2]) == DAY_EDGE
    assert res["success"] == 1 and res["failed"] == 0
    path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
    assert pd.to_datetime(pd.read_parquet(path)["time"]).max() == LAST_BAR, "DAY-EDGE BARS NOT STORED"
    assert any(r[0] == "2026-12-04" for r in state.get("missing_ranges", [])), "UNRECOVERED NAMED DAY NOT RECORDED"
    assert pd.Timestamp(res["capped"]["ES"]["accepted_end"]) == DAY_EDGE


def test_update_futures_day_edge_refused_logs_the_end(tmp_path, caplog):
    """TWIN (4): day-edge refused too in update_futures -> chunk fails; the warning names the end tried."""
    with caplog.at_level(logging.WARNING):
        _db, res, fake = _update(tmp_path, _FakeRefusedConnector)
    assert len(fake.calls) == 3, "NO DAY-EDGE RETRY IN update_futures"
    assert res["failed"] == 1
    warnings = [r.getMessage() for r in caplog.records if "Chunk failed for ES" in r.getMessage()]
    assert warnings and DAY_EDGE.isoformat() in warnings[0] and "dataset_unavailable_range" in warnings[0]


class _BareEndBeforeConnector(_FakeConnector):
    """The clamped retry is refused by a non-licence error that still says 'end time before <ts>'."""

    def download_1min(self, tickers, start, end):
        self.calls.append((tickers[0], start, end))
        if len(self.calls) == 1:
            raise RuntimeError(LICENCE_TEXT)
        raise RuntimeError(f"400 bad_request: Try again with an end time before {LICENCE_END}.")


def test_day_edge_needs_the_licence_422_code_and_text(tmp_path):
    """RED (review round 2): the third request needs dataset_unavailable_range + licence/subscription text."""
    _db, res, fake = _download(tmp_path, _BareEndBeforeConnector)
    print(f"FACTS calls={fake.calls} res={res}")
    assert len(fake.calls) == 2, "THIRD REQUEST WITHOUT THE LICENCE 422 CODE AND TEXT"
    assert res["failed"] == 1
