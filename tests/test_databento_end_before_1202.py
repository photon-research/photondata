"""Databento's licence-lag 422 (2026-12-02): FlexData must clamp to the end it names and keep the earlier bars.

Example provider error:
"422 dataset_unavailable_range / Part or all of your request for dataset 'GLBX.MDP3' requires a subscription and/or
license to access. Try again with an end time before 2026-12-01T14:30:04.266701000Z."
The older 422 (data_end_after_available_end, "available up to '<ts>'") is already clamped (tests/test_futures.py).
"""
from unittest.mock import patch

import pandas as pd
from photondata.core import FlexData

LICENCE_END = "2026-04-27T20:50:04.266701000Z"
LICENCE_TEXT = (
    "422 dataset_unavailable_range\n"
    "Part or all of your request for dataset 'GLBX.MDP3' requires a subscription and/or license to access. "
    f"Try again with an end time before {LICENCE_END}.\n"
    "documentation: https://databento.com/pricing#cme"
)


class _FakeConnector:
    """Refuses any end after the licence end with the given text; serves one bar at 20:49 otherwise."""

    text = LICENCE_TEXT

    def __init__(self, *args, **kwargs):
        self.calls = []

    def download_1min(self, tickers, start, end):
        self.calls.append((tickers[0], start, end))
        asked = pd.Timestamp(end)
        asked = asked.tz_localize("UTC") if asked.tzinfo is None else asked.tz_convert("UTC")
        if asked > pd.Timestamp(LICENCE_END):   # past the licence end, whatever its shape
            raise RuntimeError(self.text)
        return pd.DataFrame({
            "time": [pd.Timestamp("2026-04-27 20:49:00")], "symbol": [tickers[0]],
            "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
            "volume": [100.0], "instrument_id": [1],
        })


class _FakeOtherConnector(_FakeConnector):
    text = "422 something_else\nNo end time is named here."


def _update(tmp_path, connector_cls):
    db = FlexData(str(tmp_path), show_progress=False)
    source = "databento/futures"
    db._store.upsert_symbol(source, "ES", pd.DataFrame({
        "time": [pd.Timestamp("2026-03-31 23:59:00")],
        "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0], "instrument_id": [1],
    }), "1m", False)
    fake = connector_cls()
    with patch("photondata.connectors.databento.DatabentoConnector", connector_cls):
        db._connectors["databento"] = fake
        with patch("photondata.futures.resolve_and_cache", return_value={1: "ESM6"}):
            with patch("photondata.futures.rebuild_futures", lambda *a, **k: {}):
                res = db.update_futures(products=["ES"], chunk_days=None, retries=5, backoff_base_seconds=0.0)
    path = db.path / "databento" / "futures" / "bars" / "1m" / "raw" / "ES.parquet"
    last = pd.to_datetime(pd.read_parquet(path)["time"]).max()
    return res, fake, db._store.read_state(source).get("ES", {}), last


def test_update_clamps_to_the_licence_end(tmp_path):
    """RED: after the licence 422 the update retries with a capped end and stores the bar up to it."""
    res, fake, state, last = _update(tmp_path, _FakeConnector)
    print(f"FACTS calls={fake.calls} res={res} state_missing={state.get('missing_ranges')} last={last}")
    assert len(fake.calls) == 2 and "T" in str(fake.calls[1][2]), "NO CAPPED RETRY AFTER THE LICENCE 422"
    assert pd.Timestamp(fake.calls[1][2]) < pd.Timestamp(LICENCE_END), "CAPPED END NOT BEFORE THE LICENCE END"
    assert last == pd.Timestamp("2026-04-27 20:49:00"), "BARS BEFORE THE LICENCE END NOT STORED"
    assert res["success"] == 1 and res["failed"] == 0, "LICENCE-CAPPED UPDATE COUNTED AS FAILED"


def test_unknown_422_still_fails_the_chunk(tmp_path):
    """TWIN: a 422 that names no end is not clamped (as today): the chunk fails, nothing new is stored."""
    res, fake, state, last = _update(tmp_path, _FakeOtherConnector)
    assert len(fake.calls) == 1
    assert last == pd.Timestamp("2026-03-31 23:59:00")


def test_licence_end_parser_exact_utc_and_offset():
    """TWIN (review 1202): the parsed end is exact UTC, the 'Z' nanosecond form and an explicit offset alike."""
    from photondata.core import _databento_available_end_from_error

    assert _databento_available_end_from_error(RuntimeError(LICENCE_TEXT)) == pd.Timestamp(
        "2026-04-27 20:50:04.266701+00:00")
    offset = RuntimeError("Try again with an end time before 2026-04-27T20:50:04+02:00.")
    assert _databento_available_end_from_error(offset) == pd.Timestamp("2026-04-27 18:50:04+00:00")
    assert _databento_available_end_from_error(RuntimeError("no end named")) is None


def test_update_capped_end_is_one_minute_before_the_licence_end(tmp_path):
    """TWIN (review 1202): the retry's end is exactly the licence end minus one minute."""
    _res, fake, _state, _last = _update(tmp_path, _FakeConnector)
    assert pd.Timestamp(fake.calls[1][2]) == pd.Timestamp("2026-04-27 20:49:04.266701+00:00")


def _get_require(tmp_path, connector_cls):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.upsert_symbol("databento/futures", "ES", pd.DataFrame({
        "time": [pd.Timestamp("2026-03-31 23:59:00")],
        "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0], "instrument_id": [1],
    }), "1m", False)
    fake = connector_cls()
    with patch("photondata.connectors.databento.DatabentoConnector", connector_cls):
        db._connectors["databento"] = fake
        with patch.object(FlexData, "_has_api_credentials", lambda *a, **k: True):
            with patch("photondata.futures.resolve_and_cache", return_value={1: "ESM6"}):
                with patch("photondata.futures.rebuild_futures", lambda *a, **k: {}):
                    df = db.get("ES", market="futures", timeframe="1m", start="2026-03-31", adjusted=False, sync="require")
    return df, fake


def test_capped_require_read_records_the_cap(tmp_path):
    """RED (REVIEW-1129 51a4dd094): a licence-capped sync='require' read is not a plain success: it records the cap
    in df.attrs['flexdata_capped'] ({symbol, requested_end, available_end}) and its sync outcome lists it as capped."""
    df, fake = _get_require(tmp_path, _FakeConnector)
    outcome = df.attrs.get("flexdata_sync_outcome") or {}
    capped = df.attrs.get("flexdata_capped")
    print(f"FACTS calls={fake.calls} outcome={outcome} capped={capped}")
    assert len(fake.calls) == 2, "HARNESS: the read did not reach the capped retry"
    assert capped and capped[0]["symbol"] == "ES", "CAPPED READ NOT RECORDED IN ATTRS"
    assert pd.Timestamp(capped[0]["available_end"]) == pd.Timestamp(LICENCE_END), "WRONG AVAILABLE END RECORDED"
    assert "requested_end" in capped[0]
    assert "ES" in (outcome.get("capped") or []), "CAPPED READ LOOKS LIKE A FULL SUCCESS"


class _FakeFullConnector(_FakeConnector):
    """Serves the whole request (no licence limit)."""

    def download_1min(self, tickers, start, end):
        self.calls.append((tickers[0], start, end))
        return pd.DataFrame({
            "time": [pd.Timestamp("2026-04-27 20:49:00")], "symbol": [tickers[0]],
            "open": [1.0], "high": [1.2], "low": [0.9], "close": [1.1],
            "volume": [100.0], "instrument_id": [1],
        })


def test_uncapped_require_read_records_no_cap(tmp_path):
    """TWIN: a full sync='require' read has no cap record and no capped outcome."""
    df, fake = _get_require(tmp_path, _FakeFullConnector)
    outcome = df.attrs.get("flexdata_sync_outcome") or {}
    assert fake.calls and all("T" not in str(call[2]) for call in fake.calls), "HARNESS: a full read was capped"
    assert not df.attrs.get("flexdata_capped")
    assert not outcome.get("capped")
