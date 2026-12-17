import pandas as pd
from unittest.mock import patch
from photondata.core import FlexData
from photondata.connectors.base import BaseConnector


_FAKE_NOW = pd.Timestamp("2026-04-01 10:00", tz="US/Eastern")
_CHECK_DATE = "2026-03-31"


class _SnapshotConnector(BaseConnector):
    def __init__(
        self, snapshot_df: pd.DataFrame | None = None, *, raise_snapshot: bool = False
    ):
        self.snapshot_df = snapshot_df if snapshot_df is not None else pd.DataFrame()
        self.raise_snapshot = bool(raise_snapshot)
        self.snapshot_calls = []

    def download_bars(self, symbol, timeframe, start, end, adjusted):
        return pd.DataFrame()

    def download_daily_snapshot_multi(self, symbols, date, adjusted, **kwargs):
        self.snapshot_calls.append((tuple(symbols), date, adjusted))
        if self.raise_snapshot:
            raise RuntimeError("snapshot failed")
        return self.snapshot_df.copy()

    def list_symbols(self, market="stocks", type="CS"):
        return []


def _seed_adjusted_state(
    db: FlexData, *, source: str, closes: dict[str, float], asof_date: str = _CHECK_DATE
) -> dict:
    state = {}
    for symbol, close in closes.items():
        df = pd.DataFrame(
            {
                "time": [pd.Timestamp(asof_date)],
                "symbol": [symbol],
                "open": [close],
                "high": [close],
                "low": [close],
                "close": [close],
                "volume": [1.0],
            }
        )
        db._store.write_symbol(source, symbol, df, "1d", True)
        state[symbol] = {
            "1d": {
                "adjusted": {
                    "start": asof_date,
                    "end": asof_date,
                    "last_updated": asof_date,
                }
            }
        }
    db._store.write_state(source, state)
    return state


def test_diff_detect_uses_snapshot_and_detects_only_changed(tmp_path):
    db = FlexData(str(tmp_path))
    source = "eodhd"
    state = _seed_adjusted_state(db, source=source, closes={"AAPL": 100.0, "MSFT": 200.0})
    remote = pd.DataFrame(
        {
            "time": [pd.Timestamp(_CHECK_DATE), pd.Timestamp(_CHECK_DATE)],
            "symbol": ["AAPL", "MSFT"],
            "close": [100.05, 201.0],  # AAPL within threshold, MSFT above threshold
        }
    )
    connector = _SnapshotConnector(remote)
    with patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW):
        changed = db._diff_detect_changed_symbols(source, connector, ["AAPL", "MSFT"], state)
    assert changed == ["MSFT"]
    assert connector.snapshot_calls == [(('AAPL', 'MSFT'), _CHECK_DATE, True)]


def test_diff_detect_uses_snapshot_for_namespaced_eodhd_source(tmp_path):
    source = "eodhd/to"
    db = FlexData(str(tmp_path))
    state = _seed_adjusted_state(
        db, source=source, closes={"AAPL": 100.0, "MSFT": 200.0}
    )
    remote = pd.DataFrame(
        {
            "time": [pd.Timestamp(_CHECK_DATE), pd.Timestamp(_CHECK_DATE)],
            "symbol": ["AAPL", "MSFT"],
            "close": [100.05, 201.0],
        }
    )
    connector = _SnapshotConnector(remote)

    with patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW):
        changed = db._diff_detect_changed_symbols(
            source, connector, ["AAPL", "MSFT"], state
        )

    assert changed == ["MSFT"]
    assert connector.snapshot_calls == [(('AAPL', 'MSFT'), _CHECK_DATE, True)]


def test_diff_detect_bulk_exception_falls_back_to_all_symbols(tmp_path):
    db = FlexData(str(tmp_path))
    source = "eodhd"
    state = _seed_adjusted_state(db, source=source, closes={"AAPL": 100.0, "MSFT": 200.0})
    connector = _SnapshotConnector(raise_snapshot=True)
    with patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW):
        changed = db._diff_detect_changed_symbols(source, connector, ["AAPL", "MSFT"], state)
    assert changed == ["AAPL", "MSFT"]


def test_diff_detect_empty_bulk_response_falls_back_to_all_symbols(tmp_path):
    db = FlexData(str(tmp_path))
    source = "eodhd"
    state = _seed_adjusted_state(db, source=source, closes={"AAPL": 100.0, "MSFT": 200.0})
    connector = _SnapshotConnector(pd.DataFrame())
    with patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW):
        changed = db._diff_detect_changed_symbols(source, connector, ["AAPL", "MSFT"], state)
    assert changed == ["AAPL", "MSFT"]


def test_diff_detect_aligns_to_single_recent_remote_date(tmp_path):
    db = FlexData(str(tmp_path))
    source = "eodhd"
    compare_date = "2026-03-30"  # check_date is 2026-03-31; this simulates holiday/date mismatch
    state = _seed_adjusted_state(
        db, source=source, closes={"AAPL": 100.0, "MSFT": 200.0}, asof_date=compare_date
    )
    remote = pd.DataFrame(
        {
            "time": [pd.Timestamp(compare_date), pd.Timestamp(compare_date)],
            "symbol": ["AAPL", "MSFT"],
            "close": [100.05, 201.0],  # AAPL within threshold, MSFT above threshold
        }
    )
    connector = _SnapshotConnector(remote)
    with patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW):
        changed = db._diff_detect_changed_symbols(source, connector, ["AAPL", "MSFT"], state)
    assert changed == ["MSFT"]


def test_diff_detect_mixed_remote_dates_falls_back_to_all_symbols(tmp_path):
    db = FlexData(str(tmp_path))
    source = "eodhd"
    state = _seed_adjusted_state(db, source=source, closes={"AAPL": 100.0, "MSFT": 200.0})
    remote = pd.DataFrame(
        {
            "time": [pd.Timestamp("2026-03-30"), pd.Timestamp("2026-03-31")],
            "symbol": ["AAPL", "MSFT"],
            "close": [100.0, 200.0],
        }
    )
    connector = _SnapshotConnector(remote)
    with patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW):
        changed = db._diff_detect_changed_symbols(source, connector, ["AAPL", "MSFT"], state)
    assert changed == ["AAPL", "MSFT"]


def test_diff_detect_too_stale_remote_date_falls_back_to_all_symbols(tmp_path):
    db = FlexData(str(tmp_path))
    source = "eodhd"
    stale_date = "2026-03-20"  # > 5 BDays behind 2026-03-31
    state = _seed_adjusted_state(
        db, source=source, closes={"AAPL": 100.0, "MSFT": 200.0}, asof_date=stale_date
    )
    remote = pd.DataFrame(
        {
            "time": [pd.Timestamp(stale_date), pd.Timestamp(stale_date)],
            "symbol": ["AAPL", "MSFT"],
            "close": [100.0, 200.0],
        }
    )
    connector = _SnapshotConnector(remote)
    with patch("photondata.core.pd.Timestamp.now", return_value=_FAKE_NOW):
        changed = db._diff_detect_changed_symbols(source, connector, ["AAPL", "MSFT"], state)
    assert changed == ["AAPL", "MSFT"]
