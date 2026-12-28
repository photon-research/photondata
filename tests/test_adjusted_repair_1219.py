"""Adjusted bars never go to or below zero (IP's DS Smith spin-off, 2026-12-07)."""
from unittest.mock import MagicMock

import pandas as pd
import pytest

from photondata._adjusted_repair import drop_impossible_steps, has_nonpositive, repair_store
from photondata.connectors.alpaca import AlpacaConnector
from tests.test_connector_alpaca import _make_mock_barset, _make_mock_barset_multi

DAYS = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"]
RAW = [32.24, 31.30, 32.17, 32.73, 32.06, 30.75]
# A dividend factor 0.99 before 12-03, then Alpaca's IP spin-off factor -1.3057 before 12-07.
ADJ_FACTOR = [-1.3057 * 0.99, -1.3057 * 0.99, -1.3057, -1.3057, 1.0, 1.0]


def _frame(closes, factor=None, symbol="IP"):
    f = factor or [1.0] * len(closes)
    rows = []
    for d, c, k in zip(DAYS, closes, f):
        px = c * k
        rows.append({"time": pd.Timestamp(d), "symbol": symbol, "open": px, "high": px * 1.01 if px > 0 else px * 0.99,
                     "low": px * 0.99 if px > 0 else px * 1.01, "close": px, "volume": 1000.0, "vwap": px})
    return pd.DataFrame(rows)


def _rows(frame):
    return [{"timestamp": f"{t.date()}T05:00:00Z", "open": o, "high": h, "low": lo, "close": c,
             "volume": v, "trade_count": 1, "vwap": w}
            for t, o, h, lo, c, v, w in frame[["time", "open", "high", "low", "close", "volume", "vwap"]].itertuples(
                index=False)]


def test_impossible_step_dropped_real_steps_kept():
    fixed, dropped = drop_impossible_steps(_frame(RAW, ADJ_FACTOR), _frame(RAW))
    assert dropped == ["2026-12-04"]
    assert not has_nonpositive(fixed)
    ratio = (fixed["close"] / pd.Series(RAW)).round(6).tolist()
    assert ratio == [0.99, 0.99, 1.0, 1.0, 1.0, 1.0]     # the dividend stays, the spin-off step is gone
    assert fixed["volume"].tolist() == [1000.0] * 6


def test_clean_series_unchanged():
    adj = _frame(RAW, [0.99, 0.99, 1, 1, 1, 1])
    fixed, dropped = drop_impossible_steps(adj, _frame(RAW))
    assert dropped == [] and fixed is adj or fixed.equals(adj)


def _connector(adjusted_barset, raw_barset):
    c = AlpacaConnector(api_key="x", secret_key="y")
    c._data_client = MagicMock()

    def get(req):
        return adjusted_barset if req.adjustment.name == "ALL" else raw_barset
    c._data_client.get_stock_bars.side_effect = get
    return c


def test_download_bars_adjusted_never_nonpositive():
    c = _connector(_make_mock_barset(_rows(_frame(RAW, ADJ_FACTOR)), "IP"), _make_mock_barset(_rows(_frame(RAW)), "IP"))
    df = c.download_bars("IP", "1d", "2026-12-01", "2026-12-08", True)
    assert len(df) == 6 and not has_nonpositive(df)
    assert df["close"].round(4).tolist()[-3:] == [32.73, 32.06, 30.75]


def test_download_bars_multi_adjusted_never_nonpositive():
    adj = _make_mock_barset_multi({"IP": _rows(_frame(RAW, ADJ_FACTOR)), "AAA": _rows(_frame(RAW, symbol="AAA"))})
    raw = _make_mock_barset(_rows(_frame(RAW)), "IP")
    c = _connector(adj, raw)
    df = c.download_bars_multi(["IP", "AAA"], "1d", "2026-12-01", "2026-12-08", True)
    assert set(df["symbol"]) == {"IP", "AAA"} and len(df) == 12
    assert not has_nonpositive(df)
    assert df[df.symbol == "AAA"]["close"].tolist() == RAW


def test_repair_store(tmp_path):
    base = tmp_path / "alpaca" / "bars" / "1d"
    (base / "adjusted").mkdir(parents=True)
    (base / "raw").mkdir(parents=True)
    _frame(RAW, ADJ_FACTOR).to_parquet(base / "adjusted" / "IP.parquet", index=False)
    _frame(RAW).to_parquet(base / "raw" / "IP.parquet", index=False)
    _frame(RAW, symbol="AAA").to_parquet(base / "adjusted" / "AAA.parquet", index=False)
    out = repair_store(tmp_path)
    assert out == [{"file": "IP.parquet", "rows": 6, "steps_dropped": "2026-12-04"}]
    back = pd.read_parquet(base / "adjusted" / "IP.parquet")
    assert not has_nonpositive(back) and back["close"].round(4).tolist()[-1] == 30.75
    assert repair_store(tmp_path) == []


def test_zero_run_rebuilt_from_raw():
    # A factor so small the adjusted price rounds to 0.00 (LDTC): those sessions come back as raw x kept factor.
    fixed, dropped = drop_impossible_steps(_frame(RAW, [0, 0, 0, 0.98, 1, 1]), _frame(RAW))
    assert dropped == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert (fixed["close"] / pd.Series(RAW)).round(6).tolist() == [0.98, 0.98, 0.98, 0.98, 1.0, 1.0]


def test_window_ending_inside_impossible_run_is_left_for_refusal():
    # The later real step is outside the window, so no factor is guessed.
    adj = _frame(RAW[:4], ADJ_FACTOR[:4])
    fixed, dropped = drop_impossible_steps(adj, _frame(RAW[:4]))
    assert dropped == [] and has_nonpositive(fixed)


def test_unrepairable_symbol_is_failed_not_written():
    zeros = _frame(RAW, [0, 0, 0, 0.98, 1, 1], symbol="LDTC")
    c = _connector(_make_mock_barset_multi({"LDTC": _rows(zeros), "AAA": _rows(_frame(RAW, symbol="AAA"))}), None)
    c._data_client.get_stock_bars.side_effect = lambda req: (
        _make_mock_barset_multi({"LDTC": _rows(zeros), "AAA": _rows(_frame(RAW, symbol="AAA"))})
        if req.adjustment.name == "ALL" else (_ for _ in ()).throw(RuntimeError("raw timeout")))
    df = c.download_bars_multi(["LDTC", "AAA"], "1d", "2026-12-01", "2026-12-08", True)
    assert set(df["symbol"]) == {"AAA"} and not has_nonpositive(df)
    assert "LDTC" in df.attrs["_flexdata_failed_symbols"]
    single = c.download_bars("LDTC", "1d", "2026-12-01", "2026-12-08", True)
    assert single.empty and "LDTC" in single.attrs["_flexdata_failed_symbols"]


def test_repair_store_holds_the_sync_file_lock(tmp_path, monkeypatch):
    import contextlib
    import photondata._adjusted_repair as mod
    held = []

    @contextlib.contextmanager
    def lock(source_dir, path):
        held.append((source_dir.name, path.name))
        yield
    monkeypatch.setattr(mod, "_file_lock", lock)
    base = tmp_path / "alpaca" / "bars" / "1d"
    (base / "adjusted").mkdir(parents=True)
    (base / "raw").mkdir(parents=True)
    _frame(RAW, ADJ_FACTOR).to_parquet(base / "adjusted" / "IP.parquet", index=False)
    _frame(RAW).to_parquet(base / "raw" / "IP.parquet", index=False)
    repair_store(tmp_path)
    assert held == [("alpaca", "IP.parquet")]
