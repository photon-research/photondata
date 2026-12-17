import json
import pandas as pd
import pytest
from photondata.core import FlexData


def bars(symbol="AAPL"):
    return pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=3),
            "symbol": symbol,
            "open": [10.0, 11.0, 12.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "close": [10.5, 11.5, 12.5],
            "volume": [100.0, 110.0, 120.0],
        }
    )


def test_strict_realtime_raises_when_snapshot_is_empty(tmp_path, monkeypatch):
    # Realtime is only required during a session; pin the clock to one.
    fixed = pd.Timestamp("2024-01-03 12:00:00", tz="US/Eastern")
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(
        lambda tz=None: fixed.tz_localize(None) if tz is None else fixed.tz_convert(tz)))
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol("polygon", "AAPL", bars(), "1d", True)
    monkeypatch.setattr(db, "_fetch_realtime_candle", lambda *args, **kwargs: pd.DataFrame())

    with pytest.raises(RuntimeError, match="Realtime snapshot required"):
        db.get(
            "AAPL",
            source="polygon",
            sync=False,
            realtime=True,
            strict_realtime=True,
        )


def test_strict_read_masks_and_preserves_default(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol("polygon", "AAPL", bars(), "1d", True)
    path = tmp_path / "quality" / "exceptions.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "exceptions": [
                    {
                        "source": "polygon",
                        "symbol": "AAPL",
                        "start": "2024-01-02",
                        "end": "2024-01-02",
                        "action": "mask",
                        "reason": "fixture",
                        "evidence": "test",
                        "recorded_at": "2026-07-13T00:00:00Z",
                    }
                ],
            }
        )
    )
    raw = db.get("AAPL", source="polygon", sync=False, realtime=False)
    strict = db.get(
        "AAPL", source="polygon", sync=False, realtime=False, quality="strict"
    )
    assert raw.loc["2024-01-02", "close"] == 11.5 and pd.isna(
        strict.loc["2024-01-02", "close"]
    )
    assert strict.attrs["quality"]["source"] == "polygon"


def test_source_alias_is_exact_and_malformed_catalog_only_blocks_strict(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol("polygon", "AAPL", bars(), "1d", True)
    baseline = db.get("AAPL", source="polygon", sync=False, realtime=False)
    source = db.get(
        "AAPL", source="polygon", sync=False, realtime=False, quality="source"
    )
    pd.testing.assert_frame_equal(source, baseline)
    path = tmp_path / "quality" / "exceptions.json"
    path.parent.mkdir()
    path.write_text("not-json")
    pd.testing.assert_frame_equal(
        db.get("AAPL", source="polygon", sync=False, realtime=False), baseline
    )
    with pytest.raises(ValueError):
        db.get("AAPL", source="polygon", sync=False, realtime=False, quality="strict")


def test_strict_multi_symbol_stack_and_wide_preserve_shape(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    for symbol in ("AAPL", "MSFT"):
        db._store.write_symbol("polygon", symbol, bars(symbol), "1d", True)
    path = tmp_path / "quality" / "exceptions.json"
    path.parent.mkdir()
    record = {
        "source": "polygon",
        "symbol": "AAPL",
        "start": "2024-01-02",
        "end": "2024-01-02",
        "action": "mask",
        "reason": "fixture",
        "evidence": "test",
        "recorded_at": "2026-07-13T00:00:00Z",
    }
    path.write_text(json.dumps({"schema_version": 1, "exceptions": [record]}))
    stacked = db.get(
        ["AAPL", "MSFT"], source="polygon", sync=False, realtime=False,
        quality="strict", stack=True,
    )
    wide = db.get(
        ["AAPL", "MSFT"], source="polygon", sync=False, realtime=False,
        quality="strict", stack=False,
    )
    assert len(stacked) == 6 and len(wide) == 3
    assert stacked.attrs["quality"] == wide.attrs["quality"]
    assert pd.isna(stacked.loc[(pd.Timestamp("2024-01-02"), "AAPL"), "close"])
    assert stacked.loc[(pd.Timestamp("2024-01-02"), "MSFT"), "close"] == 11.5


def test_strict_rejects_unsupported(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    with pytest.raises(ValueError, match="daily"):
        db.get("AAPL", timeframe="5m", quality="strict", sync=False)
    with pytest.raises(ValueError, match="futures"):
        db.get("ES", market="futures", quality="strict", sync=False)


def test_audit_is_local_and_missing_peer_is_not_assessed(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol("alpaca", "AAPL", bars(), "1d", True)
    audit = db.audit_quality(source="alpaca", peer_source="polygon")
    manifest = audit.attrs["manifest"]
    assert manifest["rows_scanned"] == 3
    assert manifest["peer_rows_not_assessed"] == 3
    assert manifest["symbols_missing"] == []


def test_audit_rejects_same_source_and_does_not_compare_crypto_peer(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol("binance/crypto", "BTCUSDT", bars("BTCUSDT"), "1d", False)
    db._store.write_symbol("polygon", "BTCUSDT", bars("BTCUSDT"), "1d", False)
    audit = db.audit_quality(
        "BTCUSDT", source="binance/crypto", peer_source="polygon", adjusted=False
    )
    assert audit.attrs["manifest"]["peer_rows_matched"] == 0
    assert audit.attrs["manifest"]["peer_rows_not_assessed"] == 3
    with pytest.raises(ValueError, match="must differ"):
        db.audit_quality("BTCUSDT", source="binance/crypto", peer_source="binance/crypto")


def test_audit_reports_missing_symbols(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol("polygon", "AAPL", bars(), "1d", True)
    audit = db.audit_quality(["AAPL", "MISSING"], source="polygon")
    assert audit.attrs["manifest"]["symbols_missing"] == ["MISSING"]
    with pytest.raises(ValueError, match="none.*readable"):
        db.audit_quality(["MISSING"], source="polygon")


def test_clean_audit_has_fixed_columns_and_row_level_peer_coverage(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    for source in ("alpaca", "polygon"):
        db._store.write_symbol(source, "AAPL", bars(), "1d", True)
    audit = db.audit_quality("AAPL", source="alpaca", peer_source="polygon")
    from photondata.quality import FINDING_COLUMNS

    assert list(audit.columns) == FINDING_COLUMNS
    assert audit.empty
    assert audit.attrs["manifest"]["peer_rows_matched"] == 2
    assert audit.attrs["manifest"]["peer_rows_not_assessed"] == 1


def test_only_reviewed_case_is_masked_in_compact_regression_set(tmp_path):
    db = FlexData(str(tmp_path), show_progress=False)
    symbols = ["CBE", "GME", "SPLIT", "RSPLIT", "REUSE"]
    for symbol in symbols:
        db._store.write_symbol("eodhd", symbol, bars(symbol), "1d", True)
    path = tmp_path / "quality" / "exceptions.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "exceptions": [
                    {
                        "source": "eodhd",
                        "symbol": "CBE",
                        "start": "2024-01-02",
                        "end": "2024-01-02",
                        "action": "mask",
                        "reason": "reviewed_bad_bar",
                        "evidence": "compact regression case",
                        "recorded_at": "2026-07-13T00:00:00Z",
                    }
                ],
            }
        )
    )
    result = db.get(
        symbols, source="eodhd", quality="strict", sync=False, realtime=False
    )
    date = pd.Timestamp("2024-01-02")
    assert pd.isna(result.loc[(date, "CBE"), "close"])
    assert result.loc[(date, symbols[1:]), "close"].notna().all()


def test_eodhd_adjustment_policy_configures_future_ingestion_only(tmp_path):
    db = FlexData(
        str(tmp_path),
        connector_options={"eodhd": {"api_key": "x", "adjustment_policy": "strict"}},
        show_progress=False,
    )
    assert db._get_connector("eodhd").adjustment_policy == "strict"


@pytest.mark.parametrize(
    "source,market,symbol,adjusted",
    [
        ("eodhd", None, "AAPL", True),
        ("polygon", None, "AAPL", True),
        ("alpaca", None, "AAPL", True),
        ("binance/crypto", "crypto", "BTCUSDT", False),
    ],
)
def test_each_supported_source_audits_without_peer(
    tmp_path, source, market, symbol, adjusted
):
    db = FlexData(str(tmp_path), show_progress=False)
    db._store.write_symbol(source, symbol, bars(symbol), "1d", adjusted)
    audit = db.audit_quality(symbol, source=source, market=market)
    assert audit.attrs["manifest"]["symbols_scanned"] == 1
    assert audit.attrs["manifest"]["peer_rows_not_assessed"] == 0
