import json

import numpy as np
import pandas as pd
import pytest

from photondata.quality import QualityCatalog, attach_peer_evidence, classify_bars


def bars():
    return pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=4),
            "open": [10.0, 11.0, 12.0, 13.0],
            "high": [11.0, 12.0, 13.0, 14.0],
            "low": [9.0, 10.0, 11.0, 12.0],
            "close": [10.5, 11.5, 12.5, 13.5],
            "volume": [100.0, 110.0, 120.0, 130.0],
        }
    )


def exception(source="eodhd", symbol="CBE"):
    return {
        "source": source,
        "symbol": symbol,
        "start": "2024-01-02",
        "end": "2024-01-03",
        "action": "mask",
        "reason": "reviewed_bad_bar",
        "evidence": "case-1",
        "recorded_at": "2026-07-13T00:00:00Z",
    }


def write_catalog(root, records):
    path = root / "quality" / "exceptions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "exceptions": records}))


def test_classifier_flags_errors_without_redundant_nan_flags():
    frame = bars()
    frame.loc[0, "close"] = np.nan
    frame.loc[1, "low"] = 13
    frame.loc[2, "volume"] = -1
    result = classify_bars(frame, source="alpaca", symbol="AAPL")
    assert {"nonfinite_ohlc", "invalid_ohlc_envelope", "invalid_volume"} <= set(
        result.rule
    )
    at_nan = result[result.time.eq(frame.loc[0, "time"])]
    assert set(at_nan.rule) == {"nonfinite_ohlc"}


def test_classifier_is_stable_under_reordering():
    frame = bars()
    frame.loc[1, "close"] = 1000
    pd.testing.assert_frame_equal(
        classify_bars(frame, source="polygon", symbol="AAPL"),
        classify_bars(
            frame.sample(frac=1, random_state=7), source="polygon", symbol="AAPL"
        ),
    )


def test_catalog_masks_only_matching_source_and_dates(tmp_path):
    write_catalog(tmp_path, [exception()])
    frame = bars().set_index("time")
    masked = QualityCatalog(tmp_path).apply(frame, source="eodhd", symbols=["CBE"])
    assert masked.loc["2024-01-02":"2024-01-03"].isna().all().all()
    pd.testing.assert_frame_equal(
        QualityCatalog(tmp_path).apply(frame, source="polygon", symbols=["CBE"]), frame
    )


def test_catalog_fingerprint_is_order_independent(tmp_path):
    records = [exception(symbol="CBE"), exception(symbol="AAPL")]
    write_catalog(tmp_path, records)
    first = QualityCatalog(tmp_path).fingerprint
    write_catalog(tmp_path, records[::-1])
    second = QualityCatalog(tmp_path).fingerprint
    assert first == second


def test_catalog_reload_observes_create_change_delete_and_recreate(tmp_path):
    catalog = QualityCatalog(tmp_path)
    assert catalog.records() == []
    write_catalog(tmp_path, [exception(source="EODHD/LSE", symbol="vod")])
    assert catalog.records()[0]["source"] == "eodhd/lse"
    assert catalog.records()[0]["symbol"] == "VOD"
    first = catalog.fingerprint
    write_catalog(tmp_path, [exception(source="eodhd/lse", symbol="VOD.L")])
    assert catalog.fingerprint != first
    (tmp_path / "quality" / "exceptions.json").unlink()
    assert catalog.records() == []
    write_catalog(tmp_path, [exception()])
    assert len(catalog.records()) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", "07/13/2026"),
        ("start", "2026-99-99"),
        ("reason", ""),
        ("source", "../bad"),
        ("symbol", "../AAPL"),
        ("recorded_at", "not-a-timestamp"),
    ],
)
def test_catalog_rejects_invalid_records(tmp_path, field, value):
    record = exception()
    record[field] = value
    write_catalog(tmp_path, [record])
    with pytest.raises(ValueError):
        QualityCatalog(tmp_path).records()


def test_missing_peer_preserves_findings_as_not_assessed():
    primary = bars()
    primary.loc[1, "close"] = 1000
    findings = classify_bars(primary, source="alpaca", symbol="AAPL")
    result, coverage = attach_peer_evidence(
        findings, primary=primary, peer=None, peer_source="polygon"
    )
    assert set(result["peer_status"]) == {"not_assessed"}
    assert coverage == {"matched": 0, "not_assessed": len(primary)}


def test_peer_return_disagreement_is_strictly_greater_than_boundary():
    primary = bars()
    primary.loc[1, "close"] = 11.55  # 10% return
    peer = primary.copy()
    peer.loc[1, "close"] = 13.65  # 30% return
    result, coverage = attach_peer_evidence(
        classify_bars(primary, source="alpaca", symbol="AAPL"),
        primary=primary,
        peer=peer,
        peer_source="polygon",
    )
    assert "peer_return_disagreement" not in set(result["rule"])
    assert coverage == {"matched": 3, "not_assessed": 1}

    peer.loc[1, "close"] = 13.66
    disagreement, _ = attach_peer_evidence(
        classify_bars(primary, source="alpaca", symbol="AAPL"),
        primary=primary,
        peer=peer,
        peer_source="polygon",
    )
    row = disagreement[disagreement.rule.eq("peer_return_disagreement")].iloc[0]
    assert row.recommended_action == "review"


def test_peer_returns_do_not_fill_across_missing_close():
    primary = bars()
    peer = bars()
    peer.loc[1, "close"] = np.nan
    result, coverage = attach_peer_evidence(
        classify_bars(primary, source="alpaca", symbol="AAPL"),
        primary=primary,
        peer=peer,
        peer_source="polygon",
        source="alpaca",
        symbol="AAPL",
    )
    assert coverage == {"matched": 1, "not_assessed": 3}
    assert "peer_return_disagreement" not in set(result.rule)
