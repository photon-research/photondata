import json
import sys

import pandas as pd

import photondata
from photondata.__main__ import main
from photondata.quality import FINDING_COLUMNS


class FakeDb:
    def __init__(self, audit):
        self.audit = audit
        self.calls = []

    def audit_quality(self, symbols, **kwargs):
        self.calls.append((symbols, kwargs))
        return self.audit


def audit_frame(rows=1):
    frame = pd.DataFrame(
        [
            {
                "source": "alpaca",
                "symbol": "AAPL",
                "time": pd.Timestamp("2024-01-02"),
                "rule": "extreme_return",
                "severity": "warning",
                "recommended_action": "review",
                "observed_value": 6.0,
                "peer_source": None,
                "peer_status": "not_requested",
                "peer_value": float("nan"),
                "detail": "test",
            }
            for _ in range(rows)
        ],
        columns=FINDING_COLUMNS,
    )
    frame.attrs["manifest"] = {"schema_version": 1, "findings": rows}
    return frame


def test_audit_cli_writes_csv_and_manifest(tmp_path, monkeypatch):
    db = FakeDb(audit_frame())
    monkeypatch.setattr(photondata, "open", lambda path: db)
    output = tmp_path / "audit.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["photondata", "audit-quality", "--source", "alpaca", "--output", str(output)],
    )
    main()
    assert db.calls[0][0] is None
    assert output.exists()
    assert json.loads((tmp_path / "audit.csv.manifest.json").read_text())["findings"] == 1


def test_audit_cli_console_caps_findings_at_fifty(monkeypatch, capsys):
    db = FakeDb(audit_frame(51))
    monkeypatch.setattr(photondata, "open", lambda path: db)
    monkeypatch.setattr(sys, "argv", ["photondata", "audit-quality", "--source", "alpaca"])
    main()
    assert capsys.readouterr().out.count("extreme_return") == 50
