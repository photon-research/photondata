from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

FINDING_COLUMNS = [
    "source",
    "symbol",
    "time",
    "rule",
    "severity",
    "recommended_action",
    "observed_value",
    "peer_source",
    "peer_status",
    "peer_value",
    "detail",
]
OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
FIELDS = {
    "source",
    "symbol",
    "start",
    "end",
    "action",
    "reason",
    "evidence",
    "recorded_at",
}
SOURCE_RE = re.compile(r"^[a-z0-9_-]+$")
SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9._^=-]*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def classify_bars(
    frame: pd.DataFrame, *, source: str, symbol: str, market: str | None = None
) -> pd.DataFrame:
    required = {"time", *OHLCV_COLUMNS}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"missing bar columns: {missing}")
    work = frame.copy()
    work["time"] = pd.to_datetime(work["time"])
    work = work.sort_values("time", kind="mergesort").reset_index(drop=True)
    num = work[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(num[["open", "high", "low", "close"]]).all(axis=1)
    positive = num[["open", "high", "low", "close"]].gt(0).all(axis=1)
    tol = num[["open", "high", "low", "close"]].abs().max(axis=1) * 1e-10 + 1e-12
    duplicate = work.time.duplicated(keep=False)
    close = num.close.mask(duplicate)
    ret = close.pct_change(fill_method=None)
    nxt = ret.shift(-1)
    rules = {
        "nonfinite_ohlc": ~finite,
        "nonpositive_ohlc": finite & ~positive,
        "invalid_ohlc_envelope": finite
        & positive
        & ~(
            num.high.add(tol).ge(num[["open", "low", "close"]].max(axis=1))
            & num.low.sub(tol).le(num[["open", "high", "close"]].min(axis=1))
        ),
        "invalid_volume": ~(
            num.volume.isna() | (np.isfinite(num.volume) & num.volume.ge(0))
        ),
        "duplicate_time": duplicate,
        "extreme_return": ret.abs().gt(5),
        "near_reversal": ret.abs().gt(0.5)
        & (((1 + ret) * (1 + nxt) - 1).abs().le(0.2)),
    }
    rows = []
    for rule, mask in rules.items():
        for i in work.index[mask.fillna(False)]:
            rows.append(
                {
                    "source": source,
                    "symbol": symbol.upper(),
                    "time": work.at[i, "time"],
                    "rule": rule,
                    "severity": "warning"
                    if rule in {"extreme_return", "near_reversal"}
                    else "error",
                    "recommended_action": "review",
                    "observed_value": float(ret.at[i])
                    if rule in {"extreme_return", "near_reversal"}
                    else None,
                    "peer_source": None,
                    "peer_status": "not_requested",
                    "peer_value": np.nan,
                    "detail": "source-local classifier",
                }
            )
    return pd.DataFrame(rows, columns=FINDING_COLUMNS).sort_values(
        ["time", "rule"], ignore_index=True
    )


def _return_evidence(frame: pd.DataFrame) -> pd.Series:
    """Return unambiguous no-fill close returns indexed by normalized time."""
    work = frame[["time", "close"]].copy()
    work["time"] = pd.to_datetime(work["time"])
    work = work.sort_values("time", kind="mergesort")
    duplicate = work["time"].duplicated(keep=False)
    work.loc[duplicate, "close"] = np.nan
    work = work.drop_duplicates("time", keep="first").set_index("time")
    close = pd.to_numeric(work["close"], errors="coerce")
    returns = close.pct_change(fill_method=None)
    return returns.where(np.isfinite(returns))


def attach_peer_evidence(
    findings: pd.DataFrame,
    *,
    primary: pd.DataFrame,
    peer: pd.DataFrame | None,
    peer_source: str,
    source: str | None = None,
    symbol: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach optional peer-return evidence without changing local conclusions."""
    result = findings.copy().reindex(columns=FINDING_COLUMNS)
    if peer is None or peer.empty:
        result["peer_source"] = peer_source
        result["peer_status"] = "not_assessed"
        return result, {"matched": 0, "not_assessed": len(primary)}

    primary_returns = _return_evidence(primary)
    peer_returns = _return_evidence(peer)
    evidence = pd.concat(
        [primary_returns.rename("primary"), peer_returns.rename("peer")], axis=1
    )
    evidence = evidence[np.isfinite(evidence.primary) & np.isfinite(evidence.peer)]
    primary_times = pd.to_datetime(primary["time"])
    matched = int(primary_times.isin(evidence.index).sum())
    coverage = {"matched": matched, "not_assessed": len(primary) - matched}

    result["peer_source"] = peer_source
    if not result.empty:
        positions = pd.to_datetime(result["time"])
        result["peer_status"] = np.where(
            positions.isin(evidence.index), "matched", "not_assessed"
        )
        result["peer_value"] = positions.map(evidence["peer"])

    disagreements = evidence[(evidence.primary - evidence.peer).abs() > 0.20]
    if not disagreements.empty:
        resolved_source = source or (
            str(result.iloc[0].source) if not result.empty else "unknown"
        )
        resolved_symbol = symbol or (
            str(result.iloc[0].symbol) if not result.empty else "UNKNOWN"
        )
        extra = pd.DataFrame(
            [
                {
                    "source": resolved_source,
                    "symbol": resolved_symbol,
                    "time": time,
                    "rule": "peer_return_disagreement",
                    "severity": "warning",
                    "recommended_action": "review",
                    "observed_value": row.primary,
                    "peer_source": peer_source,
                    "peer_status": "matched",
                    "peer_value": row.peer,
                    "detail": "absolute peer return difference exceeds 0.20",
                }
                for time, row in disagreements.iterrows()
            ],
            columns=FINDING_COLUMNS,
        )
        result = pd.concat([result, extra], ignore_index=True)
    return result.sort_values(["time", "rule"], ignore_index=True), coverage


class QualityCatalog:
    def __init__(self, root):
        self.path = Path(root) / "quality" / "exceptions.json"
        self._identity = object()
        self._records = []
        self._fingerprint = ""

    def _load(self):
        ident = (
            (self.path.stat().st_mtime_ns, self.path.stat().st_size)
            if self.path.exists()
            else None
        )
        if ident == self._identity:
            return
        payload = (
            json.loads(self.path.read_text())
            if ident
            else {"schema_version": 1, "exceptions": []}
        )
        if (
            not isinstance(payload, dict)
            or set(payload) != {"schema_version", "exceptions"}
            or payload["schema_version"] != 1
            or not isinstance(payload["exceptions"], list)
        ):
            raise ValueError("invalid quality exceptions schema")
        records = []
        for raw in payload["exceptions"]:
            if not isinstance(raw, dict) or set(raw) != FIELDS:
                raise ValueError("invalid quality exception fields")
            r = dict(raw)
            r["source"] = str(r["source"]).strip().lower()
            r["symbol"] = str(r["symbol"]).strip().upper()
            if (
                any(not SOURCE_RE.fullmatch(p) for p in r["source"].split("/"))
                or not SYMBOL_RE.fullmatch(r["symbol"])
            ):
                raise ValueError("invalid source or symbol")
            if any(
                not isinstance(r[k], str) or not DATE_RE.fullmatch(r[k])
                for k in ("start", "end")
            ):
                raise ValueError("dates must be YYYY-MM-DD")
            try:
                start, end = pd.Timestamp(r["start"]), pd.Timestamp(r["end"])
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid exception date") from exc
            if (
                end < start
                or r["action"] != "mask"
                or not str(r["reason"]).strip()
                or not str(r["evidence"]).strip()
            ):
                raise ValueError("invalid exception")
            try:
                ts = pd.Timestamp(r["recorded_at"])
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid recorded_at timestamp") from exc
            if ts.tzinfo is None or ts.utcoffset() != pd.Timedelta(0):
                raise ValueError("recorded_at must be UTC")
            records.append(r)
        records.sort(
            key=lambda r: (
                r["source"],
                r["symbol"],
                r["start"],
                r["end"],
                r["action"],
                r["reason"],
            )
        )
        canonical = {"schema_version": 1, "exceptions": records}
        self._records, self._identity = records, ident
        self._fingerprint = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def records(self):
        self._load()
        return [dict(r) for r in self._records]

    @property
    def fingerprint(self):
        self._load()
        return self._fingerprint

    def apply(self, frame: pd.DataFrame, *, source: str, symbols: Iterable[str]):
        records = [r for r in self.records() if r["source"] == source.lower()]
        if frame.empty or not records:
            return frame
        out = frame.copy()
        multi = isinstance(out.index, pd.MultiIndex) and "symbol" in out.index.names
        dates = pd.DatetimeIndex(
            out.index.get_level_values("time") if multi else out.index
        ).normalize()
        row_symbols = (
            out.index.get_level_values("symbol").astype(str).str.upper()
            if multi
            else None
        )
        allowed = {str(s).upper() for s in symbols}
        for r in records:
            if r["symbol"] not in allowed:
                continue
            mask = (dates >= pd.Timestamp(r["start"])) & (
                dates <= pd.Timestamp(r["end"])
            )
            if multi:
                mask &= row_symbols == r["symbol"]
            out.loc[mask, [c for c in OHLCV_COLUMNS if c in out.columns]] = np.nan
        return out
