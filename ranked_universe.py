"""Ranked-universe helpers for the first-class `fd.get(..., universe=...)` path.

High-level scope and gotchas:
- v1 ranked selectors are intentionally narrower than the schema: they normalize
  the richer selector shape, but only daily raw ranking inputs and daily-session
  lag semantics are supported.
- v1 metric support is limited to rolling dollar volume and rolling share volume.
    Turnover-style ranking is deferred until this path has first-class
    shares-outstanding reference data.
- Legacy flat ranked specs normalize into the richer selector contract so the
  current public API keeps working while the cacheable shape becomes explicit.
- Ranked membership dates are selector-decision dates. `asof_lag_sessions`
  shifts ranked pairs forward on the ranking-input calendar; callers must pad
  the query start if they want early request dates to have usable membership.
- Historical ranked cache keys should reflect output-affecting options, but
  warning-only controls such as strict validation flags should not fragment the
  cache.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pandas.tseries.offsets import BDay

INTERNAL_RANKED_MEMBERSHIP_COLUMN = "__fd_ranked_membership"
RANKED_CACHE_SCHEMA_VERSION = 2
RANKED_CACHE_KIND = "ranked_universe"

_SUPPORTED_METRIC_KINDS = {
    "rolling_dollar_volume": "nominal",
    "rolling_share_volume": "volume",
}
_ELIGIBILITY_PASSTHROUGH_KEYS = (
    "asset_types",
    "exclude_asset_types",
    "asset_metadata_source",
    "min_history_sessions",
    "min_valid_bars_pct",
    "exclude_otc",
    "active_only",
    "tradable_only",
    "primary_exchanges",
    "currency",
)
_VALIDATION_ONLY_SOURCE_OPTS = {
    "auction_strict",
    "auction_diff_warn_threshold",
    "auction_warn_same_day_missing_after_close_only",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _normalize_source_name(value: Any) -> str:
    return str(value).lower().strip()


def _coerce_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "y"}:
            return True
        if text in {"false", "0", "no", "n"}:
            return False
        raise ValueError(f"{field_name} must be a boolean")
    return bool(value)


def _normalize_upper_list(value: Any, *, field_name: str) -> list[str]:
    if isinstance(value, str):
        raw_values = [value]
    else:
        try:
            raw_values = list(value)
        except TypeError:
            raw_values = [value]
    out = [str(v).strip().upper() for v in raw_values if str(v).strip()]
    if not out:
        raise ValueError(f"ranked selector.eligibility.{field_name} must be a non-empty string or list")
    return list(dict.fromkeys(out))


def normalize_ranked_universe_spec(spec: dict, *, default_output_source: str) -> dict:
    """Return the normalized ranked selector shape described by the v1 spec."""
    if not isinstance(spec, dict):
        raise ValueError("ranked universe spec must be a dict")
    if str(spec.get("kind") or "").lower().strip() != "ranked":
        raise ValueError("ranked universe spec requires kind='ranked'")

    normalized = copy.deepcopy(spec)
    if "selector" not in normalized:
        flat_spec = copy.deepcopy(normalized)
        by = str(normalized.get("by") or "nominal").lower().strip()
        metric = {
            "kind": {
                "nominal": "rolling_dollar_volume",
                "volume": "rolling_share_volume",
            }.get(by, by),
            "lookback": int(normalized.get("window") or 63),
            "agg": str(normalized.get("method") or "median").lower().strip(),
            "min_periods": int(normalized.get("min_periods") or 1),
        }
        if metric["agg"] == "ewm" and normalized.get("ewm_alpha") is not None:
            metric["ewm_alpha"] = float(normalized.get("ewm_alpha"))
        normalized = {
            "kind": "ranked",
            "selector": {
                "input": {
                    "source": _normalize_source_name(normalized.get("source") or default_output_source),
                    "timeframe": "1d",
                    "adjusted": False,
                },
                "top": int(normalized.get("top") or 0),
                "rebalance": str(normalized.get("rebalance") or "1D").upper().strip(),
                "asof_lag_sessions": int(normalized.get("asof_lag_sessions") or 0),
                "eligibility": {
                    "min_price": float(normalized.get("min_price") or 1.0),
                },
                "metric": metric,
            },
        }
        for key in _ELIGIBILITY_PASSTHROUGH_KEYS:
            if key in flat_spec:
                normalized["selector"]["eligibility"][key] = flat_spec.get(key)
    else:
        selector = dict(normalized.get("selector") or {})
        raw_input = dict(selector.get("input") or {})
        raw_metric = dict(selector.get("metric") or {})
        raw_eligibility = dict(selector.get("eligibility") or {})
        input_spec = {
            "source": _normalize_source_name(raw_input.get("source") or normalized.get("source") or default_output_source),
            "timeframe": str(raw_input.get("timeframe") or "1d").lower().strip(),
            "adjusted": _coerce_bool(raw_input.get("adjusted", False), field_name="ranked selector.input.adjusted"),
        }
        eligibility = {
            "min_price": float(raw_eligibility.get("min_price") or 1.0),
        }
        for key in _ELIGIBILITY_PASSTHROUGH_KEYS:
            if key in raw_eligibility:
                eligibility[key] = raw_eligibility.get(key)
        metric = {
            "kind": str(raw_metric.get("kind") or "rolling_dollar_volume").lower().strip(),
            "lookback": int(raw_metric.get("lookback") or 63),
            "agg": str(raw_metric.get("agg") or "median").lower().strip(),
            "min_periods": int(raw_metric.get("min_periods") or 1),
        }
        if metric["agg"] == "ewm" and raw_metric.get("ewm_alpha") is not None:
            metric["ewm_alpha"] = float(raw_metric.get("ewm_alpha"))
        selector["input"] = input_spec
        selector["top"] = int(selector.get("top") or normalized.get("top") or 0)
        selector["rebalance"] = str(selector.get("rebalance") or "1D").upper().strip()
        selector["asof_lag_sessions"] = int(selector.get("asof_lag_sessions") or 0)
        selector["eligibility"] = eligibility
        selector["metric"] = metric
        normalized = {"kind": "ranked", "selector": selector}
    return normalized


def validate_ranked_universe_v1(spec: dict) -> dict:
    """Validate the normalized ranked spec against the current v1 implementation."""
    selector = dict(spec.get("selector") or {})
    allowed_selector_keys = {"input", "top", "rebalance", "asof_lag_sessions", "eligibility", "metric"}
    extra_selector = sorted(set(selector) - allowed_selector_keys)
    if extra_selector:
        raise ValueError(f"unsupported ranked selector keys in v1: {', '.join(extra_selector)}")

    input_spec = dict(selector.get("input") or {})
    extra_input = sorted(set(input_spec) - {"source", "timeframe", "adjusted"})
    if extra_input:
        raise ValueError(f"unsupported ranked selector.input keys in v1: {', '.join(extra_input)}")
    timeframe = str(input_spec.get("timeframe") or "1d").lower().strip()
    if timeframe != "1d":
        raise ValueError("ranked selector.input.timeframe must be '1d' in v1")
    if bool(input_spec.get("adjusted", False)):
        raise ValueError("ranked selector.input.adjusted=True is not supported in v1")

    rebalance = str(selector.get("rebalance") or "1D").upper().strip()
    if rebalance != "1D":
        raise ValueError("ranked selector.rebalance must be '1D' in v1")

    top = int(selector.get("top") or 0)
    if top < 1:
        raise ValueError("ranked universe requires top>=1")

    lag_sessions = int(selector.get("asof_lag_sessions") or 0)
    if lag_sessions < 0:
        raise ValueError("ranked selector.asof_lag_sessions must be >= 0")

    eligibility = dict(selector.get("eligibility") or {})
    allowed_eligibility = {
        "min_price",
        "asset_types",
        "exclude_asset_types",
        "asset_metadata_source",
        "min_history_sessions",
        "min_valid_bars_pct",
        "exclude_otc",
        "active_only",
        "tradable_only",
        "primary_exchanges",
        "currency",
    }
    extra_eligibility = sorted(set(eligibility) - allowed_eligibility)
    if extra_eligibility:
        raise ValueError(f"unsupported ranked eligibility keys in v1: {', '.join(extra_eligibility)}")
    if "min_history_sessions" in eligibility:
        eligibility["min_history_sessions"] = int(eligibility["min_history_sessions"])
        if eligibility["min_history_sessions"] < 1:
            raise ValueError("ranked selector.eligibility.min_history_sessions must be >= 1")
    if "min_valid_bars_pct" in eligibility:
        pct = float(eligibility["min_valid_bars_pct"])
        if pct <= 0 or pct > 1:
            raise ValueError("ranked selector.eligibility.min_valid_bars_pct must be in (0, 1]")
        eligibility["min_valid_bars_pct"] = pct
    for field_name in ("exclude_otc", "active_only", "tradable_only"):
        if field_name in eligibility:
            eligibility[field_name] = _coerce_bool(
                eligibility[field_name],
                field_name=f"ranked selector.eligibility.{field_name}",
            )
    if "primary_exchanges" in eligibility:
        eligibility["primary_exchanges"] = _normalize_upper_list(
            eligibility["primary_exchanges"],
            field_name="primary_exchanges",
        )
    if "currency" in eligibility:
        eligibility["currency"] = _normalize_upper_list(
            eligibility["currency"],
            field_name="currency",
        )
    selector["eligibility"] = eligibility

    metric = dict(selector.get("metric") or {})
    extra_metric = sorted(set(metric) - {"kind", "lookback", "agg", "min_periods", "ewm_alpha"})
    if extra_metric:
        raise ValueError(f"unsupported ranked metric keys in v1: {', '.join(extra_metric)}")
    metric_kind = str(metric.get("kind") or "").lower().strip()
    if metric_kind not in _SUPPORTED_METRIC_KINDS:
        supported = ", ".join(sorted(_SUPPORTED_METRIC_KINDS))
        raise ValueError(f"unsupported ranked metric.kind in v1: {metric_kind!r}. Supported: {supported}")
    lookback = int(metric.get("lookback") or 0)
    if lookback < 1:
        raise ValueError("ranked metric.lookback must be >= 1")
    agg = str(metric.get("agg") or "median").lower().strip()
    if agg not in {"median", "mean", "ewm"}:
        raise ValueError("ranked metric.agg must be one of: median, mean, ewm")
    min_periods = int(metric.get("min_periods") or 0)
    if min_periods < 1:
        raise ValueError("ranked metric.min_periods must be >= 1")
    if min_periods > lookback:
        raise ValueError("ranked metric.min_periods cannot exceed metric.lookback")
    if agg == "ewm":
        alpha = float(metric.get("ewm_alpha") or 0.2)
        if not (alpha > 0):
            raise ValueError("ranked metric.ewm_alpha must be > 0 when metric.agg='ewm'")
        metric["ewm_alpha"] = alpha
    metric["lookback"] = lookback
    metric["min_periods"] = min_periods
    metric["agg"] = agg
    metric["kind"] = metric_kind
    selector["metric"] = metric
    spec["selector"] = selector

    return spec


def effective_min_history(spec: dict) -> int:
    metric = dict(spec.get("selector", {}).get("metric") or {})
    eligibility = dict(spec.get("selector", {}).get("eligibility") or {})
    metric_min_periods = int(metric.get("min_periods") or 1)
    min_history_sessions = int(eligibility.get("min_history_sessions") or 1)
    pct = float(eligibility.get("min_valid_bars_pct") or 0)
    pct_sessions = math.ceil(int(metric.get("lookback") or 1) * pct) if pct else 1
    return max(metric_min_periods, min_history_sessions, pct_sessions)


def selector_query_start(start, spec: dict, *, calendar_cushion_sessions: int = 5):
    """Extend the selector query start to cover lag and the full metric lookback.

    v1 uses daily-session semantics without an exchange calendar contract. A small
    BDay cushion keeps holiday boundaries from dropping usable early request dates.
    """
    if start is None:
        return None
    lag = int(spec.get("selector", {}).get("asof_lag_sessions") or 0)
    lookback = int(spec.get("selector", {}).get("metric", {}).get("lookback") or 1)
    history = max(effective_min_history(spec), lookback) - 1
    sessions_back = lag + history
    if sessions_back <= 0:
        return pd.Timestamp(start)
    return pd.Timestamp(start) - BDay(sessions_back + calendar_cushion_sessions)


def ranked_pairs_metric_mode(spec: dict) -> str:
    metric = dict(spec.get("selector", {}).get("metric") or {})
    return _SUPPORTED_METRIC_KINDS[str(metric.get("kind") or "").lower().strip()]


def apply_asof_lag_to_pairs(pairs_df: pd.DataFrame, lag_sessions: int, *, calendar_dates=None) -> pd.DataFrame:
    if lag_sessions <= 0 or pairs_df.empty:
        return pairs_df.sort_values(["time", "symbol"]).reset_index(drop=True)
    if calendar_dates is None:
        dates = pd.DatetimeIndex(pd.to_datetime(pairs_df["time"])).normalize().unique().sort_values()
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(calendar_dates)).normalize().unique().sort_values()
    if len(dates) <= lag_sessions:
        return pd.DataFrame(columns=["time", "symbol"])
    mapping = {dates[i]: dates[i + lag_sessions] for i in range(len(dates) - lag_sessions)}
    shifted = pairs_df.copy()
    shifted_dates = pd.DatetimeIndex(pd.to_datetime(shifted["time"])).normalize()
    keep_mask = shifted_dates.isin(mapping)
    if not keep_mask.any():
        return pd.DataFrame(columns=["time", "symbol"])
    shifted = shifted.loc[keep_mask].copy()
    original_dates = pd.DatetimeIndex(pd.to_datetime(shifted["time"])).normalize()
    shifted["time"] = original_dates.map(mapping)
    shifted["time"] = pd.to_datetime(shifted["time"])
    return shifted.sort_values(["time", "symbol"]).reset_index(drop=True)


def normalize_universe_materialization(policy: Optional[dict]) -> dict:
    normalized = {
        "cache": False,
        "artifact": "final_output_panel",
        "chunk_freq": "YS",
        "warmup": "auto",
    }
    if policy is None:
        return normalized
    if not isinstance(policy, dict):
        raise ValueError("universe_materialization must be a dict when provided")
    extra = sorted(set(policy) - set(normalized))
    if extra:
        raise ValueError(f"unsupported universe_materialization keys: {', '.join(extra)}")
    normalized.update(policy)
    normalized["cache"] = _coerce_bool(normalized.get("cache", False), field_name="universe_materialization.cache")
    normalized["artifact"] = str(normalized.get("artifact") or "final_output_panel").strip().lower()
    normalized["chunk_freq"] = str(normalized.get("chunk_freq") or "YS").upper().strip()
    warmup = normalized.get("warmup", "auto")
    if normalized["artifact"] != "final_output_panel":
        raise ValueError("ranked universe_materialization.artifact must be 'final_output_panel' in v1")
    if normalized["chunk_freq"] != "YS":
        raise ValueError("ranked universe_materialization.chunk_freq must be 'YS' in v1")
    if warmup != "auto":
        warmup_int = int(warmup)
        if warmup_int < 0:
            raise ValueError("ranked universe_materialization.warmup must be >= 0")
        normalized["warmup"] = warmup_int
    return normalized


def cache_relevant_source_opts(source_opts: Optional[dict]) -> dict:
    if not source_opts:
        return {}
    relevant = {
        str(key): value
        for key, value in dict(source_opts).items()
        if str(key) not in _VALIDATION_ONLY_SOURCE_OPTS
    }
    return dict(sorted(relevant.items()))


def ranked_cache_root(store_root: str | Path) -> Path:
    return Path(store_root) / "_cache" / RANKED_CACHE_KIND


def ranked_cache_paths(store_root: str | Path, cache_key: str) -> tuple[Path, Path]:
    root = ranked_cache_root(store_root) / cache_key[:2] / cache_key
    return root / "chunk.parquet", root / "manifest.json"
