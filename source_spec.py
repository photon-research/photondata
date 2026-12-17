"""Source namespace resolution for provider connectors and local stores."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


_EODHD_NAMESPACE_RE = re.compile(r"^[a-z0-9_-]+$")
_IBKR_NAMESPACE_RE = re.compile(r"^[a-z0-9]+$")


@dataclass(frozen=True)
class SourceSpec:
    requested: str
    provider: str
    store_source: str
    connector_options: dict[str, Any] = field(default_factory=dict)
    exchange: str | None = None
    is_namespaced_eodhd: bool = False
    is_legacy_eodhd: bool = False
    is_non_us: bool = False


def resolve_source_spec(source: str) -> SourceSpec:
    """Resolve a user-facing source string into provider and store semantics."""
    requested = str(source).strip()
    if not requested:
        raise ValueError("source must be non-empty")
    normalized = requested.lower()
    if normalized == "eodhd":
        return SourceSpec(
            requested=requested,
            provider="eodhd",
            store_source="eodhd",
            connector_options={},
            is_legacy_eodhd=True,
        )
    if normalized.startswith("eodhd/"):
        parts = normalized.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid EODHD source namespace: {source!r}")
        exchange_lower = parts[1]
        if not exchange_lower or exchange_lower in {".", ".."}:
            raise ValueError(f"Invalid EODHD exchange namespace: {source!r}")
        if not _EODHD_NAMESPACE_RE.fullmatch(exchange_lower):
            raise ValueError(f"Invalid EODHD exchange namespace: {source!r}")
        exchange = exchange_lower.upper()
        return SourceSpec(
            requested=requested,
            provider="eodhd",
            store_source=f"eodhd/{exchange_lower}",
            connector_options={"exchange": exchange},
            exchange=exchange,
            is_namespaced_eodhd=True,
            is_non_us=(exchange != "US"),
        )
    if normalized.startswith("ibkr/"):
        code = normalized.split("/", 1)[1]
        if not _IBKR_NAMESPACE_RE.fullmatch(code) or code in {"us", "shortstock"}:
            raise ValueError(f"Invalid IBKR exchange namespace: {source!r}")
        exchange = code.upper()
        return SourceSpec(
            requested=requested,
            provider="ibkr",
            store_source=normalized,
            connector_options={"exchange": exchange},
            exchange=exchange,
            is_non_us=True,
        )
    return SourceSpec(
        requested=requested,
        provider=normalized,
        store_source=normalized,
        connector_options={},
    )
