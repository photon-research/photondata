"""Connector registry — maps source names to connector classes."""
from photondata.connectors.base import BaseConnector

_REGISTRY: dict[str, type] = {}
_INSTANCES: dict[str, BaseConnector] = {}


def _freeze_connector_value(value):
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_connector_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_connector_value(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze_connector_value(v) for v in value))
    return value


def _freeze_connector_kwargs(kwargs: dict) -> tuple:
    """Create a deterministic cache fragment for connector constructor kwargs."""
    return tuple(sorted((k, _freeze_connector_value(v)) for k, v in kwargs.items()))


def _connector_cache_key(source: str, kwargs: dict):
    if not kwargs:
        return source
    return source, _freeze_connector_kwargs(kwargs)


def _ensure_registered():
    if _REGISTRY:
        return
    from photondata.connectors.polygon import PolygonConnector
    _REGISTRY["polygon"] = PolygonConnector
    try:
        from photondata.connectors.databento import DatabentoConnector
        _REGISTRY["databento"] = DatabentoConnector
    except ImportError:
        pass
    try:
        from photondata.connectors.eodhd import EodhdConnector
        _REGISTRY["eodhd"] = EodhdConnector
    except ImportError:
        pass
    try:
        from photondata.connectors.alpaca import AlpacaConnector
        _REGISTRY["alpaca"] = AlpacaConnector
    except ImportError:
        pass
    from photondata.connectors.yahoo import YahooConnector
    _REGISTRY["yahoo"] = YahooConnector
    from photondata.connectors.ibkr import IbkrConnector
    _REGISTRY["ibkr"] = IbkrConnector


def register_connector(name: str, cls: type[BaseConnector]) -> None:
    """Register an external connector class (e.g. from a private package)."""
    _ensure_registered()
    _REGISTRY[name] = cls
    _INSTANCES.pop(name, None)  # clear stale singleton if re-registering


def get_connector(source: str = "polygon") -> BaseConnector:
    """Global connector singleton accessor (module-level convenience)."""
    _ensure_registered()
    if source in _INSTANCES:
        return _INSTANCES[source]
    cls = _REGISTRY.get(source)
    if cls is None:
        raise ValueError(f"Unknown data source: {source!r}. Available: {list(_REGISTRY)}")
    instance = cls()
    _INSTANCES[source] = instance
    return instance


def get_connector_with_config(
    source: str = "polygon",
    *,
    cache: dict | None = None,
    **kwargs,
) -> BaseConnector:
    """Connector factory with optional per-instance cache and constructor kwargs."""
    _ensure_registered()
    cls = _REGISTRY.get(source)
    if cls is None:
        raise ValueError(f"Unknown data source: {source!r}. Available: {list(_REGISTRY)}")
    if cache is not None:
        cache_key = _connector_cache_key(source, kwargs)
        if cache_key in cache:
            return cache[cache_key]
        instance = cls(**kwargs)
        cache[cache_key] = instance
        return instance
    if kwargs:
        return cls(**kwargs)
    return get_connector(source)
