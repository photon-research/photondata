import pytest

from photondata.source_spec import resolve_source_spec


def test_legacy_eodhd_source_is_unchanged():
    spec = resolve_source_spec("eodhd")
    assert spec.provider == "eodhd"
    assert spec.store_source == "eodhd"
    assert spec.connector_options == {}
    assert spec.is_legacy_eodhd
    assert not spec.is_namespaced_eodhd


@pytest.mark.parametrize(
    "source, store_source, exchange, non_us",
    [
        ("eodhd/to", "eodhd/to", "TO", True),
        ("EODHD/AU", "eodhd/au", "AU", True),
        ("eodhd/v", "eodhd/v", "V", True),
        ("eodhd/us", "eodhd/us", "US", False),
    ],
)
def test_namespaced_eodhd_source_resolves_exchange(source, store_source, exchange, non_us):
    spec = resolve_source_spec(source)
    assert spec.provider == "eodhd"
    assert spec.store_source == store_source
    assert spec.connector_options == {"exchange": exchange}
    assert spec.exchange == exchange
    assert spec.is_namespaced_eodhd
    assert spec.is_non_us is non_us


def test_non_eodhd_source_is_unchanged():
    spec = resolve_source_spec("polygon")
    assert spec.provider == "polygon"
    assert spec.store_source == "polygon"
    assert spec.connector_options == {}


@pytest.mark.parametrize("source", ["", "eodhd/", "eodhd/to/foo", "eodhd/.", "eodhd/..", "eodhd/to.us"])
def test_invalid_eodhd_namespaces_raise(source):
    with pytest.raises(ValueError):
        resolve_source_spec(source)


@pytest.mark.parametrize("source, store, exchange", [
    ("ibkr", "ibkr", None),
    ("IBKR/TSE", "ibkr/tse", "TSE"),
    ("ibkr/fx", "ibkr/fx", "FX"),
])
def test_ibkr_source_resolves_exchange(source, store, exchange):
    spec = resolve_source_spec(source)
    assert spec.provider == "ibkr"
    assert spec.store_source == store
    assert spec.exchange == exchange
    assert spec.connector_options == ({"exchange": exchange} if exchange else {})
    assert spec.is_non_us is (exchange is not None)


@pytest.mark.parametrize("source", ["ibkr/us", "ibkr/shortstock", "ibkr/", "ibkr/a/b", "ibkr/fee_rate"])
def test_invalid_ibkr_namespaces_raise(source):
    with pytest.raises(ValueError, match="Invalid IBKR exchange namespace"):
        resolve_source_spec(source)
