"""Load the checkout containing these tests as the ``photondata`` package.

Worktrees have a generated directory name, while the normal checkout is also
available on PYTHONPATH. Importing by name alone can therefore test the wrong
tree. Load this package directly from the worktree before test collection.
"""
import importlib.util
import sys
from pathlib import Path


_checkout = Path(__file__).resolve().parents[1]
for _name in list(sys.modules):
    # Keep pytest's own test modules (this conftest among them) while it imports them.
    if (_name == "photondata" or _name.startswith("photondata.")) and not _name.startswith("photondata.tests"):
        del sys.modules[_name]
_spec = importlib.util.spec_from_file_location(
    "photondata",
    _checkout / "__init__.py",
    submodule_search_locations=[str(_checkout)],
)
if _spec is None or _spec.loader is None:  # pragma: no cover - import machinery
    raise ImportError(f"Cannot load photondata package from {_checkout}")

_package = importlib.util.module_from_spec(_spec)
sys.modules["photondata"] = _package
_spec.loader.exec_module(_package)

assert Path(_package.__file__).resolve() == (_checkout / "__init__.py").resolve()
assert Path(sys.modules["photondata.core"].__file__).resolve().parent == _checkout, (
    "photondata submodules came from another checkout; set PYTHONPATH to this worktree's package parent"
)


import pytest


@pytest.fixture(autouse=True)
def _isolated_binance_ban_file(tmp_path, monkeypatch):
    # The Binance ban file is host-wide; a test must never write the real one.
    monkeypatch.setenv("FLEXBT4_CACHE_ROOT", str(tmp_path / "binance_cache"))


@pytest.fixture(autouse=True)
def _no_binance_exchange_info_call(monkeypatch):
    # Crypto downloads read exchangeInfo for delisting dates; tests never touch the network.
    from photondata.connectors.binance_vision import BinanceVisionConnector
    monkeypatch.setattr(BinanceVisionConnector, "_fetch_um_exchange_info", lambda self: {"symbols": []})
