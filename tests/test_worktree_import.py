"""The checkout loader must replace preloaded submodules as well as the package."""
import subprocess
import sys
from pathlib import Path


def test_checkout_loader_handles_preloaded_package():
    checkout = Path(__file__).resolve().parents[1]
    code = """
import importlib.util
from pathlib import Path
import sys
import photondata.core
import photondata.connectors.eodhd
spec = importlib.util.spec_from_file_location('checkout_conftest', Path(sys.argv[1]) / 'tests/conftest.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import photondata
import photondata.connectors.eodhd
assert Path(photondata.core.__file__).resolve() == Path(sys.argv[1]) / 'core.py'
assert Path(photondata.connectors.eodhd.__file__).resolve() == Path(sys.argv[1]) / 'connectors/eodhd.py'
"""
    result = subprocess.run([sys.executable, "-c", code, str(checkout)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
