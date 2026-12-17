"""The package is named ``photondata``; no code may still load it as ``flexdata``."""
import importlib
import importlib.util
import subprocess
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]
OLD_MODULE_LOOKUP = (
    r"^\s*(import|from) flexdata\b"
    r"|files\(['\"]flexdata['\"]\)"
    r"|find_spec\(['\"]flexdata"
    r"|import_module\(['\"]flexdata"
)


def test_photondata_is_this_checkout():
    spec = importlib.util.find_spec("photondata")
    assert spec is not None and spec.origin is not None
    assert Path(spec.origin).resolve() == (CHECKOUT / "__init__.py").resolve()
    core = importlib.import_module("photondata.core")
    assert Path(core.__file__).resolve().parent == CHECKOUT


def test_no_flexdata_module_name_left():
    # A source export has files and ignore rules but no Git index.
    grep_options = [] if (CHECKOUT / ".git").exists() else ["--no-index", "--exclude-standard"]
    result = subprocess.run(
        ["git", "grep", *grep_options, "-nE", OLD_MODULE_LOOKUP, "--", ".", f":!tests/{Path(__file__).name}"],
        cwd=CHECKOUT,
        capture_output=True,
        text=True,
    )
    assert result.returncode in (0, 1), result.stderr
    assert result.stdout == ""
