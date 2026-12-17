"""Local config helpers for flexdata secrets/settings."""
from __future__ import annotations
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
from photondata.utils import log


def _candidate_config_paths() -> list[Path]:
    env_path = os.environ.get("FLEXDATA_CONFIG_FILE")
    paths = []
    if env_path:
        paths.append(Path(env_path).expanduser())
    paths.append(Path(__file__).with_name("credentials.local.json"))
    paths.append(Path.home() / ".config" / "flexdata" / "credentials.local.json")
    return paths


@lru_cache(maxsize=1)
def load_local_config() -> dict[str, Any]:
    for p in _candidate_config_paths():
        if not p.exists():
            continue
        try:
            with open(p) as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
            log.warning("flexdata config must be a JSON object: %s", p)
        except Exception as e:
            log.warning("Could not read flexdata config file %s: %s", p, e)
    return {}


def get_secret(*keys: str, default=None):
    cfg = load_local_config()
    for k in keys:
        if k in cfg and cfg[k] not in (None, ""):
            return cfg[k]
    return default
