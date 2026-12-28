"""Copy one store's provider rename map into another store.

For a store that reads ``<root>/alpaca/symbol_renames.json`` but has no writer of it, while a job keeps the one in
another store current. That job rebuilds its provider entries each time, so a routine day can rekey an
entry (VIAC -> PARA) or drop one (a company that left through a merger). The copy therefore takes the source as it
is when it parses and validates and drops or changes at most MAX_TOUCHED of the target's entries; the dropped and
changed entries are logged in one warning. More (a broken or partial source) refuse and leave the target unchanged. Equal maps
change nothing. The source bytes are installed by temp + rename after reading them back.
"""
import json
import logging
from pathlib import Path

import pandas as pd

from photondata.storage import _validate_rename_map, atomic_replace

log = logging.getLogger(__name__)

MAX_TOUCHED = 5   # a routine day rekeys, drops or changes 0-2 entries


def copy_rename_map(src_root, dst_root, *, source: str = "alpaca") -> dict:
    src = Path(src_root) / source / "symbol_renames.json"
    dst = Path(dst_root) / source / "symbol_renames.json"
    raw = src.read_bytes()
    new = json.loads(raw)
    _validate_rename_map(new)
    for key, segments in new.items():   # what the shared validator leaves open: ticker types, real dates, each interval
        for seg in segments:
            if not isinstance(seg["ticker"], str) or not seg["ticker"]:
                raise ValueError(f"{src}: {key} has a segment without a ticker string; not copied")
            try:
                start, end = (None if seg[k] is None else pd.Timestamp(seg[k]) for k in ("start", "end"))
            except (ValueError, TypeError) as e:
                raise ValueError(f"{src}: {key} segment {seg['ticker']} has a bad date ({e}); not copied") from None
            if any(v is not None and pd.isna(v) for v in (start, end)):   # "" and "NaT" parse to NaT
                raise ValueError(f"{src}: {key} segment {seg['ticker']} has an empty date; not copied")
            if start is not None and end is not None and start > end:
                raise ValueError(f"{src}: {key} segment {seg['ticker']} ends before it starts; not copied")
    old = json.loads(dst.read_text()) if dst.exists() else {}
    dropped = sorted(k for k in old if k not in new)
    changed = sorted(k for k in old if k in new and new[k] != old[k])
    if len(dropped) + len(changed) > MAX_TOUCHED:
        raise ValueError(f"{src} drops {dropped[:10]} and changes {changed[:10]} of {dst}'s entries "
                         f"(limit {MAX_TOUCHED} together); not copied")
    if new == old:
        return {"copied": False, "entries": len(new), "added": [], "dropped": [], "changed": []}
    with atomic_replace(dst) as tmp:
        tmp.write_bytes(raw)
        if json.loads(tmp.read_bytes()) != new:
            raise ValueError(f"staged {dst} did not read back; not copied")
    if dropped or changed:
        log.warning("rename map copied into %s drops %s and changes %s", dst, dropped, changed)
    return {"copied": True, "entries": len(new), "added": sorted(set(new) - set(old)), "dropped": dropped,
            "changed": changed}
