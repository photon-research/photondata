"""Host-wide Binance ban file shared by local clients.

Binance bans an IP, so every process on the host reads and writes one file:
The file holds one UTC ISO timestamp. Writers keep the later time under
the shared live_api_budget.lock flock.
"""
import fcntl
import os
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

BAN_MARGIN = timedelta(seconds=10)  # same as PhotonTest
UNKNOWN_BAN = timedelta(hours=1)


def ban_file() -> Path:
    # A dedicated ban directory lets clients with different caches share this file.
    root = (os.environ.get("FLEXBT4_BINANCE_BAN_ROOT") or os.environ.get("FLEXBT4_CACHE_ROOT")
            or Path.home() / ".local/share/flexbt4/cache")
    return Path(root) / "binance_rate_limited_until.txt"


def _recorded(path):
    try:
        value = datetime.fromisoformat(path.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def banned_until(now=None):
    value = _recorded(ban_file())
    return value if value and (now or datetime.now(timezone.utc)) < value + BAN_MARGIN else None


def record_ban(until):
    path = ban_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / "live_api_budget.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recorded = _recorded(path)
        if recorded is not None and recorded >= until:
            return
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(until.astimezone(timezone.utc).isoformat() + "\n")
        os.replace(temporary, path)


def ban_expiry(exc, headers, now=None):
    """Latest of "banned until <ms>" in the error body and Retry-After; else one hour."""
    now = now or datetime.now(timezone.utc)
    candidates = []
    match = re.search(r"banned until (\d{13})", str(exc))
    if match:
        candidates.append(datetime.fromtimestamp(int(match[1]) / 1000, timezone.utc))
    retry = next((v for k, v in dict(headers or {}).items() if str(k).lower() == "retry-after"), None)
    if retry is not None:
        try:
            candidates.append(now + timedelta(seconds=max(0.0, float(retry))))
        except ValueError:
            try:
                parsed = parsedate_to_datetime(str(retry))
                candidates.append(parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed)
            except (TypeError, ValueError):
                pass
    return max(candidates) if candidates else now + UNKNOWN_BAN
