"""Explicit remote archive tooling for FlexData stores.

This module is intentionally not imported by :mod:`photondata.__init__` or any
normal read/sync path.  It owns selective snapshot, push, verification, restore,
and verified local eviction operations behind the ``photondata archive`` CLI.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import pyarrow.parquet as pq

from photondata.config import load_local_config
from photondata.storage import ParquetStore
from photondata.utils import symbol_from_path


ARCHIVE_SCHEMA_VERSION = 1
DEFAULT_REMOTE_ROOT = "flexdata/v1"
_SAFE_PART = re.compile(r"^[A-Za-z0-9_.-]+$")
_EXCLUDED_DIRS = {".stfolder", ".stversions", ".archive", ".archive-work"}
_EXCLUDED_SUFFIXES = {".lock", ".tmp", ".part"}


def _package_archive_credential_path() -> Path:
    """Return the gitignored, package-local archive credential path."""
    return Path(__file__).with_name("archive-service-account.local.json")


class ArchiveError(RuntimeError):
    """Base exception for archive operations."""


class ArchiveConfigurationError(ArchiveError):
    """Archive configuration or dependency is unavailable."""


class ArchiveVerificationError(ArchiveError):
    """Local or remote content failed verification."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative(path: str | Path) -> Path:
    value = Path(path)
    if value.is_absolute() or any(part in {"", ".", ".."} for part in value.parts):
        raise ValueError(f"unsafe relative path: {path!r}")
    return value


def _validate_source(source: str) -> str:
    value = str(source).strip().strip("/")
    parts = value.split("/")
    if not value or any(
        part in {"", ".", ".."} or not _SAFE_PART.fullmatch(part)
        for part in parts
    ):
        raise ValueError(f"invalid archive source: {source!r}")
    return value


def _validate_timeframe(timeframe: str) -> str:
    value = str(timeframe).strip()
    if not value or not _SAFE_PART.fullmatch(value):
        raise ValueError(f"invalid archive timeframe: {timeframe!r}")
    return value


@dataclass(frozen=True)
class ArchiveSelection:
    kind: str
    source: Optional[str] = None
    timeframe: Optional[str] = None
    adjusted: Optional[bool] = None
    symbols: Optional[tuple[str, ...]] = None
    name: Optional[str] = field(default=None, compare=False)

    @classmethod
    def bars(
        cls,
        *,
        source: str,
        timeframe: str,
        adjusted: bool,
        symbols: Optional[Iterable[str]] = None,
        name: Optional[str] = None,
    ) -> "ArchiveSelection":
        normalized_source = _validate_source(source)
        if "futures" in normalized_source.split("/"):
            raise ValueError(
                "partial futures archives are not supported; archive the full store "
                "until a contract/reference-data bundle is defined"
            )
        normalized_symbols = None
        if symbols is not None:
            normalized_symbols = tuple(
                sorted({str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()})
            )
        return cls(
            kind="bars",
            source=normalized_source,
            timeframe=_validate_timeframe(timeframe),
            adjusted=bool(adjusted),
            symbols=normalized_symbols,
            name=name,
        )

    @classmethod
    def all(cls) -> "ArchiveSelection":
        return cls(kind="all", name="all")

    def with_symbols(self, symbols: Optional[Iterable[str]]) -> "ArchiveSelection":
        if self.kind != "bars":
            if symbols:
                raise ValueError("--symbols is supported for bars datasets only")
            return self
        return ArchiveSelection.bars(
            source=self.source or "",
            timeframe=self.timeframe or "",
            adjusted=bool(self.adjusted),
            symbols=symbols,
            name=self.name,
        )

    @property
    def fingerprint(self) -> str:
        payload = {
            "kind": self.kind,
            "source": self.source,
            "timeframe": self.timeframe,
            "adjusted": self.adjusted,
            "symbols": list(self.symbols) if self.symbols is not None else None,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source": self.source,
            "timeframe": self.timeframe,
            "adjusted": self.adjusted,
            "symbols": list(self.symbols) if self.symbols is not None else None,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ArchiveSelection":
        if value.get("kind") == "all":
            return cls.all()
        if value.get("kind") != "bars":
            raise ValueError(f"unknown archive selection kind: {value.get('kind')!r}")
        return cls.bars(
            source=value["source"],
            timeframe=value["timeframe"],
            adjusted=bool(value["adjusted"]),
            symbols=value.get("symbols"),
            name=value.get("name"),
        )


BUILTIN_DATASETS: dict[str, ArchiveSelection] = {
    "all": ArchiveSelection.all(),
    "databento-equities-1m": ArchiveSelection.bars(
        source="databento/equities",
        timeframe="1m",
        adjusted=False,
        name="databento-equities-1m",
    ),
}


def resolve_selection(
    dataset: Optional[str] = None,
    *,
    source: Optional[str] = None,
    timeframe: Optional[str] = None,
    adjusted: Optional[bool] = None,
    symbols: Optional[Iterable[str]] = None,
) -> ArchiveSelection:
    if dataset:
        if any(value is not None for value in (source, timeframe, adjusted)):
            raise ValueError("provide either a dataset name or an explicit selection, not both")
        if dataset not in BUILTIN_DATASETS:
            raise ValueError(
                f"unknown archive dataset {dataset!r}; choose from {sorted(BUILTIN_DATASETS)}"
            )
        return BUILTIN_DATASETS[dataset].with_symbols(symbols)
    if source is None or timeframe is None or adjusted is None:
        raise ValueError(
            "explicit selection requires --source, --timeframe, and --raw/--adjusted"
        )
    return ArchiveSelection.bars(
        source=source,
        timeframe=timeframe,
        adjusted=adjusted,
        symbols=symbols,
    )


@dataclass
class ArchiveConfig:
    remote_root: Optional[str] = None
    work_root: Optional[Path] = None
    transfers: int = 8
    checkers: int = 16
    rclone_executable: Optional[str] = None
    bucket: Optional[str] = None
    service_account: Optional[dict[str, Any]] = None

    @classmethod
    def defaults(
        cls,
        data_root: Path,
        *,
        remote_root: Optional[str] = None,
        work_root: Optional[Path] = None,
    ) -> "ArchiveConfig":
        local = load_local_config()
        archive_cfg = local.get("gcs_archive", {}) if isinstance(local, dict) else {}
        service_account = archive_cfg.get("service_account")
        if not isinstance(service_account, dict):
            credential_path = _package_archive_credential_path()
            if credential_path.is_file():
                try:
                    loaded_credential = json.loads(credential_path.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    raise ArchiveConfigurationError(
                        f"cannot read package-local archive credential: {credential_path}"
                    ) from exc
                if not isinstance(loaded_credential, dict):
                    raise ArchiveConfigurationError(
                        f"package-local archive credential is not a JSON object: {credential_path}"
                    )
                service_account = loaded_credential
        bucket = archive_cfg.get("bucket")
        if not bucket and isinstance(service_account, dict) and service_account.get("project_id"):
            # Without a configured bucket, use the archive bucket named after the credential's project.
            bucket = f"flexdata-archive-{service_account['project_id']}"
        resolved_remote = (
            remote_root
            or os.environ.get("FLEXDATA_ARCHIVE_REMOTE")
            or archive_cfg.get("remote_root")
        )
        configured_work_root = (
            work_root
            or os.environ.get("FLEXDATA_ARCHIVE_WORK_ROOT")
            or archive_cfg.get("work_root")
        )
        if configured_work_root:
            resolved_work_root = Path(configured_work_root)
        elif os.access(data_root.parent, os.W_OK):
            resolved_work_root = data_root.parent / ".flexdata-archive-work"
        else:
            resolved_work_root = Path(tempfile.gettempdir()) / "flexdata-archive-work"
        return cls(
            remote_root=str(resolved_remote) if resolved_remote else None,
            work_root=resolved_work_root,
            transfers=int(archive_cfg.get("transfers", 8)),
            checkers=int(archive_cfg.get("checkers", 16)),
            rclone_executable=archive_cfg.get("rclone_executable"),
            bucket=str(bucket) if bucket else None,
            service_account=service_account if isinstance(service_account, dict) else None,
        )


@dataclass(frozen=True)
class ManifestFile:
    logical_path: str
    size: int
    mtime_ns: int
    hash_type: str
    hash: str
    remote_path: str
    symbol: Optional[str] = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ManifestFile":
        return cls(**value)


@dataclass
class ArchiveManifest:
    archive_id: str
    created_at: str
    selection: ArchiveSelection
    files: list[ManifestFile]
    state_entries: dict[str, Any] = field(default_factory=dict)
    source_meta: dict[str, Any] = field(default_factory=dict)
    schema_version: int = ARCHIVE_SCHEMA_VERSION
    verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "archive_id": self.archive_id,
            "created_at": self.created_at,
            "selection": self.selection.to_dict(),
            "files": [asdict(item) for item in self.files],
            "state_entries": self.state_entries,
            "source_meta": self.source_meta,
            "verification": self.verification,
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(), indent=2, sort_keys=True, separators=(",", ": ")
        ) + "\n"

    @classmethod
    def from_json(cls, raw: str) -> "ArchiveManifest":
        value = json.loads(raw)
        if value.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
            raise ArchiveVerificationError(
                f"unsupported archive manifest schema: {value.get('schema_version')!r}"
            )
        selection = ArchiveSelection.from_dict(value["selection"])
        files = [ManifestFile.from_dict(item) for item in value.get("files", [])]
        seen: set[str] = set()
        for item in files:
            logical = str(_safe_relative(item.logical_path))
            if logical in seen:
                raise ArchiveVerificationError(f"duplicate manifest path: {logical}")
            seen.add(logical)
            expected_remote = f"objects/sha256/{item.hash[:2]}/{item.hash}"
            if item.hash_type != "sha256" or item.remote_path != expected_remote:
                raise ArchiveVerificationError(
                    f"invalid content address for {item.logical_path}"
                )
        return cls(
            schema_version=value["schema_version"],
            archive_id=value["archive_id"],
            created_at=value["created_at"],
            selection=selection,
            files=files,
            state_entries=value.get("state_entries") or {},
            source_meta=value.get("source_meta") or {},
            verification=value.get("verification") or {},
        )


@dataclass
class ArchiveSnapshot:
    root: Path
    objects_root: Path
    manifest: ArchiveManifest

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


@dataclass
class ArchiveResult:
    files: int
    bytes: int
    manifest: ArchiveManifest


@dataclass
class ArchiveStatus:
    dataset: str
    local_files: int
    local_bytes: int
    remote_manifest: Optional[str]
    remote_verified: bool


class RcloneAdapter:
    def __init__(self, config: ArchiveConfig):
        self.config = config
        self.executable = (
            config.rclone_executable
            or shutil.which("rclone")
            or str(Path.home() / ".local" / "bin" / "rclone")
        )
        if not Path(self.executable).exists():
            raise ArchiveConfigurationError(
                "rclone is required for archive commands; install it or configure "
                "gcs_archive.rclone_executable"
            )
        self._runtime_dir: Optional[Path] = None
        self._config_args: list[str] = []
        if config.remote_root:
            self.remote_root = str(config.remote_root).rstrip("/")
        else:
            self.remote_root = self._configure_gcs()
        atexit.register(self.close)

    def _configure_gcs(self) -> str:
        if not self.config.service_account:
            raise ArchiveConfigurationError(
                "GCS archive credential is missing. Place "
                "archive-service-account.local.json beside flexdata/archive.py."
            )
        work_root = Path(self.config.work_root or tempfile.gettempdir())
        work_root.mkdir(parents=True, exist_ok=True)
        runtime = Path(tempfile.mkdtemp(prefix="runtime-", dir=work_root))
        os.chmod(runtime, 0o700)
        service_path = runtime / "service-account.json"
        service_path.write_text(
            json.dumps(self.config.service_account, sort_keys=True) + "\n"
        )
        os.chmod(service_path, 0o600)
        config_path = runtime / "rclone.conf"
        config_path.write_text(
            "[flexdata_gcs]\n"
            "type = google cloud storage\n"
            f"service_account_file = {service_path}\n"
            "bucket_policy_only = true\n"
        )
        os.chmod(config_path, 0o600)
        self._runtime_dir = runtime
        self._config_args = ["--config", str(config_path)]
        if not self.config.bucket:
            raise ArchiveConfigurationError(
                "no archive bucket: set gcs_archive.bucket in the local config"
            )
        return f"flexdata_gcs:{self.config.bucket}/{DEFAULT_REMOTE_ROOT}"

    def close(self) -> None:
        if self._runtime_dir is not None:
            shutil.rmtree(self._runtime_dir, ignore_errors=True)
            self._runtime_dir = None

    def _remote(self, relative: str = "") -> str:
        return self.remote_root if not relative else f"{self.remote_root}/{relative.lstrip('/')}"

    def _run(
        self,
        args: list[str],
        *,
        check: bool = True,
        timeout: Optional[int] = None,
    ) -> subprocess.CompletedProcess[str]:
        command = [self.executable, *self._config_args, *args]
        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown rclone failure").strip()
            raise ArchiveError(f"rclone command failed ({result.returncode}): {detail[-2000:]}")
        return result

    def copy_tree(self, local: Path, remote_relative: str) -> None:
        self._run(
            [
                "copy",
                str(local),
                self._remote(remote_relative),
                "--immutable",
                "--checksum",
                "--transfers",
                str(self.config.transfers),
                "--checkers",
                str(self.config.checkers),
            ]
        )

    def copy_file(self, local: Path, remote_relative: str) -> None:
        self._run(
            ["copyto", str(local), self._remote(remote_relative), "--immutable"]
        )

    def check_tree(self, local: Path, remote_relative: str) -> None:
        try:
            self._run(
                [
                    "check",
                    str(local),
                    self._remote(remote_relative),
                    "--one-way",
                    "--checksum",
                    "--checkers",
                    str(self.config.checkers),
                ]
            )
        except ArchiveError as exc:
            raise ArchiveVerificationError(f"remote verification failed: {exc}") from exc

    def list_files(self, remote_relative: str) -> list[str]:
        result = self._run(
            ["lsf", self._remote(remote_relative), "--files-only", "--format", "p"],
            check=False,
        )
        if result.returncode != 0:
            return []
        return sorted(line.strip() for line in result.stdout.splitlines() if line.strip())

    def read_text(self, remote_relative: str) -> str:
        result = self._run(["cat", self._remote(remote_relative)])
        return result.stdout

    def copy_selected(self, remote_paths: list[str], local_root: Path) -> None:
        local_root.mkdir(parents=True, exist_ok=True)
        file_list = local_root.parent / f"files-{uuid.uuid4().hex}.txt"
        file_list.write_text("\n".join(remote_paths) + "\n")
        try:
            self._run(
                [
                    "copy",
                    self._remote(),
                    str(local_root),
                    "--files-from",
                    str(file_list),
                    "--no-traverse",
                    "--transfers",
                    str(self.config.transfers),
                    "--checkers",
                    str(self.config.checkers),
                ]
            )
        finally:
            file_list.unlink(missing_ok=True)


class ArchiveManager:
    def __init__(
        self,
        data_root: str | Path,
        config: Optional[ArchiveConfig] = None,
        *,
        adapter: Optional[RcloneAdapter] = None,
    ):
        self.data_root = Path(data_root).expanduser().resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.config = config or ArchiveConfig.defaults(self.data_root)
        if self.config.work_root is None:
            self.config.work_root = self.data_root.parent / ".flexdata-archive-work"
        self.config.work_root = Path(self.config.work_root).expanduser().resolve()
        self.config.work_root.mkdir(parents=True, exist_ok=True)
        self.store = ParquetStore(self.data_root)
        self.adapter = adapter or RcloneAdapter(self.config)

    def close(self) -> None:
        self.adapter.close()

    @property
    def journal_root(self) -> Path:
        root = Path(self.config.work_root) / "journals"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _write_journal(self, operation_id: str, payload: dict[str, Any]) -> Path:
        path = self.journal_root / f"{operation_id}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary, path)
        return path

    def unfinished_journals(self) -> list[Path]:
        unfinished: list[Path] = []
        for path in sorted(self.journal_root.glob("*.json")):
            try:
                status = json.loads(path.read_text()).get("status")
            except Exception:
                unfinished.append(path)
                continue
            if status not in {"completed", "rolled_back"}:
                unfinished.append(path)
        return unfinished

    def recover_eviction(self, operation_id: str) -> None:
        if not _SAFE_PART.fullmatch(operation_id):
            raise ValueError(f"invalid operation id: {operation_id!r}")
        path = self.journal_root / f"{operation_id}.json"
        if not path.exists():
            raise ArchiveVerificationError(f"eviction journal not found: {operation_id}")
        journal = json.loads(path.read_text())
        if journal.get("kind") != "evict":
            raise ArchiveVerificationError("journal is not an eviction operation")
        if journal.get("status") in {"completed", "rolled_back"}:
            return
        selection = ArchiveSelection.from_dict(journal["selection"])
        archive_id = str(journal["archive_id"])
        manifest = ArchiveManifest.from_json(
            self.adapter.read_text(self._manifest_key(selection, archive_id))
        )
        stage = Path(journal["stage"]).expanduser().resolve()
        work_root = Path(self.config.work_root).resolve()
        if not stage.is_relative_to(work_root):
            raise ArchiveVerificationError("journal staging path escapes archive work root")
        moved_paths = {str(_safe_relative(value)) for value in journal.get("moved", [])}
        manifest_by_path = {item.logical_path: item for item in manifest.files}
        restored_items: list[ManifestFile] = []
        for logical in sorted(moved_paths):
            staged = stage / _safe_relative(logical)
            destination = self.data_root / _safe_relative(logical)
            if not staged.exists():
                if destination.exists():
                    item = manifest_by_path.get(logical)
                    if item and _sha256_file(destination) == item.hash:
                        restored_items.append(item)
                        continue
                raise ArchiveVerificationError(
                    f"journal recovery file is missing: {logical}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and _sha256_file(destination) != _sha256_file(staged):
                raise ArchiveVerificationError(
                    f"journal recovery would overwrite a different file: {logical}"
                )
            if not destination.exists():
                os.replace(staged, destination)
            item = manifest_by_path.get(logical)
            if item:
                restored_items.append(item)
        state_before = journal.get("state_before")
        if isinstance(state_before, dict):
            self._restore_state_entries(selection, state_before)
        else:
            self._merge_state(manifest, restored_items)
        shutil.rmtree(stage, ignore_errors=True)
        journal["status"] = "rolled_back"
        journal["updated_at"] = _utc_now()
        self._write_journal(operation_id, journal)

    def _selection_paths(self, selection: ArchiveSelection) -> list[Path]:
        if selection.kind == "bars":
            adjustment = "adjusted" if selection.adjusted else "raw"
            directory = (
                self.data_root
                / str(selection.source)
                / "bars"
                / str(selection.timeframe)
                / adjustment
            )
            if not directory.exists():
                return []
            paths = sorted(directory.glob("*.parquet"))
            if selection.symbols is not None:
                wanted = set(selection.symbols)
                paths = [path for path in paths if symbol_from_path(path) in wanted]
            return paths
        if selection.kind == "all":
            paths: list[Path] = []
            for path in self.data_root.rglob("*"):
                if not path.is_file() or path.is_symlink():
                    continue
                relative = path.relative_to(self.data_root)
                if any(part in _EXCLUDED_DIRS for part in relative.parts):
                    continue
                if path.suffix in _EXCLUDED_SUFFIXES:
                    continue
                paths.append(path)
            return sorted(paths)
        raise ValueError(f"unsupported archive selection kind: {selection.kind!r}")

    @staticmethod
    def _parquet_bounds(path: Path) -> tuple[str, str]:
        minimum = maximum = None
        metadata = pq.read_metadata(path)
        for row_group_index in range(metadata.num_row_groups):
            row_group = metadata.row_group(row_group_index)
            for column_index in range(row_group.num_columns):
                column = row_group.column(column_index)
                if column.path_in_schema != "time" or not column.statistics:
                    continue
                value_min = column.statistics.min
                value_max = column.statistics.max
                minimum = value_min if minimum is None or value_min < minimum else minimum
                maximum = value_max if maximum is None or value_max > maximum else maximum
        return (
            str(minimum) if minimum is not None else "",
            str(maximum) if maximum is not None else "",
        )

    def build_snapshot(self, selection: ArchiveSelection) -> ArchiveSnapshot:
        paths = self._selection_paths(selection)
        if not paths:
            raise ArchiveVerificationError(
                f"archive selection has no local files: {selection.name or selection.fingerprint}"
            )
        archive_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{uuid.uuid4().hex[:12]}"
        snapshot_root = Path(
            tempfile.mkdtemp(prefix=f"snapshot-{archive_id}-", dir=self.config.work_root)
        )
        objects_root = snapshot_root / "objects"
        manifest_files: list[ManifestFile] = []
        state_entries: dict[str, Any] = {}
        source_meta: dict[str, Any] = {}
        state = (
            self.store.read_state(str(selection.source))
            if selection.kind == "bars"
            else {}
        )
        if selection.kind == "bars":
            source_meta = self.store.read_meta(str(selection.source))
        try:
            for path in paths:
                resolved = path.resolve()
                if not resolved.is_relative_to(self.data_root):
                    raise ArchiveVerificationError(f"archive path escapes data root: {path}")
                logical = str(resolved.relative_to(self.data_root))
                temporary = snapshot_root / "incoming" / uuid.uuid4().hex
                temporary.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(resolved, temporary)
                except OSError:
                    shutil.copy2(resolved, temporary)
                digest = _sha256_file(temporary)
                object_relative = Path("sha256") / digest[:2] / digest
                object_path = objects_root / object_relative
                object_path.parent.mkdir(parents=True, exist_ok=True)
                if object_path.exists():
                    temporary.unlink()
                else:
                    os.replace(temporary, object_path)
                stat = object_path.stat()
                symbol = symbol_from_path(path) if selection.kind == "bars" else None
                manifest_files.append(
                    ManifestFile(
                        logical_path=logical,
                        size=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        hash_type="sha256",
                        hash=digest,
                        remote_path=f"objects/{object_relative.as_posix()}",
                        symbol=symbol,
                    )
                )
                if selection.kind == "bars" and symbol is not None:
                    adj_key = "adjusted" if selection.adjusted else "raw"
                    existing = (
                        state.get(symbol, {})
                        .get(str(selection.timeframe), {})
                        .get(adj_key, {})
                    )
                    start, end = self._parquet_bounds(object_path)
                    entry = {
                        "last_updated": existing.get(
                            "last_updated",
                            str(datetime.fromtimestamp(stat.st_mtime, timezone.utc).date()),
                        ),
                        "start": start,
                        "end": end,
                    }
                    if existing.get("download_start"):
                        entry["download_start"] = existing["download_start"]
                    state_entries.setdefault(symbol, {}).setdefault(
                        str(selection.timeframe), {}
                    )[adj_key] = entry
            manifest = ArchiveManifest(
                archive_id=archive_id,
                created_at=_utc_now(),
                selection=selection,
                files=sorted(manifest_files, key=lambda item: item.logical_path),
                state_entries=state_entries,
                source_meta=source_meta,
            )
            return ArchiveSnapshot(snapshot_root, objects_root, manifest)
        except Exception:
            shutil.rmtree(snapshot_root, ignore_errors=True)
            raise

    @staticmethod
    def _manifest_key(selection: ArchiveSelection, archive_id: str) -> str:
        return f"manifests/{selection.fingerprint}/{archive_id}.json"

    def _latest_manifest(self, selection: ArchiveSelection) -> Optional[ArchiveManifest]:
        prefix = f"manifests/{selection.fingerprint}"
        for name in reversed(self.adapter.list_files(prefix)):
            if not name.endswith(".json"):
                continue
            try:
                manifest = ArchiveManifest.from_json(
                    self.adapter.read_text(f"{prefix}/{name}")
                )
            except Exception:
                continue
            if manifest.selection.fingerprint == selection.fingerprint:
                return manifest
        return None

    @staticmethod
    def _same_manifest_files(
        left: ArchiveManifest, right: ArchiveManifest
    ) -> bool:
        left_map = {
            item.logical_path: (item.hash, item.size) for item in left.files
        }
        right_map = {
            item.logical_path: (item.hash, item.size) for item in right.files
        }
        return left_map == right_map

    def _verify_remote_snapshot(self, snapshot: ArchiveSnapshot) -> None:
        self.adapter.check_tree(snapshot.objects_root, "objects")

    def push(self, selection: ArchiveSelection) -> ArchiveResult:
        snapshot = self.build_snapshot(selection)
        try:
            self.adapter.copy_tree(snapshot.objects_root, "objects")
            self._verify_remote_snapshot(snapshot)
            snapshot.manifest.verification = {
                "adapter": "rclone",
                "completed_at": _utc_now(),
                "status": "verified",
            }
            manifest_path = snapshot.root / "manifest.json"
            manifest_path.write_text(snapshot.manifest.to_json())
            self.adapter.copy_file(
                manifest_path,
                self._manifest_key(selection, snapshot.manifest.archive_id),
            )
            return ArchiveResult(
                files=len(snapshot.manifest.files),
                bytes=sum(item.size for item in snapshot.manifest.files),
                manifest=snapshot.manifest,
            )
        finally:
            snapshot.cleanup()

    def status(self, selection: ArchiveSelection) -> ArchiveStatus:
        paths = self._selection_paths(selection)
        local_bytes = sum(path.stat().st_size for path in paths)
        manifest = self._latest_manifest(selection)
        verified = False
        if manifest is not None and paths:
            snapshot = self.build_snapshot(selection)
            try:
                if self._same_manifest_files(snapshot.manifest, manifest):
                    self._verify_remote_snapshot(snapshot)
                    verified = True
            except ArchiveVerificationError:
                verified = False
            finally:
                snapshot.cleanup()
        return ArchiveStatus(
            dataset=selection.name or selection.fingerprint,
            local_files=len(paths),
            local_bytes=local_bytes,
            remote_manifest=manifest.archive_id if manifest else None,
            remote_verified=verified,
        )

    def _preflight_meta(self, manifest: ArchiveManifest) -> None:
        selection = manifest.selection
        if selection.kind != "bars" or not manifest.source_meta:
            return
        with self.store.file_lock(str(selection.source), self.store._meta_path(str(selection.source))):
            current = self.store.read_meta(str(selection.source))
            old_basis = str(current.get("intraday_time_basis", "") or "").upper()
            new_basis = str(
                manifest.source_meta.get("intraday_time_basis", "") or ""
            ).upper()
            if old_basis and new_basis and old_basis != new_basis:
                raise ArchiveVerificationError(
                    f"intraday metadata conflict: local={old_basis} archive={new_basis}"
                )
            old_schema = int(current.get("schema_version", 0) or 0)
            new_schema = int(manifest.source_meta.get("schema_version", 0) or 0)
            if old_schema > new_schema and new_schema:
                return
            merged = dict(manifest.source_meta)
            merged.update(current)
            if new_schema:
                merged["schema_version"] = max(old_schema, new_schema)
            self.store.write_meta(str(selection.source), merged)

    def _merge_state(
        self, manifest: ArchiveManifest, installed: list[ManifestFile]
    ) -> None:
        selection = manifest.selection
        if selection.kind != "bars":
            return
        installed_symbols = {item.symbol for item in installed if item.symbol}
        timeframe = str(selection.timeframe)
        adj_key = "adjusted" if selection.adjusted else "raw"

        def _mutate(state: dict) -> None:
            for symbol in sorted(installed_symbols):
                entry = (
                    manifest.state_entries.get(symbol, {})
                    .get(timeframe, {})
                    .get(adj_key)
                )
                if entry:
                    state.setdefault(symbol, {}).setdefault(timeframe, {})[
                        adj_key
                    ] = dict(entry)

        self.store.mutate_state(str(selection.source), _mutate)

    def _restore_state_entries(
        self, selection: ArchiveSelection, entries: dict[str, Any]
    ) -> None:
        if selection.kind != "bars":
            return
        timeframe = str(selection.timeframe)
        adj_key = "adjusted" if selection.adjusted else "raw"

        def _mutate(state: dict) -> None:
            for symbol, entry in entries.items():
                if isinstance(entry, dict):
                    state.setdefault(symbol, {}).setdefault(timeframe, {})[
                        adj_key
                    ] = dict(entry)

        self.store.mutate_state(str(selection.source), _mutate)

    def restore(
        self,
        selection: ArchiveSelection,
        *,
        replace: bool = False,
        archive_id: Optional[str] = None,
    ) -> ArchiveResult:
        manifest = self._latest_manifest(selection)
        if manifest is None and selection.symbols is not None:
            # A symbol subset of a full-dataset archive; the filter below keeps the subset.
            manifest = self._latest_manifest(selection.with_symbols(None))
        if manifest is None:
            raise ArchiveVerificationError("no verified remote manifest found")
        if archive_id and manifest.archive_id != archive_id:
            # The exact selection's manifest first, then the full-dataset one for a symbol subset.
            try:
                text = self.adapter.read_text(self._manifest_key(selection, archive_id))
            except ArchiveError:
                if selection.symbols is None:
                    raise
                text = self.adapter.read_text(self._manifest_key(selection.with_symbols(None), archive_id))
            manifest = ArchiveManifest.from_json(text)
        selected_files = manifest.files
        if selection.symbols is not None:
            wanted = set(selection.symbols)
            selected_files = [item for item in selected_files if item.symbol in wanted]
        if not selected_files:
            raise ArchiveVerificationError("restore selection has no manifest files")
        restore_root = Path(
            tempfile.mkdtemp(prefix="restore-", dir=self.config.work_root)
        )
        downloaded_root = restore_root / "downloaded"
        try:
            self.adapter.copy_selected(
                sorted({item.remote_path for item in selected_files}),
                downloaded_root,
            )
            for item in selected_files:
                source = downloaded_root / _safe_relative(item.remote_path)
                if not source.exists() or source.stat().st_size != item.size:
                    raise ArchiveVerificationError(
                        f"restore verification failed for {item.logical_path}"
                    )
                if _sha256_file(source) != item.hash:
                    raise ArchiveVerificationError(
                        f"restore hash verification failed for {item.logical_path}"
                    )
                destination = self.data_root / _safe_relative(item.logical_path)
                if destination.exists():
                    if _sha256_file(destination) == item.hash:
                        continue
                    if not replace:
                        raise ArchiveVerificationError(
                            f"different local file exists: {item.logical_path}"
                        )
            self._preflight_meta(manifest)
            installed: list[ManifestFile] = []
            for item in selected_files:
                source = downloaded_root / _safe_relative(item.remote_path)
                destination = self.data_root / _safe_relative(item.logical_path)
                if destination.exists() and _sha256_file(destination) == item.hash:
                    installed.append(item)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(
                    destination.name + f".archive-{uuid.uuid4().hex}.tmp"
                )
                shutil.copy2(source, temporary)
                os.replace(temporary, destination)
                installed.append(item)
            self._merge_state(manifest, installed)
            return ArchiveResult(
                files=len(installed),
                bytes=sum(item.size for item in installed),
                manifest=manifest,
            )
        finally:
            shutil.rmtree(restore_root, ignore_errors=True)

    def _prune_state(self, selection: ArchiveSelection, symbols: set[str]) -> None:
        if selection.kind != "bars":
            return
        timeframe = str(selection.timeframe)
        adj_key = "adjusted" if selection.adjusted else "raw"

        def _mutate(state: dict) -> None:
            for symbol in symbols:
                if symbol not in state:
                    continue
                tf_state = state[symbol].get(timeframe, {})
                tf_state.pop(adj_key, None)
                if not tf_state:
                    state[symbol].pop(timeframe, None)
                if not state[symbol]:
                    state.pop(symbol, None)

        self.store.mutate_state(str(selection.source), _mutate)

    def evict(
        self, selection: ArchiveSelection, *, confirm: bool = False
    ) -> ArchiveResult:
        if not confirm:
            raise ArchiveVerificationError("eviction requires confirm=True")
        if selection.kind != "bars":
            raise ArchiveVerificationError(
                "full-store eviction is not supported; choose a bars dataset"
            )
        unfinished = self.unfinished_journals()
        if unfinished:
            operation_ids = ", ".join(path.stem for path in unfinished)
            raise ArchiveVerificationError(
                "unfinished archive operation blocks eviction; "
                f"recover it first: {operation_ids}"
            )
        snapshot = self.build_snapshot(selection)
        manifest = self._latest_manifest(selection)
        if manifest is None or not self._same_manifest_files(snapshot.manifest, manifest):
            snapshot.cleanup()
            raise ArchiveVerificationError(
                "remote verification cannot cover the current local selection"
            )
        stage = Path(
            tempfile.mkdtemp(prefix="evict-", dir=self.config.work_root)
        )
        operation_id = f"evict-{uuid.uuid4().hex}"
        current_state = self.store.read_state(str(selection.source))
        timeframe = str(selection.timeframe)
        adj_key = "adjusted" if selection.adjusted else "raw"
        selected_symbols = {
            item.symbol for item in manifest.files if item.symbol is not None
        }
        state_before = {
            symbol: dict(entry)
            for symbol in selected_symbols
            if isinstance(
                entry := current_state.get(symbol, {})
                .get(timeframe, {})
                .get(adj_key),
                dict,
            )
        }
        journal = {
            "schema_version": 1,
            "operation_id": operation_id,
            "kind": "evict",
            "status": "prepared",
            "created_at": _utc_now(),
            "archive_id": manifest.archive_id,
            "selection": selection.to_dict(),
            "stage": str(stage),
            "moved": [],
            "state_before": state_before,
        }
        self._write_journal(operation_id, journal)
        moved: list[tuple[Path, Path, ManifestFile]] = []
        state_pruned = False
        try:
            self._verify_remote_snapshot(snapshot)
            for item in manifest.files:
                if selection.symbols is not None and item.symbol not in selection.symbols:
                    continue
                source = self.data_root / _safe_relative(item.logical_path)
                if not source.exists():
                    continue
                destination = stage / _safe_relative(item.logical_path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, destination)
                moved.append((source, destination, item))
                journal["moved"].append(item.logical_path)
            journal["status"] = "files_staged"
            self._write_journal(operation_id, journal)
            self._prune_state(
                selection, {item.symbol for _, _, item in moved if item.symbol}
            )
            state_pruned = True
            journal["status"] = "state_pruned"
            self._write_journal(operation_id, journal)
            result = ArchiveResult(
                files=len(moved),
                bytes=sum(item.size for _, _, item in moved),
                manifest=manifest,
            )
            shutil.rmtree(stage)
            journal["status"] = "completed"
            journal["completed_at"] = _utc_now()
            self._write_journal(operation_id, journal)
            return result
        except Exception:
            rollback_complete = True
            for source, staged, _ in reversed(moved):
                if staged.exists() and not source.exists():
                    source.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.replace(staged, source)
                    except OSError:
                        rollback_complete = False
            if state_pruned:
                try:
                    self._restore_state_entries(
                        selection, journal.get("state_before", {})
                    )
                except Exception:
                    rollback_complete = False
            journal["status"] = "rolled_back" if rollback_complete else "recovery_required"
            journal["updated_at"] = _utc_now()
            self._write_journal(operation_id, journal)
            raise
        finally:
            snapshot.cleanup()
            if journal["status"] in {"completed", "rolled_back"}:
                shutil.rmtree(stage, ignore_errors=True)
