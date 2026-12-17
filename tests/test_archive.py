from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

import photondata.archive as archive_module
from photondata.archive import (
    ArchiveConfig,
    ArchiveManager,
    ArchiveSelection,
    ArchiveVerificationError,
    resolve_selection,
)
from photondata.storage import ParquetStore


#: The archive moves files with the rclone program (these tests run it against a local folder), so they
#: need it; the code also looks in ~/.local/bin.
requires_rclone = pytest.mark.skipif(
    shutil.which("rclone") is None and not (Path.home() / ".local" / "bin" / "rclone").exists(),
    reason="needs the rclone program (https://rclone.org/install/)",
)


def _bars(symbol: str, start: str = "2024-01-02") -> pd.DataFrame:
    dates = pd.date_range(start, periods=3, freq="min")
    return pd.DataFrame(
        {
            "time": dates,
            "symbol": symbol,
            "open": [10.0, 10.1, 10.2],
            "high": [10.2, 10.3, 10.4],
            "low": [9.9, 10.0, 10.1],
            "close": [10.1, 10.2, 10.3],
            "volume": [100.0, 110.0, 120.0],
        }
    )


@pytest.fixture
def archive_store(tmp_path):
    root = tmp_path / "data"
    store = ParquetStore(root)
    store.write_symbol(
        "databento/equities", "AAPL", _bars("AAPL"), "1m", False
    )
    store.write_symbol(
        "databento/equities", "MSFT", _bars("MSFT"), "1m", False
    )
    store.write_meta(
        "databento/equities",
        {"schema_version": 2, "intraday_time_basis": "UTC"},
    )
    store.apply_state_updates(
        "databento/equities",
        [
            ("AAPL", "1m", False, "2024-01-02", "2024-01-02 00:02:00"),
            ("MSFT", "1m", False, "2024-01-02", "2024-01-02 00:02:00"),
        ],
        download_start="2018-01-01",
    )
    return root, store


def _manager(tmp_path: Path, root: Path) -> ArchiveManager:
    return ArchiveManager(
        root,
        ArchiveConfig(
            remote_root=str(tmp_path / "remote"),
            work_root=tmp_path / "work",
            transfers=2,
            checkers=2,
        ),
    )


def test_default_work_root_falls_back_when_data_parent_is_read_only(
    tmp_path, monkeypatch
):
    data_root = tmp_path / "read-only-parent" / "data"
    data_root.mkdir(parents=True)
    data_parent = data_root.parent.resolve()
    monkeypatch.setattr(archive_module, "load_local_config", lambda: {})
    monkeypatch.setattr(
        archive_module.os,
        "access",
        lambda path, mode: Path(path).resolve() != data_parent,
    )

    config = ArchiveConfig.defaults(data_root)

    assert config.work_root == (
        Path(archive_module.tempfile.gettempdir()) / "flexdata-archive-work"
    )


def test_named_dataset_resolves_to_databento_equities_1m_raw():
    selection = resolve_selection("databento-equities-1m")

    assert selection == ArchiveSelection.bars(
        source="databento/equities",
        timeframe="1m",
        adjusted=False,
    )


def test_selection_rejects_path_traversal():
    with pytest.raises(ValueError, match="source"):
        ArchiveSelection.bars(source="../outside", timeframe="1m", adjusted=False)

    with pytest.raises(ValueError, match="timeframe"):
        ArchiveSelection.bars(
            source="databento/equities",
            timeframe="../../outside",
            adjusted=False,
        )


def test_selection_rejects_unsafe_partial_futures_bundle():
    with pytest.raises(ValueError, match="futures"):
        ArchiveSelection.bars(
            source="databento/futures",
            timeframe="1m",
            adjusted=False,
        )


@requires_rclone
def test_bar_selection_rejects_symlink_escape(tmp_path):
    root = tmp_path / "data"
    outside = tmp_path / "outside"
    target = outside / "bars" / "1m" / "raw"
    target.mkdir(parents=True)
    (target / "AAPL.parquet").write_bytes(b"outside")
    root.mkdir()
    (root / "escaped").symlink_to(outside, target_is_directory=True)
    manager = _manager(tmp_path, root)
    selection = ArchiveSelection.bars(
        source="escaped", timeframe="1m", adjusted=False
    )

    with pytest.raises(ArchiveVerificationError, match="escapes"):
        manager.build_snapshot(selection)


@requires_rclone
def test_build_snapshot_is_read_only_and_preserves_state_and_meta(
    tmp_path, archive_store
):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    state_before = store._state_path("databento/equities").read_bytes()
    meta_before = store._meta_path("databento/equities").read_bytes()

    snapshot = manager.build_snapshot(selection)

    assert [item.symbol for item in snapshot.manifest.files] == ["AAPL", "MSFT"]
    assert all(item.hash_type == "sha256" for item in snapshot.manifest.files)
    assert all(len(item.hash) == 64 for item in snapshot.manifest.files)
    assert snapshot.manifest.source_meta["intraday_time_basis"] == "UTC"
    assert (
        snapshot.manifest.state_entries["AAPL"]["1m"]["raw"]["download_start"]
        == "2018-01-01"
    )
    assert store._state_path("databento/equities").read_bytes() == state_before
    assert store._meta_path("databento/equities").read_bytes() == meta_before
    snapshot.cleanup()


@requires_rclone
def test_all_dataset_excludes_locks_and_syncthing_markers(tmp_path):
    root = tmp_path / "data"
    (root / "polygon").mkdir(parents=True)
    (root / "polygon" / "state.json").write_text("{}")
    (root / "polygon" / "state.lock").write_text("")
    (root / "polygon" / "notes.txt").write_text("keep")
    (root / ".stfolder").mkdir()
    (root / ".stfolder" / "syncthing-folder.txt").write_text("exclude")
    manager = _manager(tmp_path, root)

    snapshot = manager.build_snapshot(resolve_selection("all"))

    paths = {item.logical_path for item in snapshot.manifest.files}
    assert "polygon/state.json" in paths
    assert "polygon/notes.txt" in paths
    assert "polygon/state.lock" not in paths
    assert ".stfolder/syncthing-folder.txt" not in paths
    snapshot.cleanup()


@requires_rclone
def test_local_remote_push_evict_restore_roundtrip(tmp_path, archive_store):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    aapl_path = store._symbol_path(
        "databento/equities", "1m", False, "AAPL"
    )
    original_hash = hashlib.sha256(aapl_path.read_bytes()).hexdigest()

    pushed = manager.push(selection)
    status = manager.status(selection)

    assert pushed.files == 2
    assert status.remote_verified is True
    assert status.local_files == 2

    evicted = manager.evict(selection, confirm=True)
    assert evicted.files == 2
    assert not aapl_path.exists()
    assert "AAPL" not in store.read_state("databento/equities")

    restored = manager.restore(selection)
    assert restored.files == 2
    assert hashlib.sha256(aapl_path.read_bytes()).hexdigest() == original_hash
    state = store.read_state("databento/equities")
    assert state["AAPL"]["1m"]["raw"]["download_start"] == "2018-01-01"


@requires_rclone
def test_remote_corruption_blocks_eviction(tmp_path, archive_store):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    pushed = manager.push(selection)
    manifest = pushed.manifest
    first = manifest.files[0]
    remote_object = (
        tmp_path / "remote" / "objects" / "sha256" / first.hash[:2] / first.hash
    )
    remote_object.write_bytes(b"corrupt")

    with pytest.raises(ArchiveVerificationError, match="verification"):
        manager.evict(selection, confirm=True)

    assert store._symbol_path(
        "databento/equities", "1m", False, "AAPL"
    ).exists()


@requires_rclone
def test_evict_refuses_when_an_archive_operation_is_unfinished(
    tmp_path, archive_store
):
    root, _ = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    manager.push(selection)
    manager._write_journal(
        "evict-other",
        {
            "schema_version": 1,
            "operation_id": "evict-other",
            "kind": "evict",
            "status": "files_staged",
        },
    )

    with pytest.raises(ArchiveVerificationError, match="unfinished"):
        manager.evict(selection, confirm=True)


@requires_rclone
def test_two_managers_can_push_same_selection_without_object_collision(
    tmp_path, archive_store
):
    root, _ = archive_store
    remote = tmp_path / "remote"
    selection = resolve_selection("databento-equities-1m")

    def _push(index):
        manager = ArchiveManager(
            root,
            ArchiveConfig(
                remote_root=str(remote),
                work_root=tmp_path / f"work-{index}",
                transfers=2,
                checkers=2,
            ),
        )
        try:
            return manager.push(selection).manifest.archive_id
        finally:
            manager.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        archive_ids = list(executor.map(_push, (1, 2)))

    assert len(set(archive_ids)) == 2
    assert len(list((remote / "objects" / "sha256").rglob("*"))) >= 2
    assert len(list((remote / "manifests" / selection.fingerprint).glob("*.json"))) == 2


@requires_rclone
def test_restore_refuses_different_existing_file(tmp_path, archive_store):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    manager.push(selection)
    aapl_path = store._symbol_path(
        "databento/equities", "1m", False, "AAPL"
    )
    manager.evict(selection, confirm=True)
    aapl_path.parent.mkdir(parents=True, exist_ok=True)
    aapl_path.write_bytes(b"different")

    with pytest.raises(ArchiveVerificationError, match="different local file"):
        manager.restore(selection)

    assert aapl_path.read_bytes() == b"different"


@requires_rclone
def test_manifest_json_is_canonical_and_contains_no_absolute_paths(
    tmp_path, archive_store
):
    root, _ = archive_store
    manager = _manager(tmp_path, root)
    snapshot = manager.build_snapshot(resolve_selection("databento-equities-1m"))

    raw = snapshot.manifest.to_json()
    decoded = json.loads(raw)

    assert raw.endswith("\n")
    assert str(root) not in raw
    assert decoded["selection"]["source"] == "databento/equities"
    snapshot.cleanup()


@requires_rclone
def test_manifest_rejects_traversal_path(tmp_path, archive_store):
    root, _ = archive_store
    manager = _manager(tmp_path, root)
    snapshot = manager.build_snapshot(resolve_selection("databento-equities-1m"))
    value = json.loads(snapshot.manifest.to_json())
    value["files"][0]["logical_path"] = "../escape.parquet"

    from photondata.archive import ArchiveManifest

    with pytest.raises(ValueError, match="unsafe relative path"):
        ArchiveManifest.from_json(json.dumps(value))
    snapshot.cleanup()


@requires_rclone
def test_restore_aborts_before_install_on_intraday_metadata_conflict(
    tmp_path, archive_store
):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    manager.push(selection)
    manager.evict(selection, confirm=True)
    store.write_meta(
        "databento/equities",
        {"schema_version": 2, "intraday_time_basis": "ET"},
    )
    aapl_path = store._symbol_path(
        "databento/equities", "1m", False, "AAPL"
    )

    with pytest.raises(ArchiveVerificationError, match="metadata conflict"):
        manager.restore(selection)

    assert not aapl_path.exists()


@requires_rclone
def test_failed_evict_rollback_preserves_staged_files_for_recovery(tmp_path, archive_store, monkeypatch):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    manager.push(selection)
    original_replace = archive_module.os.replace
    def replace(src, dst):
        if "evict-" in str(src) and str(src).endswith(".parquet"):
            raise OSError("rollback unavailable")
        return original_replace(src, dst)
    monkeypatch.setattr(archive_module.os, "replace", replace)
    monkeypatch.setattr(manager, "_prune_state", lambda *a: (_ for _ in ()).throw(RuntimeError("state failure")))
    with pytest.raises(RuntimeError, match="state failure"):
        manager.evict(selection, confirm=True)
    journal = json.loads(manager.unfinished_journals()[0].read_text())
    assert journal["status"] == "recovery_required"
    stage = Path(journal["stage"])
    assert len(list(stage.rglob("*.parquet"))) == 2
    monkeypatch.setattr(archive_module.os, "replace", original_replace)
    manager.recover_eviction(journal["operation_id"])
    assert store._symbol_path("databento/equities", "1m", False, "AAPL").exists()


@requires_rclone
def test_failed_evict_rolls_back_files_and_state(
    tmp_path, archive_store, monkeypatch
):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    manager.push(selection)
    aapl_path = store._symbol_path(
        "databento/equities", "1m", False, "AAPL"
    )
    state_before = store.read_state("databento/equities")

    def _fail(*args, **kwargs):
        raise RuntimeError("injected state failure")

    monkeypatch.setattr(manager, "_prune_state", _fail)
    with pytest.raises(RuntimeError, match="injected state failure"):
        manager.evict(selection, confirm=True)

    assert aapl_path.exists()
    assert store.read_state("databento/equities") == state_before
    assert manager.unfinished_journals() == []


@requires_rclone
def test_failed_evict_after_state_prune_rolls_back_files_and_state(
    tmp_path, archive_store, monkeypatch
):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    manager.push(selection)
    state_before = store.read_state("databento/equities")
    original_write = manager._write_journal
    injected = False

    def _fail_after_state_prune(operation_id, payload):
        nonlocal injected
        if payload.get("status") == "state_pruned" and not injected:
            injected = True
            raise RuntimeError("injected post-prune failure")
        return original_write(operation_id, payload)

    monkeypatch.setattr(manager, "_write_journal", _fail_after_state_prune)

    with pytest.raises(RuntimeError, match="post-prune"):
        manager.evict(selection, confirm=True)

    assert store.read_state("databento/equities") == state_before
    assert all(
        store._symbol_path("databento/equities", "1m", False, symbol).exists()
        for symbol in ("AAPL", "MSFT")
    )
    assert manager.unfinished_journals() == []


@requires_rclone
def test_all_dataset_push_restore_to_empty_root(tmp_path):
    source_root = tmp_path / "source"
    (source_root / "polygon").mkdir(parents=True)
    (source_root / "polygon" / "state.json").write_text('{"AAPL": {}}\n')
    (source_root / "polygon" / "notes.txt").write_text("notes\n")
    source_manager = _manager(tmp_path, source_root)

    pushed = source_manager.push(resolve_selection("all"))

    target_root = tmp_path / "target"
    target_manager = ArchiveManager(
        target_root,
        ArchiveConfig(
            remote_root=str(tmp_path / "remote"),
            work_root=tmp_path / "target-work",
        ),
    )
    restored = target_manager.restore(resolve_selection("all"))

    assert pushed.files == restored.files == 2
    assert (target_root / "polygon" / "state.json").read_text() == '{"AAPL": {}}\n'
    assert (target_root / "polygon" / "notes.txt").read_text() == "notes\n"


def test_archive_is_not_imported_by_ordinary_flexdata_import():
    code = (
        "import sys; import photondata; "
        "assert 'photondata.archive' not in sys.modules, sorted(sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


def test_default_config_discovers_nested_package_owned_credential(
    tmp_path, monkeypatch
):
    from photondata import archive as archive_module

    credential = {
        "type": "service_account",
        "project_id": "test-project",
        "private_key": "secret",
        "client_email": "test@example.invalid",
    }
    monkeypatch.setattr(
        archive_module,
        "load_local_config",
        lambda: {"gcs_archive": {"service_account": credential}},
    )

    config = ArchiveConfig.defaults(tmp_path / "data")

    assert config.service_account == credential
    assert config.bucket == "flexdata-archive-test-project"


def test_default_config_discovers_package_local_archive_credential_file(
    tmp_path, monkeypatch
):
    from photondata import archive as archive_module

    credential = {
        "type": "service_account",
        "project_id": "test-project",
        "private_key": "secret",
        "client_email": "test@example.invalid",
    }
    credential_path = tmp_path / "archive-service-account.local.json"
    credential_path.write_text(json.dumps(credential))
    monkeypatch.setattr(archive_module, "load_local_config", lambda: {})
    monkeypatch.setattr(
        archive_module, "_package_archive_credential_path", lambda: credential_path
    )

    config = ArchiveConfig.defaults(tmp_path / "data")

    assert config.service_account == credential
    assert config.bucket == "flexdata-archive-test-project"


@requires_rclone
def test_recover_interrupted_eviction_rolls_files_and_state_back(
    tmp_path, archive_store
):
    root, store = archive_store
    manager = _manager(tmp_path, root)
    selection = resolve_selection("databento-equities-1m")
    pushed = manager.push(selection)
    item = next(file for file in pushed.manifest.files if file.symbol == "AAPL")
    source = root / item.logical_path
    stage = tmp_path / "work" / "evict-interrupted"
    staged = stage / item.logical_path
    staged.parent.mkdir(parents=True, exist_ok=True)
    source.replace(staged)
    manager._prune_state(selection, {"AAPL"})
    operation_id = "evict-test-interrupted"
    manager._write_journal(
        operation_id,
        {
            "schema_version": 1,
            "operation_id": operation_id,
            "kind": "evict",
            "status": "state_pruned",
            "archive_id": pushed.manifest.archive_id,
            "selection": selection.to_dict(),
            "stage": str(stage),
            "moved": [item.logical_path],
        },
    )

    manager.recover_eviction(operation_id)

    assert source.exists()
    assert not staged.exists()
    assert "AAPL" in store.read_state("databento/equities")
    assert manager.unfinished_journals() == []
