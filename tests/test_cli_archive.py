from __future__ import annotations

import hashlib
import json

from photondata.__main__ import main
from tests.test_archive import requires_rclone


def test_archive_list_shows_builtin_datasets_without_remote_setup(
    tmp_path, capsys, monkeypatch
):
    from photondata import archive as archive_module

    monkeypatch.setattr(
        archive_module.ArchiveConfig,
        "defaults",
        classmethod(lambda cls, *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("list must not load archive credentials")
        )),
    )
    code = main(
        [
            "archive",
            "list",
            "--path",
            str(tmp_path / "data"),
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "databento-equities-1m" in out
    assert "all" in out


@requires_rclone
def test_archive_doctor_write_test_uses_content_address_and_reads_it_back(
    tmp_path, capsys
):
    remote = tmp_path / "remote"
    argv = [
        "archive",
        "doctor",
        "--write-test",
        "--path",
        str(tmp_path / "data"),
        "--remote-root",
        str(remote),
    ]

    assert main(argv) == 0
    assert "uploaded and read back" in capsys.readouterr().out

    objects = sorted((remote / "doctor" / "sha256").iterdir())
    assert len(objects) == 1
    payload = objects[0].read_bytes()
    assert payload.startswith(b"flexdata archive doctor v1 ")
    assert objects[0].name == hashlib.sha256(payload).hexdigest()

    # The bucket is immutable and the writer cannot delete, so each run must
    # upload a distinct object rather than attempting to overwrite the previous.
    assert main(argv) == 0
    assert "uploaded and read back" in capsys.readouterr().out
    assert len(sorted((remote / "doctor" / "sha256").iterdir())) == 2


@requires_rclone
def test_archive_status_json_is_machine_readable(tmp_path, capsys):
    code = main(
        [
            "archive",
            "status",
            "databento-equities-1m",
            "--json",
            "--path",
            str(tmp_path / "data"),
            "--remote-root",
            str(tmp_path / "remote"),
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["dataset"] == "databento-equities-1m"
    assert payload["local_files"] == 0
    assert payload["remote_verified"] is False


@requires_rclone
def test_archive_evict_without_confirm_is_preview(tmp_path, capsys):
    code = main(
        [
            "archive",
            "evict",
            "databento-equities-1m",
            "--path",
            str(tmp_path / "data"),
            "--remote-root",
            str(tmp_path / "remote"),
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "preview" in out.lower()
    assert "--confirm" in out


@requires_rclone
def test_archive_doctor_reports_unfinished_journal(tmp_path, capsys):
    work = tmp_path / "work"
    journal_root = work / "journals"
    journal_root.mkdir(parents=True)
    (journal_root / "evict-pending.json").write_text(
        '{"operation_id":"evict-pending","status":"files_staged"}\n'
    )

    code = main(
        [
            "archive",
            "doctor",
            "--path",
            str(tmp_path / "data"),
            "--remote-root",
            str(tmp_path / "remote"),
            "--work-root",
            str(work),
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "evict-pending" in out
    assert "archive recover evict-pending" in out
