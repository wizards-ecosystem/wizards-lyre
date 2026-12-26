import json
from pathlib import Path

import pytest

from server import backup, jobs


@pytest.mark.parametrize("member", ["api-keys.json", "lyre.db"])
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_incomplete_backup_can_be_repaired_and_retried(
    member: str, damage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setenv("LYRE_PROJECTS_DIR", str(source))
    monkeypatch.setenv("LYRE_DB_PATH", str(source / "lyre.db"))
    monkeypatch.setattr(backup, "_writers_running", lambda: None)
    jobs.init_db()
    project = source / "demo"
    project.mkdir()
    (project / "project.json").write_text('{"title": "Keep this song"}')
    (source / "api-keys.json").write_text('{"keys": []}')
    archive = tmp_path / "backup"
    backup.create_backup(archive)
    original = (archive / member).read_bytes()
    if damage == "missing":
        (archive / member).unlink()
    else:
        (archive / member).write_bytes(b"")

    fresh = tmp_path / "fresh"
    monkeypatch.setenv("LYRE_PROJECTS_DIR", str(fresh))
    monkeypatch.setenv("LYRE_DB_PATH", str(fresh / "lyre.db"))
    with pytest.raises(backup.BackupError):
        backup.restore_backup(archive)
    assert not fresh.exists() or not any(fresh.iterdir())
    (archive / member).write_bytes(original)
    backup.restore_backup(archive)
    assert json.loads((fresh / "demo/project.json").read_text())["title"] == "Keep this song"
    assert json.loads((fresh / "api-keys.json").read_text()) == {"keys": []}
