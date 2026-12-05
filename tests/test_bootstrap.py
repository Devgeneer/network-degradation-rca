import importlib.util
import os
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "bootstrap", Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.py"
)
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


def archive_for(tmp_path, monkeypatch):
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as file:
        for name in bootstrap.EXPECTED_FILES:
            file.writestr(name, f"fixture: {name}".encode())
    with archive.open("rb") as file:
        monkeypatch.setattr(bootstrap, "ARCHIVE_SHA256", bootstrap.digest(file))
    return archive


def test_env_is_private_and_existing_settings_are_preserved(tmp_path):
    bootstrap.prepare_env(tmp_path)
    env = tmp_path / ".env"
    original = env.read_bytes()
    assert b"POSTGRES_PASSWORD=" in original
    if os.name == "posix":
        assert env.stat().st_mode & 0o777 == 0o600
    env.write_bytes(original + b"AIRFLOW_PORT=18080\n")
    bootstrap.prepare_env(tmp_path)
    assert env.read_bytes() == original + b"AIRFLOW_PORT=18080\n"


def test_archive_extraction_is_repeatable_and_preserves_modified_files(
    tmp_path, monkeypatch
):
    archive = archive_for(tmp_path, monkeypatch)
    bootstrap.prepare_data(tmp_path, archive)
    bootstrap.prepare_data(tmp_path, archive)
    bootstrap.prepare_data(tmp_path, None)
    raw = tmp_path / "data" / "raw"
    assert {path.name for path in raw.iterdir()} == bootstrap.EXPECTED_FILES
    modified, missing = sorted(raw.iterdir())[:2]
    modified.write_bytes(b"local changes")
    missing.unlink()
    with pytest.raises(ValueError, match="не перезаписываем"):
        bootstrap.prepare_data(tmp_path, archive)
    assert modified.read_bytes() == b"local changes"
    assert not missing.exists()


def test_wrong_checksum_does_not_extract(tmp_path, monkeypatch):
    archive = archive_for(tmp_path, monkeypatch)
    monkeypatch.setattr(bootstrap, "ARCHIVE_SHA256", "incorrect")
    with pytest.raises(ValueError, match="SHA-256"):
        bootstrap.prepare_data(tmp_path, archive)
    assert not (tmp_path / "data").exists()


def test_missing_data_has_actionable_error(tmp_path):
    with pytest.raises(ValueError, match="make bootstrap ARCHIVE"):
        bootstrap.prepare_data(tmp_path, None)


def test_unexpected_archive_paths_are_rejected(tmp_path, monkeypatch):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("../escaped.xlsx", "invalid")
    with archive.open("rb") as file:
        monkeypatch.setattr(bootstrap, "ARCHIVE_SHA256", bootstrap.digest(file))
    with pytest.raises(ValueError, match="состав ZIP"):
        bootstrap.prepare_data(tmp_path, archive)
    assert not (tmp_path / "data" / "escaped.xlsx").exists()
