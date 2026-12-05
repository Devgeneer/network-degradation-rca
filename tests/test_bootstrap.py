import importlib.util
import os
import shutil
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "bootstrap", Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.py"
)
assert SPEC is not None
assert SPEC.loader is not None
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


def test_linux_and_wsl_use_host_uid_for_bind_mounts(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap.os, "getuid", lambda: 1000)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(
        bootstrap.subprocess,
        "run",
        lambda *args, **kwargs: bootstrap.subprocess.CompletedProcess(
            args[0], 0, stdout="Docker Desktop|[name=seccomp]\n", stderr=""
        ),
    )
    monkeypatch.setattr(bootstrap, "is_wsl", lambda: True)
    bootstrap.prepare_env(tmp_path)
    assert "AIRFLOW_UID=1000\n" in (tmp_path / ".env").read_text()


@pytest.mark.parametrize(
    "docker_info",
    [
        "Docker Desktop|[name=seccomp]",
        "Ubuntu 24.04 LTS|[name=seccomp,name=rootless]",
        "Ubuntu 24.04 LTS|[name=userns]",
    ],
)
def test_linux_desktop_and_rootless_map_to_container_root(
    tmp_path, monkeypatch, docker_info
):
    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap.os, "getuid", lambda: 1000)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(bootstrap, "is_wsl", lambda: False)
    monkeypatch.setattr(
        bootstrap.subprocess,
        "run",
        lambda *args, **kwargs: bootstrap.subprocess.CompletedProcess(
            args[0], 0, stdout=f"{docker_info}\n", stderr=""
        ),
    )
    bootstrap.prepare_env(tmp_path)
    assert "AIRFLOW_UID=0\n" in (tmp_path / ".env").read_text()


def test_linux_docker_info_timeout_falls_back_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap.os, "getuid", lambda: 1000)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(bootstrap, "is_wsl", lambda: False)

    def run_with_info_timeout(cmd, **kwargs):
        if cmd[:2] == ["docker", "info"]:
            raise bootstrap.subprocess.TimeoutExpired(cmd=cmd, timeout=10)
        return bootstrap.subprocess.CompletedProcess(
            cmd, 0, stdout="desktop-linux\n", stderr=""
        )

    monkeypatch.setattr(bootstrap.subprocess, "run", run_with_info_timeout)
    bootstrap.prepare_env(tmp_path)
    assert "AIRFLOW_UID=0\n" in (tmp_path / ".env").read_text()

    (tmp_path / ".env").unlink()
    monkeypatch.setattr(
        bootstrap.subprocess,
        "run",
        lambda cmd, **kwargs: (_ for _ in ()).throw(
            bootstrap.subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        ),
    )
    bootstrap.prepare_env(tmp_path)
    assert "AIRFLOW_UID=1000\n" in (tmp_path / ".env").read_text()


def test_linux_root_cannot_create_root_owned_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap.os, "getuid", lambda: 0)
    with pytest.raises(ValueError, match="без sudo"):
        bootstrap.prepare_env(tmp_path)
    assert not (tmp_path / ".env").exists()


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


def test_download_is_cached_and_restores_data_without_network(tmp_path, monkeypatch):
    source = archive_for(tmp_path, monkeypatch)
    downloads = []

    def download(destination):
        downloads.append(destination)
        shutil.copyfile(source, destination)

    monkeypatch.setattr(bootstrap, "download_archive", download)
    cache = tmp_path / "cache"
    archive = bootstrap.cached_archive(cache)
    bootstrap.prepare_data(tmp_path, archive)
    missing = tmp_path / "data" / "raw" / sorted(bootstrap.EXPECTED_FILES)[0]
    missing.unlink()
    bootstrap.prepare_data(tmp_path, bootstrap.cached_archive(cache))
    assert missing.exists()
    assert len(downloads) == 1
    assert list(cache.iterdir()) == [archive]


@pytest.mark.parametrize("failure", ["checksum", "interrupted"])
def test_incomplete_or_invalid_download_is_not_cached(tmp_path, monkeypatch, failure):
    def download(destination):
        destination.write_bytes(b"partial download")
        if failure == "interrupted":
            raise OSError("network interrupted")

    monkeypatch.setattr(bootstrap, "download_archive", download)
    cache = tmp_path / "cache"
    error = OSError if failure == "interrupted" else ValueError
    with pytest.raises(error):
        bootstrap.cached_archive(cache)
    assert list(cache.iterdir()) == []


def test_corrupt_cache_is_replaced_only_after_verified_download(tmp_path, monkeypatch):
    source = archive_for(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    archive = cache / bootstrap.ARCHIVE_NAME
    archive.write_bytes(b"corrupt")
    monkeypatch.setattr(
        bootstrap,
        "download_archive",
        lambda destination: destination.write_bytes(b"bad"),
    )
    with pytest.raises(ValueError, match="SHA-256"):
        bootstrap.cached_archive(cache)
    assert archive.read_bytes() == b"corrupt"
    monkeypatch.setattr(
        bootstrap,
        "download_archive",
        lambda destination: shutil.copyfile(source, destination),
    )
    assert bootstrap.cached_archive(cache).read_bytes() == source.read_bytes()


def test_gdown_quota_exception_gives_actionable_fallback(tmp_path, monkeypatch):
    import gdown
    from gdown.exceptions import FileURLRetrievalError

    def blocked(*args, **kwargs):
        raise FileURLRetrievalError("Too many users have viewed or downloaded")

    monkeypatch.setattr(gdown, "download", blocked)
    with pytest.raises(RuntimeError, match="ARCHIVE"):
        bootstrap.download_archive(tmp_path / "dataset.zip")


def test_excel_lock_files_and_if_missing_do_not_break_local_workflow(
    tmp_path, monkeypatch
):
    archive = archive_for(tmp_path, monkeypatch)
    bootstrap.prepare_data(tmp_path, archive)
    lock_file = tmp_path / "data" / "raw" / "~$data_6.1~6.15.xlsx"
    lock_file.write_bytes(b"excel lock")
    bootstrap.prepare_data(tmp_path, None)
    assert bootstrap.has_raw_files(tmp_path)
