import importlib.util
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


def archive_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as file:
        for name in bootstrap.EXPECTED_FILES:
            file.writestr(name, f"fixture: {name}".encode())
    with archive.open("rb") as file:
        monkeypatch.setattr(bootstrap, "ARCHIVE_SHA256", bootstrap.digest(file))
    return archive


def test_archive_extraction_is_repeatable_and_preserves_modified_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_wrong_checksum_does_not_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = archive_for(tmp_path, monkeypatch)
    monkeypatch.setattr(bootstrap, "ARCHIVE_SHA256", "incorrect")
    with pytest.raises(ValueError, match="SHA-256"):
        bootstrap.prepare_data(tmp_path, archive)
    assert not (tmp_path / "data").exists()


def test_missing_data_has_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--archive"):
        bootstrap.prepare_data(tmp_path, None)


def test_unexpected_archive_paths_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("../escaped.xlsx", "invalid")
    with archive.open("rb") as file:
        monkeypatch.setattr(bootstrap, "ARCHIVE_SHA256", bootstrap.digest(file))
    with pytest.raises(ValueError, match="состав ZIP"):
        bootstrap.prepare_data(tmp_path, archive)
    assert not (tmp_path / "data" / "escaped.xlsx").exists()


def test_download_is_cached_and_restores_data_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = archive_for(tmp_path, monkeypatch)
    downloads: list[Path] = []

    def download(destination: Path) -> None:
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
def test_incomplete_or_invalid_download_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def download(destination: Path) -> None:
        destination.write_bytes(b"partial download")
        if failure == "interrupted":
            raise OSError("network interrupted")

    monkeypatch.setattr(bootstrap, "download_archive", download)
    cache = tmp_path / "cache"
    error = OSError if failure == "interrupted" else ValueError
    with pytest.raises(error):
        bootstrap.cached_archive(cache)
    assert list(cache.iterdir()) == []


def test_corrupt_cache_is_replaced_only_after_verified_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_gdown_quota_exception_gives_actionable_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gdown
    from gdown.exceptions import FileURLRetrievalError

    def blocked(*args: object, **kwargs: object) -> None:
        raise FileURLRetrievalError("Too many users have viewed or downloaded")

    monkeypatch.setattr(gdown, "download", blocked)
    with pytest.raises(RuntimeError, match="--archive"):
        bootstrap.download_archive(tmp_path / "dataset.zip")


def test_excel_lock_files_and_if_missing_do_not_break_local_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = archive_for(tmp_path, monkeypatch)
    bootstrap.prepare_data(tmp_path, archive)
    lock_file = tmp_path / "data" / "raw" / "~$data_6.1~6.15.xlsx"
    lock_file.write_bytes(b"excel lock")
    bootstrap.prepare_data(tmp_path, None)
    assert bootstrap.has_raw_files(tmp_path)
