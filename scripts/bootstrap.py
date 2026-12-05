"""Скачивание, проверка SHA-256 и распаковка исходного датасета в data/raw."""

import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import IO

ARCHIVE_SHA256 = "2befb86ce82bb5fc4ec17c95c5db3ff5e3cc563b11f06f81ac7c6adbd7d90edb"
ARCHIVE_URL = "https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view"
ARCHIVE_NAME = "Shanghai-Telcome-Six-Months-DataSet.zip"
EXPECTED_FILES = {
    f"data_{month}.{start}~{month}.{end}.xlsx"
    for month in range(6, 12)
    for start, end in ((1, 15), (16, 30 if month in (6, 9, 11) else 31))
}


def digest(file: IO[bytes]) -> str:
    result = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def download_archive(destination: Path) -> None:
    import gdown

    error_message = (
        "Не удалось скачать архив из Google Drive. "
        "Повторите запуск позже или передайте --archive с локальным ZIP."
    )
    try:
        result = gdown.download(
            url=ARCHIVE_URL,
            output=str(destination),
            fuzzy=True,
            quiet=False,
            use_cookies=False,
        )
    except Exception as exc:
        raise RuntimeError(error_message) from exc
    if result is None:
        raise RuntimeError(error_message)


def cached_archive(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / ARCHIVE_NAME
    if archive.exists():
        with archive.open("rb") as file:
            if digest(file) == ARCHIVE_SHA256:
                print("Используется проверенный ZIP из кэша; скачивание не требуется.")
                return archive
        print("SHA-256 кэша не совпадает: скачиваем исходный архив заново.")
    with tempfile.TemporaryDirectory(prefix=".download-", dir=cache_dir) as tmp:
        temporary = Path(tmp) / ARCHIVE_NAME
        print("Скачивание датасета из Google Drive...")
        download_archive(temporary)
        with temporary.open("rb") as file:
            if digest(file) != ARCHIVE_SHA256:
                raise ValueError(
                    "SHA-256 скачанного архива не совпадает; кэш не обновлён."
                )
        temporary.replace(archive)
    return archive


def prepare_data(root: Path, archive: Path | None) -> None:
    raw = root / "data" / "raw"
    if archive is not None:
        with archive.open("rb") as file:
            if digest(file) != ARCHIVE_SHA256:
                raise ValueError(
                    "SHA-256 архива не совпадает с опубликованным датасетом."
                )
        raw.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            if set(source.namelist()) != EXPECTED_FILES or len(source.infolist()) != 12:
                raise ValueError("Неожиданный состав ZIP: ожидаются 12 исходных XLSX.")
            for name in sorted(EXPECTED_FILES):
                target = raw / name
                if target.exists():
                    with target.open("rb") as existing, source.open(name) as original:
                        if digest(existing) != digest(original):
                            raise ValueError(
                                f"{target} отличается от архива; не перезаписываем."
                            )
            with tempfile.TemporaryDirectory(prefix=".bootstrap-", dir=raw) as tmp:
                for name in sorted(EXPECTED_FILES):
                    target = raw / name
                    if not target.exists():
                        temporary = Path(tmp) / name
                        with source.open(name) as src, temporary.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        temporary.replace(target)
        print("SHA-256 архива проверен; исходные файлы подготовлены.")
    actual = {
        path.name for path in raw.glob("*.xlsx") if not path.name.startswith("~$")
    }
    if actual != EXPECTED_FILES:
        raise ValueError(
            "В data/raw нужны 12 XLSX из Shanghai Telecom. "
            "Запустите python scripts/bootstrap.py или передайте "
            'python scripts/bootstrap.py --archive "/путь/к/архиву.zip".'
        )
    if any((raw / name).stat().st_size == 0 for name in EXPECTED_FILES):
        raise ValueError("В data/raw обнаружен пустой XLSX.")
    if archive is None:
        print("Найдены 12 XLSX; для сверки содержимого укажите --archive.")


def has_raw_files(root: Path) -> bool:
    raw = root / "data" / "raw"
    if not raw.is_dir():
        return False
    actual = {
        path.name for path in raw.glob("*.xlsx") if not path.name.startswith("~$")
    }
    return actual == EXPECTED_FILES and all(
        (raw / name).stat().st_size > 0 for name in EXPECTED_FILES
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Путь к локальному ZIP-архиву")
    mode.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Каталог для кэширования скачанного ZIP",
    )
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="Пропустить скачивание, если 12 XLSX уже лежат в data/raw",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.archive is not None:
            prepare_data(root, args.archive)
        else:
            cache_dir = (
                args.cache_dir
                if args.cache_dir is not None
                else root / ".cache" / "datasets"
            )
            skip_if_present = args.if_missing or args.cache_dir is None
            if skip_if_present and has_raw_files(root):
                print("Найдены 12 XLSX в data/raw; скачивание не требуется.")
            else:
                prepare_data(root, cached_archive(cache_dir))
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Bootstrap: {exc}\n")


if __name__ == "__main__":
    main()
