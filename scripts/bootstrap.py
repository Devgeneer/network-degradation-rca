"""Prepare local credentials and verified data; preserve existing files."""

import argparse
import base64
import hashlib
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ARCHIVE_SHA256 = "2befb86ce82bb5fc4ec17c95c5db3ff5e3cc563b11f06f81ac7c6adbd7d90edb"
ARCHIVE_URL = "https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view"
ARCHIVE_NAME = "Shanghai-Telcome-Six-Months-DataSet.zip"
EXPECTED_FILES = {
    f"data_{month}.{start}~{month}.{end}.xlsx"
    for month in range(6, 12)
    for start, end in ((1, 15), (16, 30 if month in (6, 9, 11) else 31))
}


def is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        osrelease = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8")
    except OSError:
        return False
    return "microsoft" in osrelease.lower()


def linux_airflow_uid() -> str:
    uid = os.getuid()
    if uid == 0:
        raise ValueError("Запускайте bootstrap без sudo, от обычного пользователя.")
    if os.environ.get("DOCKER_HOST", "").startswith(f"unix:///run/user/{uid}/"):
        return "0"
    try:
        info = subprocess.run(
            [
                "docker",
                "info",
                "--format",
                "{{.OperatingSystem}}|{{.SecurityOptions}}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError:
        return str(uid)
    except subprocess.TimeoutExpired:
        info = None
    if info is not None and info.returncode == 0:
        os_name, _, security = info.stdout.strip().lower().partition("|")
        if "name=rootless" in security or "name=userns" in security:
            return "0"
        if "docker desktop" in os_name and not is_wsl():
            return "0"
        return str(uid)
    try:
        context = subprocess.run(
            ["docker", "context", "show"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return str(uid)
    if context.returncode == 0:
        context_name = context.stdout.strip()
        if context_name == "rootless" or (
            context_name == "desktop-linux" and not is_wsl()
        ):
            return "0"
    return str(uid)


def prepare_env(root: Path) -> None:
    path = root / ".env"
    if path.exists():
        print(".env уже существует: пароли и настройки сохранены.")
        return
    values = {
        "POSTGRES_PASSWORD": secrets.token_hex(24),
        "AIRFLOW_ADMIN_PASSWORD": secrets.token_hex(24),
        "AIRFLOW_FERNET_KEY": base64.urlsafe_b64encode(
            secrets.token_bytes(32)
        ).decode(),
        "AIRFLOW_WEBSERVER_SECRET_KEY": secrets.token_hex(32),
        "AIRFLOW_PORT": "8080",
        "MLFLOW_PORT": "5001",
    }
    if sys.platform.startswith("linux"):
        values["AIRFLOW_UID"] = linux_airflow_uid()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.writelines(f"{key}={value}\n" for key, value in values.items())
    print("Создан .env со случайными паролями; файл исключён из Git.")


def digest(file) -> str:
    result = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def download_archive(destination: Path) -> None:
    import gdown

    error_message = (
        "Не удалось скачать архив из Google Drive. "
        "Повторите make bootstrap или укажите ARCHIVE с локальным ZIP."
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
            # Validate every existing file before extracting any missing files.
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
            "Скачайте архив по ссылке в README и выполните "
            'make bootstrap ARCHIVE="/путь/к/архиву.zip".'
        )
    if any((raw / name).stat().st_size == 0 for name in EXPECTED_FILES):
        raise ValueError("В data/raw обнаружен пустой XLSX.")
    if archive is None:
        print("Найдены 12 XLSX; для сверки содержимого укажите ARCHIVE.")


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
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--cache-dir", type=Path)
    mode.add_argument("--env-only", action="store_true")
    parser.add_argument("--if-missing", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.env_only:
            prepare_env(root)
        elif args.cache_dir is not None:
            if args.if_missing and has_raw_files(root):
                print("Найдены 12 XLSX в data/raw; скачивание не требуется.")
            else:
                prepare_data(root, cached_archive(args.cache_dir))
        else:
            prepare_data(root, args.archive)
            prepare_env(root)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Bootstrap: {exc}\n")


if __name__ == "__main__":
    main()
