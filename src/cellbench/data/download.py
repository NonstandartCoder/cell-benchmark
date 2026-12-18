from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import requests


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _remote_size(url: str) -> int:
    response = requests.head(url, timeout=60, allow_redirects=True)
    response.raise_for_status()
    return int(response.headers["Content-Length"])


@contextmanager
def _download_lock(destination: Path):
    """Serialize concurrent downloads of the same archive across processes."""
    lock_path = destination.parent / ".chunks" / f"{destination.stem}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def download_archive(
    url: str, destination: Path, workers: int = 16, chunk_size: int = 512 * 1024,
    _retry_on_crc_error: bool = True,
) -> dict:
    """Resumable ranged download from the official CTC server."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _download_lock(destination):
        return _download_archive_unlocked(
            url, destination, workers, chunk_size, _retry_on_crc_error
        )


def _download_archive_unlocked(
    url: str, destination: Path, workers: int, chunk_size: int,
    _retry_on_crc_error: bool,
) -> dict:
    if destination.exists():
        try:
            with zipfile.ZipFile(destination) as archive:
                if archive.testzip() is None:
                    return {
                        "url": url, "file": destination.name, "bytes": destination.stat().st_size,
                        "sha256": sha256sum(destination), "status": "cached_verified",
                    }
        except (FileNotFoundError, zipfile.BadZipFile):
            # A truncated or externally replaced cache entry is not a valid resume point.
            pass
        destination.unlink(missing_ok=True)

    size = _remote_size(url)
    chunk_dir = destination.parent / ".chunks" / destination.stem
    chunk_dir.mkdir(parents=True, exist_ok=True)

    def fetch(start: int) -> Path:
        end = min(start + chunk_size, size) - 1
        target = chunk_dir / f"{start:012d}.part"
        expected = end - start + 1
        if target.exists() and target.stat().st_size == expected:
            return target
        for attempt in range(7):
            try:
                response = requests.get(
                    url, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 180)
                )
                expected_header = f"bytes {start}-{end}/{size}"
                if (
                    response.status_code != 206
                    or len(response.content) != expected
                    or response.headers.get("Content-Range") != expected_header
                ):
                    raise RuntimeError(
                        f"Unexpected range response: {response.status_code}, "
                        f"{response.headers.get('Content-Range')}"
                    )
                temporary_target = target.with_name(target.name + ".tmp")
                temporary_target.write_bytes(response.content)
                temporary_target.replace(target)
                return target
            except Exception:
                if attempt == 6:
                    raise
                time.sleep(2 * (attempt + 1))
        raise AssertionError("unreachable")

    starts = list(range(0, size, chunk_size))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch, start): start for start in starts}
        for future in as_completed(futures):
            future.result()

    temporary = destination.with_suffix(destination.suffix + ".assembling")
    with temporary.open("wb") as output:
        for start in starts:
            output.write((chunk_dir / f"{start:012d}.part").read_bytes())
    temporary.replace(destination)
    try:
        with zipfile.ZipFile(destination) as archive:
            corrupt_member = archive.testzip()
    except (FileNotFoundError, zipfile.BadZipFile) as error:
        corrupt_member = f"invalid ZIP structure: {error}"
    if corrupt_member:
        destination.unlink(missing_ok=True)
        if _retry_on_crc_error:
            shutil.rmtree(chunk_dir, ignore_errors=True)
            return _download_archive_unlocked(
                url, destination, workers, chunk_size, _retry_on_crc_error=False
            )
        raise ValueError(f"Corrupt ZIP after verified redownload: {corrupt_member}")
    return {
        "url": url,
        "file": destination.name,
        "bytes": size,
        "sha256": sha256sum(destination),
        "status": "downloaded_verified",
    }


def download_configured(config: dict, selected: list[str], workers: int = 16) -> dict:
    root = Path(config["root"])
    root.mkdir(parents=True, exist_ok=True)
    available = config["datasets"]
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}")
    records = []
    for name in selected:
        record = download_archive(available[name]["training_url"], root / f"{name}.zip", workers)
        record.update({"dataset": name, "kind": available[name]["kind"]})
        records.append(record)
    manifest = {
        "format_version": "0.1",
        "redistribution": "Do not mirror CTC archives; use official URLs",
        "records": records,
    }
    (root / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
