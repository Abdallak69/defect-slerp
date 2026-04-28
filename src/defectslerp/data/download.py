"""Dataset download helpers."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_MVTEC_URL = (
    "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f283/download/"
    "420938113-1629952094/mvtec_anomaly_detection.tar.xz"
)
DEFAULT_MIN_ARCHIVE_BYTES = 1024 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 60
PROGRESS_EVERY_BYTES = 100 * 1024 * 1024


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_mvtec(
    dest: Path,
    url: str = DEFAULT_MVTEC_URL,
    sha256: str | None = None,
    overwrite: bool = False,
    min_bytes: int = DEFAULT_MIN_ARCHIVE_BYTES,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> Path:
    """Download the MVTec AD archive with progress logs and resumable partial files."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    archive_path = dest / "mvtec_anomaly_detection.tar.xz"
    partial_path = archive_path.with_suffix(archive_path.suffix + ".part")

    if archive_path.exists() and not overwrite:
        if sha256 and sha256_file(archive_path) != sha256:
            partial_path.unlink(missing_ok=True)
            archive_path.replace(partial_path)
        elif archive_path.stat().st_size < min_bytes:
            partial_path.unlink(missing_ok=True)
            archive_path.replace(partial_path)
        else:
            return archive_path

    if overwrite:
        archive_path.unlink(missing_ok=True)
        partial_path.unlink(missing_ok=True)

    try:
        _download_resumable(url, partial_path, timeout=timeout)
    except (TimeoutError, OSError, URLError) as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            "Could not download MVTec AD from the primary URL. The partial archive, "
            f"if any, remains at {partial_path}. Try rerunning to resume, or use the "
            "HuggingFace Voxel51/mvtec-ad mirror / IEEE DataPort fallback."
        ) from exc

    if partial_path.stat().st_size < min_bytes:
        raise RuntimeError(
            f"Downloaded archive is unexpectedly small ({partial_path.stat().st_size} bytes). "
            f"Expected at least {min_bytes} bytes; leaving partial file for resume."
        )

    if sha256 and sha256_file(partial_path) != sha256:
        raise RuntimeError("Downloaded MVTec archive failed SHA-256 verification.")

    partial_path.replace(archive_path)
    return archive_path


def _download_resumable(url: str, partial_path: Path, timeout: int) -> None:
    """Download ``url`` to ``partial_path``, resuming when the server supports ranges."""
    resume_at = partial_path.stat().st_size if partial_path.exists() else 0
    headers = {"Range": f"bytes={resume_at}-"} if resume_at else {}
    request = Request(url, headers=headers)

    with urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", response.getcode())
        mode = "ab"
        downloaded = resume_at
        if resume_at and status != 206:
            print("Server did not honor resume request; restarting archive download.", flush=True)
            mode = "wb"
            downloaded = 0

        total_header = response.headers.get("Content-Length")
        total = int(total_header) + downloaded if total_header and status == 206 else total_header
        total_display = f" / {int(total) / (1024**3):.2f} GiB" if isinstance(total, int) else ""
        print(
            f"Downloading MVTec AD archive from {downloaded / (1024**2):.1f} MiB"
            f"{total_display}...",
            flush=True,
        )

        next_progress = downloaded + PROGRESS_EVERY_BYTES
        with partial_path.open(mode) as handle:
            while True:
                chunk = response.read(DEFAULT_CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_progress:
                    print(f"Downloaded {downloaded / (1024**2):.1f} MiB", flush=True)
                    next_progress = downloaded + PROGRESS_EVERY_BYTES


def _safe_extract_tar(archive: tarfile.TarFile, dest: Path) -> None:
    """Extract a tar archive while rejecting path traversal members."""
    dest_resolved = dest.resolve()
    for member in archive.getmembers():
        member_path = (dest / member.name).resolve()
        if not str(member_path).startswith(str(dest_resolved)):
            raise RuntimeError(f"Unsafe path in tar archive: {member.name}")
    archive.extractall(dest)


def extract_mvtec_archive(archive_path: Path, dest: Path, overwrite: bool = False) -> Path:
    """Extract the MVTec AD archive and return the extraction directory."""
    archive_path = Path(archive_path)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    marker = dest / ".mvtec_extracted"
    if marker.exists() and not overwrite:
        return dest

    with tarfile.open(archive_path, mode="r:xz") as archive:
        _safe_extract_tar(archive, dest)

    marker.write_text(archive_path.name, encoding="utf-8")
    return dest
