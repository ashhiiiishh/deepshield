"""Dataset downloader with disk-space checks and checksum verification.

Every dataset lands under ``data/raw/<key>/`` (``data/`` is gitignored).
Before a download starts the free space on the target filesystem is checked
against the published archive size plus a safety margin.  After the download
the archive checksum is verified when the publisher provides one; otherwise the
locally computed SHA256 is recorded so later re-downloads can be compared.

Usage::

    python -m deepshield.training.download_data --dry-run
    python -m deepshield.training.download_data --dataset synthbuster
    python -m deepshield.training.download_data --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from deepshield.config import (
    DOWNLOAD_CHUNK_BYTES,
    DOWNLOAD_DISK_MARGIN_BYTES,
    RAW_DATA_DIR,
)
from deepshield.core.errors import ChecksumError, DatasetAccessError, DiskSpaceError

logger = logging.getLogger(__name__)

KAGGLE_TOKEN_PATH = Path.home() / ".kaggle" / "kaggle.json"


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of one downloadable dataset."""

    key: str
    role: str
    source: str
    archive_bytes: int
    license: str
    notes: str
    kaggle_ref: str | None = None
    url: str | None = None
    published_checksum: str | None = None
    requires_manual_form: bool = False

    @property
    def target_dir(self) -> Path:
        return RAW_DATA_DIR / self.key

    @property
    def archive_name(self) -> str:
        if self.source == "kaggle":
            return f"{self.kaggle_ref.split('/')[-1]}.zip"
        name = Path((self.url or "").split("?")[0]).name
        return name if name.endswith(".zip") else f"{self.key}.zip"


DATASETS: dict[str, DatasetSpec] = {
    "tiny-genimage": DatasetSpec(
        key="tiny-genimage",
        role="benchmark",
        source="kaggle",
        kaggle_ref="yangsangtai/tiny-genimage",
        archive_bytes=8_345_888_545,
        license="CC BY-NC-SA 4.0",
        notes=(
            "Community subset of GenImage (8 generators + real images). "
            "Kaggle publishes no checksum; the local SHA256 is recorded instead."
        ),
    ),
    "synthbuster": DatasetSpec(
        key="synthbuster",
        role="external",
        source="url",
        url="https://zenodo.org/records/10066460/files/synthbuster.zip?download=1",
        archive_bytes=12_372_557_226,
        published_checksum="md5:0695bd328e16ea21c5c9cc2ae1d994ff",
        license="CC BY-NC-SA 4.0",
        notes=(
            "9 generators x 1000 images (DALL-E 2/3, Firefly, Midjourney v5, "
            "SD 1.3/1.4/2/XL, GLIDE). Real images come from RAISE-1k."
        ),
    ),
    "raise-1k": DatasetSpec(
        key="raise-1k",
        role="external",
        source="url",
        url="https://loki.disi.unitn.it/RAISE/confirm.php?package=1k",
        archive_bytes=1_500_000_000,
        license="Non-commercial research (RAISE terms)",
        notes=(
            "Real image counterpart for Synthbuster. The download page is a "
            "web form (name/affiliation/email), so the archive URL must be "
            "supplied manually via --url-override."
        ),
        requires_manual_form=True,
    ),
}


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------
def file_digest(path: Path, algorithm: str = "sha256") -> str:
    """Return the hex digest of a file."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_published_checksum(path: Path, published: str | None) -> str | None:
    """Verify a published checksum; return the verified digest or ``None``."""
    if not published:
        return None
    algorithm, _, expected = published.partition(":")
    algorithm = algorithm.strip().lower()
    expected = expected.strip().lower()
    if algorithm not in hashlib.algorithms_available:  # pragma: no cover - defensive
        raise ChecksumError(f"Unsupported checksum algorithm: {algorithm}")
    actual = file_digest(path, algorithm)
    if actual != expected:
        raise ChecksumError(
            f"{path.name}: {algorithm} mismatch (expected {expected}, got {actual}). "
            "Refusing to use the archive."
        )
    logger.info("Checksum OK (%s) for %s", algorithm, path.name)
    return actual


# ---------------------------------------------------------------------------
# Disk space
# ---------------------------------------------------------------------------
def free_bytes(path: Path) -> int:
    """Free bytes on the filesystem holding ``path`` (nearest existing parent)."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def require_free_space(target: Path, needed: int, margin: int = DOWNLOAD_DISK_MARGIN_BYTES) -> int:
    """Raise :class:`DiskSpaceError` when the target filesystem is too small.

    Args:
        target: Directory that will receive the download.
        needed: Bytes required for the archive.
        margin: Extra headroom for extraction.

    Returns:
        The free space that was observed.
    """
    available = free_bytes(target)
    required = needed + margin
    if available < required:
        raise DiskSpaceError(
            f"Not enough space at {target}: need {required / 2**30:.1f} GiB "
            f"(download {needed / 2**30:.1f} GiB + {margin / 2**30:.1f} GiB margin), "
            f"only {available / 2**30:.1f} GiB free."
        )
    logger.info("Disk OK: %.1f GiB free, %.1f GiB needed", available / 2**30, required / 2**30)
    return available


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _fetch_range(
    url: str,
    chunk_path: Path,
    start: int,
    end: int,
    timeout: float,
    attempts: int = 12,
) -> int:
    """Download one byte range into ``chunk_path``, resuming as needed.

    The server regularly closes long-lived connections early, so the chunk is
    re-requested from wherever it stopped instead of restarting from zero.
    """
    expected = end - start + 1
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        have = chunk_path.stat().st_size if chunk_path.exists() else 0
        if have == expected:
            logger.info("Chunk %s already complete", chunk_path.name)
            return expected
        if have > expected:
            chunk_path.unlink(missing_ok=True)
            have = 0

        request_start = start + have
        request = urllib.request.Request(url, headers={"Range": f"bytes={request_start}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status == 416:
                    # Range not satisfiable: treat the chunk as already complete.
                    with chunk_path.open("wb") as out:
                        out.truncate(expected)
                    return expected
                if response.status != 206:
                    raise DatasetAccessError(
                        f"Server ignored the Range header (status {response.status}); "
                        "cannot use the chunked downloader."
                    )
                with chunk_path.open("ab") as out:
                    while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                        out.write(chunk)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            logger.warning(
                "Chunk %s attempt %d/%d failed at %d bytes: %s",
                chunk_path.name,
                attempt,
                attempts,
                have,
                exc,
            )
            time.sleep(min(30, 2**attempt))
            continue

        actual = chunk_path.stat().st_size
        if actual == expected:
            return actual
        last_error = ChecksumError(
            f"Chunk {chunk_path.name}: expected {expected} bytes, got {actual}."
        )
        logger.warning("Chunk %s incomplete (%d/%d), resuming", chunk_path.name, actual, expected)

    raise ChecksumError(f"Chunk {chunk_path.name} failed after {attempts} attempts: {last_error}")


def download_url_parallel(
    url: str,
    destination: Path,
    expected_bytes: int,
    *,
    chunks: int = 32,
    workers: int = 8,
    timeout: float = 120.0,
    rounds: int = 3,
) -> Path:
    """Download with parallel byte ranges (resumable per chunk).

    A single long-lived connection to Zenodo was measured at ~130 KB/s on this
    link, while eight parallel ranges sustained ~1 MB/s.  Each chunk is a
    separate file, so an interrupted run resumes at chunk granularity.
    """
    from concurrent.futures import ThreadPoolExecutor

    destination.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir = destination.parent / f"{destination.name}.chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = max(1, -(-expected_bytes // chunks))

    tasks: list[tuple[Path, int, int]] = []
    for index in range(chunks):
        start = index * chunk_size
        if start >= expected_bytes:
            break
        end = min(expected_bytes - 1, start + chunk_size - 1)
        tasks.append((chunk_dir / f"chunk_{index:04d}.part", start, end))

    for round_index in range(1, rounds + 1):
        logger.info(
            "Downloading %d chunks with %d workers (round %d/%d)",
            len(tasks),
            workers,
            round_index,
            rounds,
        )
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(_fetch_range, url, path, start, end, timeout)
                    for path, start, end in tasks
                ]
                for future in futures:
                    future.result()
            break
        except ChecksumError as exc:
            logger.warning("Round %d: %s", round_index, exc)
            if round_index == rounds:
                raise
            time.sleep(5)

    with destination.open("wb") as out:
        for path, _, _ in tasks:
            with path.open("rb") as chunk_file:
                shutil.copyfileobj(chunk_file, out, length=DOWNLOAD_CHUNK_BYTES)

    actual = destination.stat().st_size
    if actual != expected_bytes:
        raise ChecksumError(
            f"{destination.name}: size mismatch (expected {expected_bytes}, got {actual})."
        )
    shutil.rmtree(chunk_dir, ignore_errors=True)
    logger.info("Assembled %s (%.2f GiB)", destination.name, actual / 2**30)
    return destination


def download_url(url: str, destination: Path, expected_bytes: int) -> Path:
    """Stream a URL to disk with resume support and progress logging."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    existing = partial.stat().st_size if partial.exists() else 0

    headers = {"User-Agent": "DeepShield/0.2"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total = expected_bytes or int(response.headers.get("Content-Length", 0))
            mode = "ab" if existing and response.status == 206 else "wb"
            if mode == "wb":
                existing = 0
            downloaded = existing
            last_log = downloaded
            with partial.open(mode) as out:
                while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                    out.write(chunk)
                    downloaded += len(chunk)
                    if downloaded - last_log >= 1 * 1024**3:
                        pct = (downloaded / total * 100) if total else 0.0
                        logger.info("  %.1f%% (%.2f GiB)", pct, downloaded / 2**30)
                        last_log = downloaded
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DatasetAccessError(f"Download failed for {url}: {exc}") from exc

    partial.replace(destination)
    actual = destination.stat().st_size
    if expected_bytes and actual != expected_bytes:
        raise ChecksumError(
            f"{destination.name}: size mismatch (expected {expected_bytes}, got {actual})."
        )
    return destination


def download_kaggle(ref: str, destination_dir: Path) -> Path:
    """Download a Kaggle dataset archive using the official CLI."""
    if not KAGGLE_TOKEN_PATH.is_file():
        raise DatasetAccessError(
            "Kaggle credentials not found at ~/.kaggle/kaggle.json. Create an API token at "
            "https://www.kaggle.com/settings/account -> 'Create New API Token', then place the "
            "downloaded kaggle.json there (chmod 600)."
        )
    destination_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        ref,
        "-p",
        str(destination_dir),
    ]
    logger.info("Running: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise DatasetAccessError(
            f"kaggle download failed for {ref}: {(result.stderr or result.stdout).strip()}"
        )
    archive = destination_dir / f"{ref.split('/')[-1]}.zip"
    if not archive.is_file():
        candidates = sorted(destination_dir.glob("*.zip"))
        if not candidates:
            raise DatasetAccessError(f"No archive produced for {ref} in {destination_dir}")
        archive = max(candidates, key=lambda item: item.stat().st_mtime)
    return archive


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def safe_extract(archive: Path, destination: Path) -> int:
    """Extract a zip archive while refusing path-traversal members.

    Returns:
        The number of extracted files.
    """
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    count = 0
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if not str(target).startswith(str(root)):
                raise ChecksumError(
                    f"Refusing to extract '{member.filename}': it escapes {destination}."
                )
            bundle.extract(member, destination)
            count += 1
    logger.info("Extracted %d entries from %s", count, archive.name)
    return count


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def write_provenance(spec: DatasetSpec, archive: Path, digest: str) -> Path:
    """Record where a dataset came from, its license, and its checksum."""
    spec.target_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": spec.key,
        "role": spec.role,
        "license": spec.license,
        "source": spec.source,
        "kaggle_ref": spec.kaggle_ref,
        "url": spec.url,
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "sha256": digest,
        "published_checksum": spec.published_checksum,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": spec.notes,
    }
    path = spec.target_dir / "SOURCE.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (spec.target_dir / "CHECKSUMS.txt").write_text(
        f"{digest}  {archive.name}\n", encoding="utf-8"
    )
    return path


def tree_summary(root: Path) -> dict[str, object]:
    """Count files/bytes per top-level folder for a quick sanity report."""
    summary: dict[str, object] = {}
    if not root.exists():
        return summary
    for child in sorted(root.iterdir()):
        if child.is_dir():
            files = [path for path in child.rglob("*") if path.is_file()]
            total_bytes = sum(path.stat().st_size for path in files)
            summary[child.name] = {"files": len(files), "bytes": total_bytes}
        elif child.is_file():
            summary[child.name] = {"files": 1, "bytes": child.stat().st_size}
    return summary


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def shell_equivalent(spec: DatasetSpec) -> str:
    """Return the raw shell command equivalent (shown to the operator)."""
    if spec.source == "kaggle":
        return (
            f"kaggle datasets download -d {spec.kaggle_ref} "
            f"-p {spec.target_dir}  # archive kept for checksum recording"
        )
    return f"curl -L --retry 5 -C - -o {spec.target_dir}/{spec.archive_name} '{spec.url}'"


def plan(spec: DatasetSpec) -> str:
    """Human-readable plan for one dataset."""
    available = free_bytes(RAW_DATA_DIR)
    required = spec.archive_bytes + DOWNLOAD_DISK_MARGIN_BYTES
    return "\n".join(
        [
            f"[{spec.key}] role={spec.role} license={spec.license}",
            f"  archive   : {spec.archive_bytes / 2**30:.2f} GiB "
            f"-> {spec.target_dir / spec.archive_name}",
            f"  checksum  : "
            f"{spec.published_checksum or 'none published (SHA256 recorded locally)'}",
            f"  disk      : {available / 2**30:.1f} GiB free, {required / 2**30:.1f} GiB required",
            f"  command   : {shell_equivalent(spec)}",
        ]
    )


def process(spec: DatasetSpec, url_override: str | None = None, keep_archive: bool = True) -> Path:
    """Download, verify, extract, and record provenance for one dataset."""
    spec.target_dir.mkdir(parents=True, exist_ok=True)
    require_free_space(spec.target_dir, spec.archive_bytes)

    archive = spec.target_dir / spec.archive_name
    if archive.is_file() and archive.stat().st_size == spec.archive_bytes:
        logger.info("Archive already present: %s", archive)
    elif spec.source == "kaggle":
        archive = download_kaggle(spec.kaggle_ref, spec.target_dir)
    else:
        url = url_override or spec.url
        if not url:
            raise DatasetAccessError(f"No URL for {spec.key}")
        archive = download_url_parallel(url, archive, spec.archive_bytes)

    verify_published_checksum(archive, spec.published_checksum)
    digest = file_digest(archive, "sha256")
    write_provenance(spec, archive, digest)

    extract_root = spec.target_dir / "extracted"
    already_extracted = extract_root.exists() and any(extract_root.iterdir())
    if already_extracted:
        logger.info("Extraction target already populated: %s", extract_root)
    else:
        safe_extract(archive, extract_root)

    if not keep_archive:
        archive.unlink(missing_ok=True)
    return extract_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download DeepShield datasets")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASETS),
        help="Dataset key (repeatable).",
    )
    parser.add_argument("--all", action="store_true", help="Download every dataset.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan only.")
    parser.add_argument(
        "--url-override",
        action="append",
        default=[],
        metavar="KEY=URL",
        help="Override the download URL for a dataset (used for form-gated files).",
    )
    parser.add_argument("--keep-archive", action="store_true", default=True)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    keys: list[str] = []
    if args.all:
        keys = [key for key, spec in DATASETS.items() if not spec.requires_manual_form]
    keys.extend(args.dataset or [])
    if not keys:
        parser.error("choose --dataset or --all")

    overrides = dict(item.split("=", 1) for item in args.url_override)
    selected = [DATASETS[key] for key in dict.fromkeys(keys)]

    for spec in selected:
        print(plan(spec))
    if args.dry_run:
        return 0

    for spec in selected:
        if spec.requires_manual_form and spec.key not in overrides:
            print(f"SKIP {spec.key}: needs a manual web form (see notes).")
            continue
        try:
            root = process(spec, url_override=overrides.get(spec.key))
        except (DatasetAccessError, DiskSpaceError, ChecksumError) as exc:
            logger.error("%s failed: %s", spec.key, exc)
            return 1
        print(f"{spec.key} ready at {root}")
        for name, info in tree_summary(root).items():
            print(f"  {name}: {info['files']} files, {int(info['bytes']) / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
