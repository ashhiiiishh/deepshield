"""Repair a partially corrupted zip download using the archive's own CRCs.

The Zenodo copy of Synthbuster is fetched with parallel byte ranges because a
single connection is throttled to ~130 KB/s on this link.  A dropped
connection can leave a few damaged bytes inside the archive even though the
file size is correct.

The zip's central directory holds a CRC32 for every member, so the damage can
be located exactly and the damaged byte ranges re-fetched with HTTP Range
requests.  The repaired archive is finally verified against the publisher's
MD5.

Usage::

    python -m deepshield.scripts.repair_zip --check
    python -m deepshield.scripts.repair_zip --repair
"""

from __future__ import annotations

import argparse
import binascii
import json
import logging
import struct
import time
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from deepshield.config import RAW_DATA_DIR
from deepshield.training.download_data import DATASETS, file_digest

logger = logging.getLogger(__name__)

CHUNK = 8 * 1024 * 1024


def member_data_range(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> tuple[int, int]:
    """Return the ``(start, end)`` byte range of a member's compressed data."""
    with archive.open(info, "r") as handle:
        handle.seek(0)
        # The local header must be parsed to know where the data starts.
        offset = info.header_offset
    return offset, info.compress_size


def local_data_offset(path: Path, info: zipfile.ZipInfo) -> int:
    """Read the local file header and return the offset of the member data."""
    with path.open("rb") as handle:
        handle.seek(info.header_offset)
        header = handle.read(30)
        if len(header) < 30 or header[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header at {info.header_offset}")
        name_length, extra_length = struct.unpack("<HH", header[26:30])
        data_start = info.header_offset + 30 + name_length + extra_length
        if info.compress_size == 0:
            # Stored member with a data descriptor: trust the central directory.
            return data_start
        return data_start


def check_members(path: Path) -> tuple[list[str], int]:
    """Return the names of the members whose CRC does not match."""
    bad: list[str] = []
    total = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            total += 1
            digest = 0
            try:
                with archive.open(info, "r") as handle:
                    while chunk := handle.read(CHUNK):
                        digest = binascii.crc32(chunk, digest)
            except (zipfile.BadZipFile, OSError, EOFError) as exc:
                logger.warning("unreadable member %s: %s", info.filename, exc)
                bad.append(info.filename)
                continue
            if digest & 0xFFFFFFFF != info.CRC:
                bad.append(info.filename)
                logger.warning("corrupt member: %s", info.filename)
    logger.info("checked %d members, %d corrupt", total, len(bad))
    return bad, total


def repair(path: Path, url: str, bad_names: list[str], rounds: int = 3) -> list[str]:
    """Re-download the byte ranges of the corrupt members and patch them in."""
    remaining = set(bad_names)
    for round_index in range(1, rounds + 1):
        if not remaining:
            break
        logger.info("repair round %d: %d member(s) left", round_index, len(remaining))
        with zipfile.ZipFile(path) as archive:
            infos = {info.filename: info for info in archive.infolist()}
            with path.open("r+b") as handle:
                for name in sorted(remaining):
                    info = infos.get(name)
                    if info is None:
                        continue
                    start = local_data_offset(path, info)
                    end = start + info.compress_size - 1
                    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                    try:
                        with urllib.request.urlopen(request, timeout=120) as response:
                            if response.status != 206:
                                logger.warning("no range support (status %s)", response.status)
                                continue
                            payload = response.read()
                    except (OSError, urllib.error.URLError) as exc:
                        logger.warning("range fetch failed for %s: %s", name, exc)
                        continue
                    if len(payload) != info.compress_size:
                        logger.warning(
                            "short range for %s: %d/%d bytes",
                            name,
                            len(payload),
                            info.compress_size,
                        )
                        continue
                    handle.seek(start)
                    handle.write(payload)
        time.sleep(1)
        remaining, _ = check_members(path)
    return remaining


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repair a corrupted zip download")
    parser.add_argument("--dataset", default="synthbuster")
    parser.add_argument("--check", action="store_true", help="Only report the damage")
    parser.add_argument("--repair", action="store_true", help="Re-fetch and patch the damage")
    parser.add_argument("--out", default=None, help="Write a JSON report")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    spec = DATASETS[args.dataset]
    path = RAW_DATA_DIR / args.dataset / spec.archive_name
    if not path.is_file():
        print(f"Archive not found: {path}")
        return 1

    started = time.perf_counter()
    bad, total = check_members(path)
    report: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "archive": str(path),
        "members": total,
        "corrupt_members": len(bad),
        "corrupt_examples": bad[:20],
        "repaired": False,
    }

    if bad and args.repair:
        remaining = repair(path, spec.url or "", bad)
        report["repaired"] = not remaining
        report["remaining_corrupt"] = len(remaining)
        report["remaining_examples"] = remaining[:20]
        if not remaining:
            digest = file_digest(path, "md5")
            published = (spec.published_checksum or "").split(":")[-1]
            report["md5"] = digest
            report["md5_matches_published"] = bool(published) and digest == published

    report["seconds"] = time.perf_counter() - started
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["corrupt_members"] == 0 or report.get("repaired") else 1


if __name__ == "__main__":
    raise SystemExit(main())
