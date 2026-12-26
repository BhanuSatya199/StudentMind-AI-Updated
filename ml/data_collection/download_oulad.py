"""Download and verify the official Open University Learning Analytics Dataset (OULAD).

Source:
    The Open University, Knowledge Media Institute (KMi)
    Landing page: https://analyse.kmi.open.ac.uk/open_dataset
    Repository:   https://doi.org/10.6084/m9.figshare.5081998
    License:      CC-BY 4.0
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

# Support both module execution (`python -m ml.data_collection.download_oulad`)
# and direct script execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    OULAD_ARCHIVE_NAME,
    OULAD_DOI,
    OULAD_FIGSHARE_API,
    OULAD_LANDING_URL,
    RAW_DATA_DIR,
    REPORTS_DIR,
    REQUIRED_OULAD_FILES,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

FALLBACK_DOWNLOAD_URLS = [
    "https://analyse.kmi.open.ac.uk/open_dataset/download",
    "https://ndownloader.figshare.com/articles/5081998/versions/1",
]


def _md5_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_figshare_file_info() -> Optional[Dict[str, object]]:
    """Query the official Figshare API for the OULAD archive URL and checksum."""
    try:
        resp = requests.get(OULAD_FIGSHARE_API, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        files = payload.get("files", [])
        for entry in files:
            if str(entry.get("name", "")).lower().endswith(".zip"):
                return {
                    "name": entry.get("name", OULAD_ARCHIVE_NAME),
                    "download_url": entry.get("download_url"),
                    "size": entry.get("size"),
                    "md5": entry.get("computed_md5"),
                    "source": "figshare_api",
                }
        if files:
            first = files[0]
            return {
                "name": first.get("name", OULAD_ARCHIVE_NAME),
                "download_url": first.get("download_url"),
                "size": first.get("size"),
                "md5": first.get("computed_md5"),
                "source": "figshare_api",
            }
    except Exception as exc:
        logger.warning("Could not query Figshare API (%s). Will try fallback URLs.", exc)
    return None


def _stream_download(url: str, destination: Path) -> Tuple[int, str]:
    """Stream download a file with progress logging and return (bytes, md5)."""
    logger.info("Downloading OULAD archive from: %s", url)
    headers = {"User-Agent": "StudentMindAI-ResearchDownloader/1.0"}
    temp_path = destination.with_suffix(".part")
    digest = hashlib.md5()
    total_bytes = 0

    with requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as resp:
        resp.raise_for_status()
        expected = int(resp.headers.get("Content-Length", 0) or 0)
        last_pct = -1
        with temp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                digest.update(chunk)
                total_bytes += len(chunk)
                if expected > 0:
                    pct = int((total_bytes / expected) * 100)
                    if pct >= last_pct + 20 or pct == 100:
                        logger.info("  Progress: %d%% (%.1f / %.1f MB)", pct, total_bytes / 1e6, expected / 1e6)
                        last_pct = pct

    if total_bytes < 10_000_000:
        # OULAD zip is ~44 MB; tiny response likely means HTML error page or redirect notice.
        temp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded file from {url} is unexpectedly small ({total_bytes} bytes). "
            "Expected official OULAD archive (~44 MB)."
        )

    temp_path.replace(destination)
    return total_bytes, digest.hexdigest()


def verify_raw_files(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, object]:
    """Verify all 7 required OULAD CSV files exist and are non-empty."""
    status: Dict[str, object] = {
        "raw_dir": str(raw_dir),
        "all_present": True,
        "files": {},
        "missing": [],
    }
    for filename in REQUIRED_OULAD_FILES:
        file_path = raw_dir / filename
        if not file_path.exists() or file_path.stat().st_size == 0:
            status["all_present"] = False
            status["missing"].append(filename)  # type: ignore[union-attr]
            status["files"][filename] = {"present": False, "size_bytes": 0}  # type: ignore[index]
        else:
            with file_path.open("r", encoding="utf-8", errors="replace") as fh:
                header = fh.readline().strip()
            status["files"][filename] = {  # type: ignore[index]
                "present": True,
                "size_bytes": file_path.stat().st_size,
                "size_mb": round(file_path.stat().st_size / (1024 * 1024), 3),
                "header": header,
            }
    return status


def extract_oulad_archive(archive_path: Path, raw_dir: Path = RAW_DATA_DIR) -> List[str]:
    """Extract required OULAD CSVs from archive (flattening any nested directory)."""
    extracted: List[str] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if member_name in REQUIRED_OULAD_FILES:
                target = raw_dir / member_name
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
                extracted.append(member_name)
                logger.info("Extracted %s (%.2f MB)", member_name, target.stat().st_size / (1024 * 1024))
    return extracted


def download_and_verify(force: bool = False) -> Dict[str, object]:
    """Download OULAD if missing (or force=True), extract CSVs, and verify integrity."""
    ensure_directories()

    existing_status = verify_raw_files(RAW_DATA_DIR)
    if existing_status["all_present"] and not force:
        logger.info("All 7 official OULAD CSV files are already present and verified.")
        return existing_status

    archive_path = RAW_DATA_DIR / OULAD_ARCHIVE_NAME
    download_meta: Dict[str, object] = {
        "doi": OULAD_DOI,
        "landing_page": OULAD_LANDING_URL,
        "source_url": None,
        "downloaded_bytes": None,
        "md5": None,
        "md5_verified": None,
    }

    if not archive_path.exists() or force:
        candidates: List[Tuple[str, Optional[str]]] = []
        figshare_info = _resolve_figshare_file_info()
        if figshare_info and figshare_info.get("download_url"):
            candidates.append((str(figshare_info["download_url"]), figshare_info.get("md5")))  # type: ignore[arg-type]
        for fallback_url in FALLBACK_DOWNLOAD_URLS:
            candidates.append((fallback_url, None))

        last_error: Optional[Exception] = None
        for url, expected_md5 in candidates:
            try:
                size_bytes, actual_md5 = _stream_download(url, archive_path)
                download_meta["source_url"] = url
                download_meta["downloaded_bytes"] = size_bytes
                download_meta["md5"] = actual_md5
                if expected_md5:
                    if actual_md5.lower() != expected_md5.lower():
                        archive_path.unlink(missing_ok=True)
                        raise ValueError(
                            f"MD5 mismatch for {url}: expected {expected_md5}, got {actual_md5}"
                        )
                    download_meta["md5_verified"] = True
                    logger.info("MD5 checksum verified: %s", actual_md5)
                else:
                    download_meta["md5_verified"] = "not_provided_by_mirror"
                break
            except Exception as exc:
                last_error = exc
                logger.warning("Download attempt failed for %s: %s", url, exc)
        else:
            raise RuntimeError(
                "Failed to download the official OULAD dataset from all known sources. "
                f"Last error: {last_error}\n"
                f"Manual download: visit {OULAD_LANDING_URL} or https://doi.org/{OULAD_DOI}, "
                f"download '{OULAD_ARCHIVE_NAME}', place it in '{RAW_DATA_DIR}', and re-run."
            )
    else:
        download_meta["source_url"] = "local_archive"
        download_meta["downloaded_bytes"] = archive_path.stat().st_size
        download_meta["md5"] = _md5_of_file(archive_path)
        download_meta["md5_verified"] = "local_file"
        logger.info("Using existing archive: %s", archive_path)

    extracted = extract_oulad_archive(archive_path, RAW_DATA_DIR)
    logger.info("Extracted %d/%d required CSV files.", len(extracted), len(REQUIRED_OULAD_FILES))

    verification = verify_raw_files(RAW_DATA_DIR)
    verification["download_metadata"] = download_meta

    report_path = REPORTS_DIR / "dataset_verification.json"
    report_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    logger.info("Saved verification report to %s", report_path)

    if not verification["all_present"]:
        raise RuntimeError(
            f"OULAD extraction incomplete. Missing files: {verification['missing']}"
        )

    return verification


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    result = download_and_verify(force=force_flag)
    print(json.dumps({"all_present": result["all_present"], "files": list(result["files"].keys())}, indent=2))
