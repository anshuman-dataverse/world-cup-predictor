"""Download raw match data, hash it, and write data/manifest.json.

The manifest is the contract — it records source URL, download timestamp, row count,
and SHA256 so the rest of the pipeline can verify reproducibility.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

from worldcup.config import MANIFEST_PATH, RAW_DIR, RESULTS_RAW_PATH, ensure_dirs
from worldcup.data.sources import MARTJ42_RESULTS, DataSource


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _row_count(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f) - 1  # minus header


def download_source(source: DataSource, dest: Path, *, timeout: int = 60) -> dict:
    """Download `source` to `dest`. Returns a manifest entry dict."""
    ensure_dirs()
    response = requests.get(source.url, timeout=timeout)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return {
        "name": source.name,
        "url": source.url,
        "local_path": str(dest.relative_to(dest.parent.parent.parent)),
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": dest.stat().st_size,
        "rows": _row_count(dest),
        "sha256": _sha256(dest),
        "expected_columns": list(source.expected_columns),
        "description": source.description,
    }


def write_manifest(entries: list[dict]) -> Path:
    """Write manifest.json with the supplied entries."""
    ensure_dirs()
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return MANIFEST_PATH


def download_all() -> dict:
    """Download every source the project depends on. Returns the manifest dict."""
    entry = download_source(MARTJ42_RESULTS, RESULTS_RAW_PATH)
    write_manifest([entry])
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "sources": [entry]}


__all__ = ["download_source", "write_manifest", "download_all"]
