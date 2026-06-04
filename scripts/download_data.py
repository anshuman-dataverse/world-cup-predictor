#!/usr/bin/env python
"""Download raw match data and write data/manifest.json.

Usage:
    python scripts/download_data.py
"""
from __future__ import annotations

import sys

from worldcup.config import MANIFEST_PATH, RESULTS_RAW_PATH
from worldcup.data.download import download_all
from worldcup.data.load import load_matches
from worldcup.data.validate import validate_results


def main() -> int:
    print(f"[download] fetching martj42/international_results -> {RESULTS_RAW_PATH}")
    manifest = download_all()
    entry = manifest["sources"][0]
    print(f"[download] rows={entry['rows']:,}  sha256={entry['sha256'][:12]}…  bytes={entry['bytes']:,}")
    print(f"[manifest] wrote {MANIFEST_PATH}")

    print("[validate] checking schema, dtypes, nulls, date range…")
    df = load_matches(force_rebuild=True)
    report = validate_results(df)
    print(report.summary())
    print("[validate] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
