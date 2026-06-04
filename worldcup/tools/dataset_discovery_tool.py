"""Tool: resolve + validate the data source, return the manifest entry."""
from __future__ import annotations

from langchain_core.tools import tool

from worldcup.data.load import load_manifest


@tool("dataset_discovery_tool", return_direct=False)
def dataset_discovery_tool() -> dict:
    """Return the data-source manifest (URL, downloaded_at, rows, sha256).

    Use this when the user asks where the data came from, or to verify the
    current dataset version.
    """
    try:
        m = load_manifest()
        return {"ok": True, "manifest": m}
    except FileNotFoundError as e:
        return {"ok": False, "error": str(e)}
