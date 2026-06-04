"""First-boot bootstrap for the Streamlit app.

Streamlit Community Cloud clones the repo into a fresh container — `data/raw/`,
`data/processed/`, and `data/chroma/` are all gitignored, so they don't exist
when the app starts. This module ensures everything is in place before any
component tries to load matches.

Also bridges Streamlit's `st.secrets` into `os.environ` so we don't have to
plumb a separate config path for cloud vs local.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st


_SECRET_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "WC_LLM_PROVIDER",
    "WC_OPENAI_MODEL",
    "WC_ANTHROPIC_MODEL",
    "WC_LLM_TEMPERATURE",
)


def _bridge_secrets() -> None:
    """Copy Streamlit secrets into env so worldcup.config picks them up."""
    try:
        secrets = st.secrets
    except Exception:
        return
    for k in _SECRET_KEYS:
        if k in secrets and not os.environ.get(k):
            os.environ[k] = str(secrets[k])


@st.cache_resource(show_spinner=False)
def ensure_data_ready() -> dict:
    """Idempotent first-boot setup.

    1. Bridge Streamlit secrets into env.
    2. Download martj42 CSV if `data/raw/results.csv` is missing.
    3. Load + cache the parquet (auto-built by load.py if missing).
    4. Build the Chroma index if empty.

    Returns a small status dict for diagnostics.
    """
    _bridge_secrets()

    from worldcup.config import RESULTS_RAW_PATH, ensure_dirs
    ensure_dirs()

    status = {"raw_downloaded": False, "parquet_built": False, "chroma_built": False}

    if not RESULTS_RAW_PATH.exists():
        status_label = "First boot: downloading match data (~3.7 MB)…"
        with st.spinner(status_label):
            from worldcup.data.download import download_all
            download_all()
        status["raw_downloaded"] = True

    from worldcup.data.load import load_matches
    parquet_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "matches.parquet"
    if not parquet_path.exists():
        with st.spinner("Validating + caching matches…"):
            load_matches(force_rebuild=True)
        status["parquet_built"] = True

    # Chroma index — best-effort. If it fails (e.g. chromadb native-dep issues on
    # an unsupported Python version) we leave RAG running in structured-only mode
    # so the rest of the app stays usable.
    status["chroma_error"] = None
    if os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"):
        try:
            from worldcup.rag.indexer import build_index, load_index
            try:
                store = load_index()
                needs_build = store._collection.count() == 0
            except Exception:
                needs_build = True
            if needs_build:
                with st.spinner("Building the match-history vector index…"):
                    build_index(rebuild=True)
                status["chroma_built"] = True
        except Exception as e:  # noqa: BLE001
            status["chroma_error"] = f"{type(e).__name__}: {e}"
            st.warning(
                "Vector search is unavailable on this container "
                f"({status['chroma_error']}). The app will use structured lookups only — "
                "team-specific questions still work; broad semantic queries may be limited."
            )

    return status


__all__ = ["ensure_data_ready"]
