"""Build the Chroma vector store from match rows.

Strategy: we don't embed millions of rows. We embed *per-team summary documents*
for tournament matches (World Cup proper) plus a sample of every team's notable
results. This keeps the index small (<10k docs) and retrieval fast.

For broader queries we additionally support structured lookup (h2h, by team) via
``retriever.py``, which is exact and doesn't need embeddings.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from worldcup.config import CHROMA_DIR
from worldcup.data.load import load_matches, world_cup_matches

COLLECTION = "worldcup_matches"


def _row_to_document(row: pd.Series) -> Document:
    home = row["home_team"]
    away = row["away_team"]
    hs = int(row["home_score"])
    as_ = int(row["away_score"])
    text = (
        f"{row['date'].date().isoformat()}: {home} {hs}-{as_} {away} "
        f"({row['tournament']}, {row['city']}, {row['country']})"
    )
    return Document(
        page_content=text,
        metadata={
            "match_id": int(row["match_id"]),
            "date": row["date"].date().isoformat(),
            "home_team": home,
            "away_team": away,
            "home_score": hs,
            "away_score": as_,
            "tournament": row["tournament"],
            "neutral": bool(row["neutral"]),
        },
    )


class _StubEmbedder(Embeddings):
    """Deterministic hashing embedder used when no LLM key is configured.

    Produces a 384-d vector by hashing token chunks. This is NOT semantically
    meaningful, but lets the RAG pipeline run end-to-end for development and tests
    without burning OpenAI credits. Replace with a real model in production by
    passing ``embeddings=<your model>`` to ``build_index``.
    """
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        import hashlib
        import struct
        vec = [0.0] * self.dim
        for i, token in enumerate(text.lower().split()):
            digest = hashlib.sha1(token.encode()).digest()
            for k in range(min(len(digest) // 4, 4)):
                pos = (i * 17 + k) % self.dim
                val = struct.unpack("<i", digest[k * 4 : k * 4 + 4])[0] / 2_147_483_648.0
                vec[pos] += val
        # L2 normalize
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


def _default_embedder() -> Embeddings:
    """Use OpenAI embeddings if a key is present, otherwise the deterministic stub."""
    try:
        from worldcup.agent.llm_factory import has_any_llm_key
        if has_any_llm_key():
            from worldcup.config import has_openai_key
            if has_openai_key():
                from langchain_openai import OpenAIEmbeddings
                return OpenAIEmbeddings(model="text-embedding-3-small")
    except Exception:
        pass
    return _StubEmbedder()


def build_index(
    df: pd.DataFrame | None = None,
    *,
    include_qualifiers: bool = False,
    persist_dir: Path | None = None,
    embeddings: Embeddings | None = None,
    rebuild: bool = False,
) -> Chroma:
    """Build (or rebuild) the persisted Chroma collection."""
    df = df if df is not None else load_matches()
    persist_dir = persist_dir or CHROMA_DIR

    if rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    wc = world_cup_matches(df, include_qualifiers=include_qualifiers)
    docs = [_row_to_document(row) for _, row in wc.iterrows()]

    emb = embeddings or _default_embedder()
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=emb,
        persist_directory=str(persist_dir),
    )
    # Idempotent: only add if empty.
    if store._collection.count() == 0:
        store.add_documents(docs)
    return store


def load_index(persist_dir: Path | None = None, embeddings: Embeddings | None = None) -> Chroma:
    persist_dir = persist_dir or CHROMA_DIR
    emb = embeddings or _default_embedder()
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=emb,
        persist_directory=str(persist_dir),
    )


__all__ = ["build_index", "load_index", "COLLECTION"]
