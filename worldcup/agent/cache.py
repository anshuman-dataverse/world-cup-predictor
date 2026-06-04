"""Wire LangChain's SQLite cache so LLM calls are deterministic on repeat."""
from __future__ import annotations

from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache

from worldcup.config import LANGCHAIN_CACHE_PATH

_cache_installed = False


def install_llm_cache() -> None:
    """Idempotent. Safe to call multiple times."""
    global _cache_installed
    if _cache_installed:
        return
    set_llm_cache(SQLiteCache(database_path=str(LANGCHAIN_CACHE_PATH)))
    _cache_installed = True


__all__ = ["install_llm_cache"]
