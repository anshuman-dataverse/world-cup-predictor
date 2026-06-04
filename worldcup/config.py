"""Centralized paths, env loading, and constants.

All other modules import paths/constants from here so the layout is single-sourced.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma"
MANIFEST_PATH = DATA_DIR / "manifest.json"

RESULTS_RAW_PATH = RAW_DIR / "results.csv"
MATCHES_PARQUET = PROCESSED_DIR / "matches.parquet"

LANGCHAIN_CACHE_PATH = REPO_ROOT / ".langchain.db"
USER_PROFILE_PATH = REPO_ROOT / "data" / "user_profile.json"

# Source: martj42 International football results (raw GitHub CSV, no auth).
# Pinned URL — recorded in manifest.json on every download.
RESULTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)

# Backtest scope (per design decision).
BACKTEST_WORLD_CUPS = (2010, 2014, 2018, 2022)

# Modeling constants.
ELO_K = 30.0
ELO_INIT = 1500.0
ELO_HOME_ADVANTAGE = 65.0  # rating points for actual host/home team
DIXON_COLES_RHO = -0.15    # low-score correction parameter
MAX_GOALS = 8              # scoreline grid cap

# Monte Carlo.
MC_DEFAULT_SIMS = 10_000
MC_SEED = 42

# LLM defaults — OpenAI per design decision; Anthropic via factory fallback.
LLM_PROVIDER = os.getenv("WC_LLM_PROVIDER", "openai").lower()
OPENAI_MODEL = os.getenv("WC_OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.getenv("WC_ANTHROPIC_MODEL", "claude-haiku-4-5")
LLM_TEMPERATURE = float(os.getenv("WC_LLM_TEMPERATURE", "0"))


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def has_anthropic_key() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def ensure_dirs() -> None:
    """Create any missing data directories. Idempotent."""
    for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, CHROMA_DIR):
        d.mkdir(parents=True, exist_ok=True)
