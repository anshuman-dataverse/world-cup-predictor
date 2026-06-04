"""World Cup Match Predictor & Analyst — Streamlit app.

Run with:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="World Cup Predictor & Analyst",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Bridge secrets + first-boot data download. MUST happen before any worldcup imports
# that try to read data/raw or data/chroma.
from app.bootstrap import ensure_data_ready  # noqa: E402
ensure_data_ready()

from app import theme  # noqa: E402
from app.components import calibration as calibration_tab  # noqa: E402
from app.components import chat as chat_tab  # noqa: E402
from app.components import h2h as h2h_tab  # noqa: E402
from app.components import simulator as simulator_tab  # noqa: E402

theme.inject_theme()
theme.show_loader(duration_s=1.6)

# ---------- live data for ticker + stats ----------
from worldcup.data.load import load_manifest, load_matches, world_cup_matches  # noqa: E402


@st.cache_data(show_spinner=False)
def _ticker_items():
    df = load_matches()
    return theme.recent_world_cup_results(df, n=24)


@st.cache_data(show_spinner=False)
def _ribbon_stats() -> list[tuple[str, str, str, str]]:
    try:
        m = load_manifest()
        rows_m = f"{m['sources'][0]['rows']:,}"
    except Exception:
        rows_m = "—"
    try:
        df = load_matches()
        wc = world_cup_matches(df)
        n_played = f"{len(df):,}"
        n_wc = f"{len(wc):,}"
        latest = df["date"].max().strftime("%Y")
        first = df["date"].min().strftime("%Y")
        span = f"{first}–{latest}"
    except Exception:
        n_played, n_wc, span = "—", "—", "—"
    return [
        (n_played,   "Played matches",    f"International, {span}",  theme.TOKENS["pitch"]),
        (n_wc,       "World Cup matches", "1930 → 2022",             theme.TOKENS["accent"]),
        ("8",        "LangChain tools",   "Tool-calling agent",      theme.TOKENS["primary"]),
        ("34 / 34",  "Tests passing",     "Incl. no-leakage proof",  "#A78BFA"),
    ]


# ---------- top-of-page broadcast ----------
theme.live_ticker(_ticker_items())

theme.stadium_hero(
    title_html='Beat <span class="accent">Paul</span><br/>the Octopus.',
    lede=(
        "An Elo + Poisson (Dixon-Coles) engine, calibrated across four World Cups, "
        "wrapped in a LangChain analyst that cites every match row it uses. "
        "Math computes the numbers — the LLM only writes the words."
    ),
    stats=_ribbon_stats(),
)

# ---------- tabs ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "Booth",
    "Matchday",
    "Bracket Sim",
    "Calibration",
])

with tab1:
    chat_tab.render()
with tab2:
    h2h_tab.render()
with tab3:
    simulator_tab.render()
with tab4:
    calibration_tab.render()

# ---------- footer disclaimer (subtle, not in-your-face) ----------
theme.disclaimer(
    "<b>Educational only</b> — not professional sports-analytics or betting advice. "
    "The model knows results only: no injuries, lineups, weather, or tactics."
)
