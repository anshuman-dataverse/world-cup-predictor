"""Chat tab — broadcast booth wired through the LangChain tool-calling agent.

The agent extracts team names + year from natural language and calls
`retrieval_tool` with proper filters. Falls back to raw retrieval when no
LLM key is available.
"""
from __future__ import annotations

import streamlit as st

from app import theme
from worldcup.agent.llm_factory import has_any_llm_key
from worldcup.agent.profile import load_profile, save_profile
from worldcup.rag.retriever import format_for_prompt, hybrid_retrieve

SUGGESTIONS = [
    ("🥅", "What was the score of Brazil 7-1 Germany 2014?"),
    ("🏆", "Tell me about Argentina's road to the 2022 final."),
    ("⚽", "Has Morocco ever beaten Spain in the World Cup?"),
    ("📜", "List all France vs Argentina World Cup meetings."),
]


@st.cache_resource(show_spinner=False)
def _get_agent():
    """Build the tool-calling agent once per session (cached resource)."""
    from worldcup.agent.agent import build_agent
    return build_agent(verbose=False)


def _answer(question: str) -> str:
    """Use the full LangChain agent when a key is set; fall back to bare RAG otherwise."""
    if has_any_llm_key():
        try:
            agent = _get_agent()
            result = agent.chat(question)
            output = result.get("output", "")
            if output.strip():
                return output
        except Exception as e:
            # Don't fail the chat — fall back to raw retrieval below.
            st.warning(f"Agent error: {type(e).__name__}: {e}. Falling back to direct retrieval.")

    # No-key (or agent error) path: direct retrieval over the vector store.
    rows = hybrid_retrieve(question, k_vector=8, k_structured=10)
    if not rows:
        return "I don't have that in the data."
    if not has_any_llm_key():
        bullets = "\n".join(f"- {r.summary} (match_id={r.match_id})" for r in rows[:8])
        return "_No LLM key configured — showing the most relevant rows directly._\n\n" + bullets
    from worldcup.agent.llm_factory import make_llm
    from worldcup.agent.prompts import RAG_QA
    llm = make_llm(temperature=0)
    chain = RAG_QA | llm
    msg = chain.invoke({"context": format_for_prompt(rows), "question": question})
    return getattr(msg, "content", str(msg))


def _submit(question: str) -> None:
    history = st.session_state.setdefault("chat_history", [])
    history.append({"role": "user", "content": question})
    with st.spinner("Calling the booth…"):
        history.append({"role": "assistant", "content": _answer(question)})


def render() -> None:
    theme.section("The Booth", tag="Tool-calling agent · Citations · Refusals")

    theme.booth(
        name="The Analyst",
        subtitle="Ask about any international match since 1872. Every claim cites a match_id. Unknown questions get refused — no fabrication.",
    )

    # Quick-pick chip buttons (real, clickable)
    st.markdown('<div class="wc-quick-label">Quick picks</div>', unsafe_allow_html=True)
    st.markdown('<div class="wc-chip-row-marker"></div>', unsafe_allow_html=True)
    chip_cols = st.columns(2)
    clicked_question: str | None = None
    for i, (icon, text) in enumerate(SUGGESTIONS):
        with chip_cols[i % 2]:
            if st.button(f"{icon}   {text}", key=f"wc_chip_{i}", use_container_width=True):
                clicked_question = text

    profile = load_profile()
    with st.sidebar:
        st.markdown("### Your matchday profile")
        fav = st.text_input("Favorite team", value=profile.favorite_team or "")
        detail = st.selectbox(
            "Detail level",
            ["brief", "balanced", "deep"],
            index=["brief", "balanced", "deep"].index(profile.detail_level),
        )
        if st.button("Save profile", use_container_width=True, type="primary"):
            profile.favorite_team = fav or None
            profile.detail_level = detail  # type: ignore[assignment]
            save_profile(profile)
            st.success("Saved.")
        st.markdown("---")
        if st.button("Clear chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    if clicked_question:
        _submit(clicked_question)

    # History
    history = st.session_state.setdefault("chat_history", [])
    for msg in history:
        with st.chat_message(msg["role"], avatar="🎙️" if msg["role"] == "assistant" else "🧑"):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about a match, a tournament, a head-to-head…")
    if user_input:
        _submit(user_input)
        st.rerun()
