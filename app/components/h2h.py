"""Matchday tab — broadcast VS card + scoreboard W/D/L + flowing layout."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import theme
from worldcup.data.load import load_matches
from worldcup.features.elo import compute_ratings, team_rating
from worldcup.features.h2h import h2h_summary
from worldcup.model.predictor import predict_match
from worldcup.tools.synthesis_tool import synthesis_tool


@st.cache_data(show_spinner=False)
def _team_options() -> list[str]:
    df = load_matches()
    return sorted(set(df["home_team"]).union(df["away_team"]))


def render() -> None:
    df = load_matches()
    teams = _team_options()

    theme.section("Set the fixture", tag="Pick teams · Choose date · Run prediction")

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        home = st.selectbox("First team", teams,
                            index=teams.index("Argentina") if "Argentina" in teams else 0,
                            key="h2h_home")
    with c2:
        away = st.selectbox("Second team", teams,
                            index=teams.index("France") if "France" in teams else 1,
                            key="h2h_away")
    with c3:
        as_of = st.date_input("Kick-off date", value=pd.Timestamp("2022-12-18").date(),
                              help="Ratings use only matches strictly before this date.")
        neutral = st.checkbox("Neutral venue", value=True)

    theme.section("The Matchup", tag="TV graphic")
    theme.vs_card(
        home, away,
        as_of=as_of.strftime("%d %b %Y").upper(),
        neutral=neutral,
        home_tone=theme.team_tone(home),
        away_tone=theme.team_tone(away),
    )

    with st.expander("📐  What-if Elo overlay  ·  shift either team's rating live"):
        o1, o2 = st.columns(2)
        with o1:
            bump_home = st.slider(f"Δ Elo for {home}", -200, 200, 0)
        with o2:
            bump_away = st.slider(f"Δ Elo for {away}", -200, 200, 0)

    as_of_ts = pd.Timestamp(as_of)
    base_ratings = compute_ratings(df, as_of_ts)
    overlay = dict(base_ratings)
    overlay[home] = team_rating(base_ratings, home) + bump_home
    overlay[away] = team_rating(base_ratings, away) + bump_away
    pred = predict_match(df, home, away, as_of_ts, neutral=neutral, ratings=overlay)

    theme.section("The Board", tag="Win · Draw · Loss")
    theme.wdl_board(home, away, pred.p_home, pred.p_draw, pred.p_away)

    elo_gap = pred.rating_home - pred.rating_away
    spread = max(pred.p_home, pred.p_draw, pred.p_away) - min(pred.p_home, pred.p_draw, pred.p_away)
    conf_band = "Low" if spread < 0.10 else ("Medium" if spread < 0.25 else "High")

    st.markdown("")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(theme.stat_card("Elo rating",
                                    f"{pred.rating_home:.0f}  ·  {pred.rating_away:.0f}",
                                    f"Gap {elo_gap:+.0f} for {home}" if elo_gap > 0 else f"Gap {-elo_gap:.0f} for {away}"),
                    unsafe_allow_html=True)
    with b2:
        st.markdown(theme.stat_card("Expected goals",
                                    f"{pred.lam_home:.2f} – {pred.lam_away:.2f}",
                                    "Dixon-Coles low-score correction applied"),
                    unsafe_allow_html=True)
    with b3:
        st.markdown(theme.stat_card("Confidence band",
                                    conf_band,
                                    f"Spread {spread:.2f}"),
                    unsafe_allow_html=True)

    theme.section("Likely scorelines", tag="Top of the Dixon-Coles grid")
    theme.scoreline_pills(home, away, pred.top_scorelines[:6])

    theme.section("Head-to-head & Analyst", tag="History · Synthesis")
    left, right = st.columns([1, 1])
    with left:
        h2h = h2h_summary(df, home, away, as_of_ts).to_dict()
        if h2h["matches"] == 0:
            st.info("These teams have never met before this date.")
        else:
            st.markdown(
                f"""
                <div class="wc-card">
                  <h4>Head-to-head record</h4>
                  <div class="big">{h2h['matches']}<span style="font-size:14px;font-weight:500;color:#93A6C7;margin-left:8px;font-family:Fira Sans;"> meetings</span></div>
                  <div style="display:flex; gap: 26px; margin-top: 14px;">
                    <div><div style="font-size:11px;color:#5E739A;letter-spacing:.14em;text-transform:uppercase;font-weight:700;">{home}</div>
                      <div style="font-family:'Bebas Neue';font-size:30px;color:#22C55E;letter-spacing:.02em;">{h2h['a_wins']}</div></div>
                    <div><div style="font-size:11px;color:#5E739A;letter-spacing:.14em;text-transform:uppercase;font-weight:700;">Draws</div>
                      <div style="font-family:'Bebas Neue';font-size:30px;color:#94A3B8;letter-spacing:.02em;">{h2h['draws']}</div></div>
                    <div><div style="font-size:11px;color:#5E739A;letter-spacing:.14em;text-transform:uppercase;font-weight:700;">{away}</div>
                      <div style="font-family:'Bebas Neue';font-size:30px;color:#F59E0B;letter-spacing:.02em;">{h2h['b_wins']}</div></div>
                  </div>
                  <div class="sub" style="margin-top:14px;">Goals: <span class="mono">{h2h['goals_a']}–{h2h['goals_b']}</span></div>
                  <div class="sub">Last meeting: <span class="mono">{h2h['last_meeting']}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        if st.button("Generate match preview", type="primary", use_container_width=True):
            with st.spinner("Calling the booth…"):
                result = synthesis_tool.invoke({
                    "home": home, "away": away,
                    "as_of_date": as_of_ts.date().isoformat(),
                    "neutral": neutral,
                })
            p = result["prediction"]
            st.markdown(
                f"""
                <div class="wc-card">
                  <h4>★ Pick · {p['confidence_band'].title()} confidence</h4>
                  <div style="font-size:15px; line-height:1.65;">{p['rationale']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Limitations**")
            for lim in p["limitations"]:
                st.markdown(f"- {lim}")
            if p["evidence"]:
                st.markdown("**Evidence cited**")
                for e in p["evidence"]:
                    st.caption(f"[match_id={e['match_id']}] {e['summary']}")
            if result.get("fallback"):
                st.caption("⚠️ Deterministic fallback (no LLM key).")
        else:
            st.markdown(
                """
                <div class="wc-card" style="min-height: 180px; display:flex; align-items:center; justify-content:center; text-align:center;">
                  <div>
                    <div style="font-size:38px;">🎙️</div>
                    <h4 style="margin-top:8px;">Ready when you are</h4>
                    <div class="sub">Hit "Generate match preview" for the analyst's grounded synthesis.</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
