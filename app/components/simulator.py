"""Tournament Monte Carlo simulator tab — broadcast layout."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app import theme
from worldcup.config import MC_DEFAULT_SIMS
from worldcup.data.load import load_matches
from worldcup.model.monte_carlo import simulate_from_df
from worldcup.reproduce import WC_2022_TEAMS


def render() -> None:
    theme.section("Bracket Simulator", tag="Monte Carlo · 10,000 brackets · Seed 42")

    df = load_matches()
    default_teams = "\n".join(WC_2022_TEAMS)
    left, right = st.columns([1, 1.4])

    with left:
        team_input = st.text_area("Teams (one per line)", value=default_teams, height=300)
        teams = [t.strip() for t in team_input.splitlines() if t.strip()]
        as_of = st.date_input("Ratings as of", value=pd.Timestamp("2022-11-20").date())
        n_sims = st.number_input(
            "Simulations", min_value=500, max_value=50_000, value=MC_DEFAULT_SIMS, step=500
        )
        run = st.button("Run simulation", type="primary", use_container_width=True)

    with right:
        if not run:
            st.markdown(
                f"""
                <div class="wc-card" style="min-height: 380px; display:flex; align-items:center; justify-content:center; text-align:center;">
                  <div>
                    <div style="font-size:52px;">🏆</div>
                    <h4 style="margin-top:10px;">Ready when you are</h4>
                    <div class="sub">Configure teams + date on the left, then hit Run.<br/>
                    Default {MC_DEFAULT_SIMS:,} sims, seed 42.</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            with st.spinner(f"Running {n_sims:,} simulations…"):
                tr = simulate_from_df(df, teams, as_of, n_sims=int(n_sims))

            rows = sorted(tr.champion_probs.items(), key=lambda kv: -kv[1])
            top = rows[0]
            st.markdown(
                f"""
                <div class="wc-card" style="background: linear-gradient(135deg, rgba(245,158,11,0.10), rgba(34,197,94,0.04)); border-color: rgba(245,158,11,0.30);">
                  <h4>Most likely champion · {tr.sims:,} sims</h4>
                  <div class="big" style="color:#F59E0B;">{top[0]}</div>
                  <div class="sub">{top[1] * 100:.1f}% championship probability</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            out = pd.DataFrame(rows, columns=["team", "champion_prob"]).head(16)
            out["pct"] = out["champion_prob"] * 100
            fig = px.bar(
                out, x="pct", y="team", orientation="h",
                labels={"pct": "Champion probability (%)", "team": ""},
                color="pct",
                color_continuous_scale=[
                    [0.0, theme.TOKENS["pitch_dark"]],
                    [0.5, theme.TOKENS["pitch"]],
                    [1.0, theme.TOKENS["accent"]],
                ],
            )
            fig.update_traces(hovertemplate="<b>%{y}</b><br>%{x:.2f}%<extra></extra>")
            fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False, height=520)
            theme.apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

    if run:
        theme.section("Top 8 finalist probabilities")
        finals = sorted(tr.finalist_probs.items(), key=lambda kv: -kv[1])[:8]
        df_fin = pd.DataFrame(finals, columns=["team", "finalist_prob"])
        df_fin["finalist_prob"] = (df_fin["finalist_prob"] * 100).round(2)
        st.dataframe(df_fin, use_container_width=True, hide_index=True)
