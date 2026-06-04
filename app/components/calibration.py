"""Calibration & backtest tab — broadcast scorecard."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import theme
from worldcup.config import BACKTEST_WORLD_CUPS
from worldcup.eval.backtest import run_backtest
from worldcup.model.calibration import reliability_data


@st.cache_data(show_spinner=True)
def _run(years_tuple):
    return run_backtest(years=list(years_tuple), verbose=False)


def render() -> None:
    theme.section("Backtest & Calibration", tag="Walk-forward · No leakage · Brier · ECE")

    years = st.multiselect(
        "World Cup years",
        [1998, 2002, 2006, 2010, 2014, 2018, 2022],
        default=list(BACKTEST_WORLD_CUPS),
    )
    run = st.button("Run backtest", type="primary")
    if not run or not years:
        if not years:
            st.info("Pick at least one year.")
        return

    result = _run(tuple(sorted(years)))
    lb = result.leaderboard()
    ours = lb[lb["name"] == "model_dc_elo"].iloc[0]
    paul = lb[lb["name"] == "paul_the_octopus"].iloc[0]
    paul_sim = result.paul_simulation

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(theme.stat_card("Matches scored", f"{len(result.rows)}",
                                    f"WCs: {', '.join(map(str, sorted(years)))}"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(theme.stat_card("Our Brier", f"{ours['brier']:.3f}",
                                    f"vs Paul {paul['brier']:.3f} · lower is better"),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(theme.stat_card("Top-1 accuracy", f"{ours['accuracy'] * 100:.1f}%",
                                    f"vs Paul {paul['accuracy'] * 100:.1f}%"),
                    unsafe_allow_html=True)
    with c4:
        ratio = paul_sim["model_8_of_8_rate"] / max(paul_sim["paul_8_of_8_rate"], 1e-6)
        st.markdown(theme.stat_card("8/8 streak edge", f"{ratio:.1f}×",
                                    f"Paul {paul_sim['paul_8_of_8_rate'] * 100:.2f}%  →  Us {paul_sim['model_8_of_8_rate'] * 100:.2f}%"),
                    unsafe_allow_html=True)

    theme.section("Leaderboard", tag="Brier score · Lower is better")

    col_chart, col_paul = st.columns([1.5, 1])
    with col_chart:
        lb_sorted = lb.sort_values("brier")
        pretty = {
            "model_dc_elo": "Our model (Elo + DC)",
            "elo_only": "Elo-only",
            "always_favorite": "Always favorite",
            "random": "Random",
            "paul_the_octopus": "Paul the Octopus",
        }
        lb_sorted["display"] = lb_sorted["name"].map(pretty).fillna(lb_sorted["name"])
        colors = ["#F59E0B" if n == "model_dc_elo" else theme.TOKENS["primary"] for n in lb_sorted["name"]]
        fig = go.Figure(go.Bar(
            x=lb_sorted["brier"], y=lb_sorted["display"], orientation="h",
            marker=dict(color=colors),
            hovertemplate="<b>%{y}</b><br>Brier: %{x:.4f}<extra></extra>",
        ))
        fig.update_layout(yaxis=dict(autorange="reversed"), height=320)
        theme.apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col_paul:
        st.markdown(
            f"""
            <div class="wc-card" style="background: linear-gradient(135deg, rgba(245,158,11,0.12), rgba(34,197,94,0.04)); border-color: rgba(245,158,11,0.30);">
              <h4>Beating Paul</h4>
              <div style="font-size:13px;color:#93A6C7;">In <b>{paul_sim['trials']:,}</b> random samples of 8 matches…</div>
              <div style="margin-top:14px;display:flex; gap:24px; align-items:baseline;">
                <div>
                  <div style="font-size:11px;letter-spacing:.14em;color:#5E739A;text-transform:uppercase;font-weight:700;">Paul 8/8</div>
                  <div class="big" style="color:#94A3B8;">{paul_sim['paul_8_of_8_rate'] * 100:.2f}%</div>
                </div>
                <div style="opacity:0.4; font-size:18px;">vs</div>
                <div>
                  <div style="font-size:11px;letter-spacing:.14em;color:#5E739A;text-transform:uppercase;font-weight:700;">Our 8/8</div>
                  <div class="big" style="color:#F59E0B;">{paul_sim['model_8_of_8_rate'] * 100:.2f}%</div>
                </div>
              </div>
              <div class="sub" style="margin-top:12px;">{ratio:.1f}× more likely to nail a perfect 8/8 streak than a coin flipper.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    theme.section("Reliability diagram", tag="Calibration · ECE = Expected Calibration Error")
    probs, outs = result.model_probs_outcomes("model_dc_elo")
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == outs).astype(int)
    rel = reliability_data(conf, correct, n_bins=10)
    df_rel = pd.DataFrame({
        "Mean predicted confidence": rel["mean_pred"],
        "Observed accuracy": rel["obs_freq"],
        "count": rel["counts"],
    })
    df_rel = df_rel[df_rel["count"] > 0]

    fig2 = go.Figure()
    fig2.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                   line=dict(color=theme.TOKENS["border"], width=1, dash="dash"))
    fig2.add_trace(go.Scatter(
        x=df_rel["Mean predicted confidence"],
        y=df_rel["Observed accuracy"],
        mode="markers",
        marker=dict(size=[max(8, c / 3) for c in df_rel["count"]],
                    color=theme.TOKENS["accent"],
                    line=dict(color=theme.TOKENS["accent_dim"], width=1)),
        hovertemplate="Confidence: %{x:.2f}<br>Accuracy: %{y:.2f}<br>Count: %{customdata}<extra></extra>",
        customdata=df_rel["count"],
        showlegend=False,
    ))
    fig2.update_xaxes(range=[0, 1], title="Mean predicted confidence")
    fig2.update_yaxes(range=[0, 1], title="Observed accuracy")
    fig2.update_layout(height=420)
    theme.apply_plotly_theme(fig2)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(f"Expected Calibration Error · **{rel['ece']:.3f}** "
               f"(lower is better — perfectly calibrated = 0)")

    with st.expander("Show full leaderboard table"):
        st.dataframe(lb, use_container_width=True, hide_index=True)
