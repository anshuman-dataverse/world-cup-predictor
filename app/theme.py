"""Football-broadcast aesthetic — stadium hero, live ticker, layered sections.

Design intent: feel like a sports broadcast website, not a boxed dashboard.
Full-bleed sections, asymmetric layout, real scrolling match ticker, condensed
sport-magazine type (Oswald + Bebas Neue + Fira Sans + Fira Code).
"""
from __future__ import annotations

import time
from typing import Iterable

import pandas as pd
import streamlit as st

TOKENS = {
    "bg":          "#04070F",
    "bg_alt":      "#0A1322",
    "bg_card":     "#0D1729",
    "border":      "#16243F",
    "border_soft": "#11203A",
    "text":        "#EAF2FF",
    "text_muted":  "#93A6C7",
    "text_dim":    "#5E739A",

    "pitch":       "#22C55E",
    "pitch_deep":  "#0B6E2E",
    "pitch_dark":  "#053C1A",
    "pitch_glow":  "rgba(34,197,94,0.35)",

    "primary":     "#3B82F6",
    "primary_dim": "#1E40AF",
    "accent":      "#F59E0B",
    "accent_dim":  "#B45309",
    "white_line":  "rgba(255,255,255,0.10)",

    "win":         "#22C55E",
    "draw":        "#94A3B8",
    "loss":        "#EF4444",
}

CUSTOM_CSS = f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Oswald:wght@400;500;600;700&family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600;700;800&display=swap');

  /* ===== global ===== */
  html, body, [class*="css"] {{
      font-family: 'Fira Sans', system-ui, -apple-system, sans-serif !important;
      color: {TOKENS['text']};
  }}
  h1, h2, h3, h4, .display {{
      font-family: 'Oswald', 'Fira Sans', sans-serif !important;
      letter-spacing: 0.01em;
  }}
  .stApp {{
      background:
        radial-gradient(1400px 700px at 50% -10%, rgba(34,197,94,0.10), transparent 60%),
        radial-gradient(1200px 700px at 110% 30%, rgba(59,130,246,0.10), transparent 55%),
        radial-gradient(900px 700px at -10% 60%, rgba(245,158,11,0.05), transparent 60%),
        {TOKENS['bg']};
  }}
  #MainMenu, header[data-testid="stHeader"], footer {{ visibility:hidden; height:0; }}

  /* widen the content area so sections feel like a real website, not a card column */
  .block-container {{
      padding-top: 0 !important;
      padding-bottom: 4rem;
      padding-left: 2.5rem !important;
      padding-right: 2.5rem !important;
      max-width: 1480px !important;
  }}
  /* full-bleed: pull a section out of the container to the viewport edges */
  .wc-bleed {{
      margin-left: calc(50% - 50vw + 1.5rem);
      margin-right: calc(50% - 50vw + 1.5rem);
  }}

  /* ===== monospace ===== */
  .mono, code, .stCode, .stMetricValue, .scoreboard {{
      font-family: 'Fira Code', ui-monospace, SFMono-Regular, monospace !important;
      font-variant-numeric: tabular-nums;
  }}
  .display {{ font-family: 'Bebas Neue', 'Oswald', sans-serif !important; }}

  /* ============================================
     LIVE TICKER — scrolling result marquee
     ============================================ */
  .wc-ticker {{
      position: relative; overflow: hidden;
      background: linear-gradient(180deg, #000 0%, #08111F 100%);
      border-top: 1px solid {TOKENS['border']};
      border-bottom: 1px solid {TOKENS['border']};
      margin: 0 0 0 0;
  }}
  .wc-ticker::before, .wc-ticker::after {{
      content:""; position:absolute; top:0; bottom:0; width: 60px; z-index:2; pointer-events:none;
  }}
  .wc-ticker::before {{ left:0; background: linear-gradient(90deg, #000, transparent); }}
  .wc-ticker::after  {{ right:0; background: linear-gradient(270deg, #000, transparent); }}
  .wc-ticker .pill {{
      position: absolute; left: 0; top: 50%; transform: translateY(-50%);
      z-index: 3;
      background: linear-gradient(135deg, {TOKENS['accent']}, {TOKENS['accent_dim']});
      color: #0B1020;
      font-family: 'Oswald'; font-weight: 700; font-size: 11px; letter-spacing: .2em;
      text-transform: uppercase;
      padding: 6px 14px 6px 16px;
      clip-path: polygon(0 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
      box-shadow: 0 2px 10px rgba(245,158,11,0.35);
  }}
  .wc-ticker .track {{
      display: inline-flex; gap: 28px; padding: 11px 0 11px 120px;
      white-space: nowrap;
      animation: wc-marquee 60s linear infinite;
      will-change: transform;
  }}
  .wc-ticker .item {{
      display:inline-flex; align-items:center; gap: 10px;
      font-family: 'Fira Code'; font-size: 13px; color: {TOKENS['text_muted']};
  }}
  .wc-ticker .item .date {{ color: {TOKENS['text_dim']}; font-size: 11px; }}
  .wc-ticker .item .vs {{ color: {TOKENS['text_dim']}; margin: 0 4px; }}
  .wc-ticker .item .score {{
      font-family:'Oswald'; font-weight:700; color: {TOKENS['accent']};
      padding: 1px 8px; border-radius: 4px;
      background: rgba(245,158,11,0.10); border: 1px solid rgba(245,158,11,0.30);
      font-variant-numeric: tabular-nums; font-size: 13px;
  }}
  .wc-ticker .item .team {{ color: {TOKENS['text']}; font-weight: 500; }}
  .wc-ticker .sep {{ color: {TOKENS['border']}; }}
  @keyframes wc-marquee {{
      0%   {{ transform: translateX(0); }}
      100% {{ transform: translateX(-50%); }}
  }}

  /* ============================================
     STADIUM HERO — full-bleed broadcast graphic
     ============================================ */
  .wc-stadium {{
      position: relative; overflow: hidden;
      padding: 56px 64px 64px 64px;
      background:
        radial-gradient(800px 260px at 50% 110%, rgba(34,197,94,0.30), transparent 70%),
        linear-gradient(180deg, rgba(255,255,255,0) 0%, rgba(34,197,94,0.06) 100%),
        linear-gradient(180deg, {TOKENS['bg_alt']} 0%, {TOKENS['bg']} 100%);
      border-bottom: 1px solid {TOKENS['border']};
  }}
  /* pitch perspective at the bottom of the hero */
  .wc-stadium::before {{
      content:""; position: absolute; left:0; right:0; bottom:0; height: 220px;
      background:
        /* center circle (in perspective) */
        radial-gradient(120px 30px at 50% 100%, transparent 0 28px, rgba(255,255,255,0.45) 28px 30px, transparent 30px),
        /* halfway line */
        linear-gradient(90deg, transparent calc(50% - 1px), rgba(255,255,255,0.4) 50%, transparent calc(50% + 1px)),
        /* mowed stripes seen in perspective */
        repeating-linear-gradient(180deg,
          rgba(255,255,255,0) 0px, rgba(255,255,255,0) 22px,
          rgba(255,255,255,0.03) 22px, rgba(255,255,255,0.03) 44px),
        linear-gradient(180deg, rgba(34,197,94,0.05), rgba(34,197,94,0.18));
      transform: perspective(700px) rotateX(58deg);
      transform-origin: bottom;
      opacity: .9;
      pointer-events: none;
  }}
  /* stadium-light glows */
  .wc-stadium::after {{
      content:""; position:absolute; inset:0; pointer-events:none;
      background:
        radial-gradient(360px 200px at 10% 0%, rgba(255,255,255,0.06), transparent 70%),
        radial-gradient(360px 200px at 90% 0%, rgba(255,255,255,0.06), transparent 70%);
  }}
  .wc-stadium .grid {{
      position: relative; z-index: 2;
      display:grid; grid-template-columns: 1.4fr 1fr; gap: 48px; align-items: end;
  }}
  .wc-stadium .matchday {{
      display:inline-flex; align-items:center; gap:10px;
      font-family: 'Oswald'; font-weight: 700; font-size: 12px;
      letter-spacing: 0.28em; text-transform: uppercase;
      padding: 6px 12px; border-radius: 6px;
      color: {TOKENS['pitch']};
      background: rgba(34,197,94,0.10);
      border: 1px solid rgba(34,197,94,0.30);
      box-shadow: 0 0 24px rgba(34,197,94,0.15);
  }}
  .wc-stadium .matchday::before {{
      content:""; width:8px; height:8px; border-radius:50%;
      background: {TOKENS['pitch']}; box-shadow: 0 0 14px {TOKENS['pitch']};
      animation: wc-pulse 1.6s ease-in-out infinite;
  }}
  .wc-stadium .eyebrow {{
      color: {TOKENS['text_muted']}; font-size: 13px; letter-spacing: .22em;
      text-transform: uppercase; margin: 16px 0 4px 0; font-weight: 600;
  }}
  .wc-stadium h1.display {{
      font-size: clamp(56px, 8vw, 120px);
      line-height: 0.92;
      letter-spacing: 0.01em;
      margin: 8px 0 14px 0;
      text-transform: uppercase;
      background: linear-gradient(180deg, #FFFFFF 0%, #E2EAF8 60%, #93A6C7 100%);
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent;
      text-shadow: 0 0 60px rgba(255,255,255,0.05);
  }}
  .wc-stadium h1.display .accent {{
      background: linear-gradient(180deg, {TOKENS['accent']} 0%, #FCD34D 60%, {TOKENS['accent_dim']} 100%);
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent;
      text-shadow: 0 0 40px rgba(245,158,11,0.30);
  }}
  .wc-stadium p.lede {{
      font-size: 16px; line-height: 1.6; color: {TOKENS['text_muted']};
      max-width: 620px; margin: 0;
  }}
  .wc-stadium .hint {{
      display:inline-flex; align-items:center; gap: 10px;
      margin-top: 22px;
      color: {TOKENS['text_dim']};
      font-family: 'Oswald'; font-size: 12px; font-weight: 600;
      letter-spacing: 0.20em; text-transform: uppercase;
  }}
  .wc-stadium .hint .arrow {{
      display:inline-block; width: 26px; height: 1px; background: {TOKENS['pitch']};
      box-shadow: 0 0 12px {TOKENS['pitch_glow']};
      position: relative;
  }}
  .wc-stadium .hint .arrow::after {{
      content:""; position:absolute; right:-1px; top:-3px;
      width:7px; height:7px; border-right:1px solid {TOKENS['pitch']};
      border-bottom:1px solid {TOKENS['pitch']}; transform: rotate(-45deg);
  }}

  /* big stats column inside the hero */
  .wc-statpanel {{
      position: relative; z-index: 2;
      display: grid; grid-template-columns: 1fr 1fr; gap: 14px;
  }}
  .wc-statpanel .tile {{
      background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
      border: 1px solid {TOKENS['border']};
      border-radius: 14px; padding: 18px 18px 16px 18px;
      position: relative; overflow: hidden;
      backdrop-filter: blur(6px);
  }}
  .wc-statpanel .tile::after {{
      content:""; position:absolute; left:0; top:0; bottom:0; width: 3px;
      background: var(--bar, {TOKENS['pitch']});
  }}
  .wc-statpanel .tile .num {{
      font-family: 'Bebas Neue'; font-size: 44px; line-height: 1;
      letter-spacing: 0.02em; color: {TOKENS['text']};
  }}
  .wc-statpanel .tile .lbl {{
      font-family: 'Oswald'; font-weight: 700; font-size: 11px;
      letter-spacing: .18em; text-transform: uppercase;
      color: {TOKENS['text_dim']}; margin-top: 6px;
  }}
  .wc-statpanel .tile .sub {{ font-size: 12px; color: {TOKENS['text_muted']}; margin-top: 2px; }}

  /* responsive hero */
  @media (max-width: 980px) {{
      .wc-stadium {{ padding: 36px 24px 44px 24px; }}
      .wc-stadium .grid {{ grid-template-columns: 1fr; gap: 28px; }}
      .wc-stadium h1.display {{ font-size: 56px; }}
  }}

  /* ============================================
     SECTION HEADER (in place of card titles)
     ============================================ */
  .wc-section {{
      display:flex; align-items:baseline; gap: 14px;
      margin: 28px 0 14px 0;
  }}
  .wc-section .mark {{
      width: 4px; height: 24px; border-radius: 2px;
      background: linear-gradient(180deg, {TOKENS['pitch']}, {TOKENS['pitch_deep']});
      box-shadow: 0 0 14px {TOKENS['pitch_glow']};
  }}
  .wc-section h2 {{
      font-family: 'Oswald'; font-weight: 700; font-size: 22px;
      letter-spacing: .08em; text-transform: uppercase; margin: 0;
  }}
  .wc-section .tag {{
      color: {TOKENS['text_dim']}; font-size: 12px; letter-spacing: .14em;
      text-transform: uppercase; font-weight: 700;
  }}
  .wc-rule {{
      height: 1px;
      background: linear-gradient(90deg, {TOKENS['border']} 0%, transparent 80%);
      margin: -6px 0 14px 0;
  }}

  /* ============================================
     TABS — broadcast scoreboard
     ============================================ */
  div[data-baseweb="tab-list"] {{
      gap: 0 !important;
      background: transparent !important;
      padding: 0 !important;
      border-bottom: 1px solid {TOKENS['border']};
      margin-top: 8px;
  }}
  button[data-baseweb="tab"] {{
      background: transparent !important;
      color: {TOKENS['text_muted']} !important;
      border-radius: 0 !important;
      padding: 14px 22px 14px 0 !important;
      margin-right: 22px;
      font-family: 'Oswald' !important; font-weight: 700 !important;
      letter-spacing: 0.12em !important; text-transform: uppercase !important;
      font-size: 14px !important;
      border-bottom: 2px solid transparent !important;
      transition: all 180ms ease;
  }}
  button[data-baseweb="tab"]:hover {{ color: {TOKENS['text']} !important; }}
  button[data-baseweb="tab"][aria-selected="true"] {{
      color: {TOKENS['pitch']} !important;
      border-bottom: 2px solid {TOKENS['pitch']} !important;
      box-shadow: 0 6px 24px {TOKENS['pitch_glow']};
  }}
  div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {{ display:none !important; }}

  /* ============================================
     CARDS / TILES (used sparingly)
     ============================================ */
  .wc-card {{
      background: linear-gradient(180deg, {TOKENS['bg_card']}, {TOKENS['bg_alt']});
      border: 1px solid {TOKENS['border_soft']};
      border-radius: 14px; padding: 18px 20px;
      box-shadow: 0 6px 22px rgba(0,0,0,0.25);
  }}
  .wc-card h4 {{
      font-family: 'Oswald'; font-size: 12px; font-weight: 700;
      letter-spacing: 0.18em; text-transform: uppercase;
      color: {TOKENS['text_dim']}; margin: 0 0 10px 0;
  }}
  .wc-card .big {{
      font-family: 'Bebas Neue'; font-size: 36px; line-height: 1.05;
      letter-spacing: .02em;
  }}
  .wc-card .sub {{ color: {TOKENS['text_muted']}; font-size: 13px; margin-top: 4px; }}

  /* ============================================
     VS MATCHUP — TV graphic
     ============================================ */
  .wc-vs {{
      display:grid; grid-template-columns: 1fr 110px 1fr; align-items: center; gap: 12px;
      padding: 28px 36px; border-radius: 20px;
      background:
        radial-gradient(400px 200px at 0% 50%, rgba(34,197,94,0.10), transparent 70%),
        radial-gradient(400px 200px at 100% 50%, rgba(245,158,11,0.08), transparent 70%),
        linear-gradient(180deg, {TOKENS['bg_card']}, {TOKENS['bg_alt']});
      border: 1px solid {TOKENS['border']};
      box-shadow: 0 18px 40px rgba(0,0,0,0.5);
      position: relative; overflow: hidden;
  }}
  .wc-vs::before {{
      content:""; position:absolute; inset:0; opacity:.05;
      background: repeating-linear-gradient(90deg, transparent 0 60px,
                  rgba(255,255,255,.5) 60px 61px);
      pointer-events: none;
  }}
  .wc-vs .side {{ display:flex; flex-direction:column; align-items:center; gap: 8px; position: relative; z-index:1; }}
  .wc-vs .crest {{
      width: 84px; height: 84px; border-radius: 50%;
      background: linear-gradient(135deg, var(--tone, {TOKENS['primary']}), rgba(0,0,0,0.4));
      box-shadow: 0 14px 28px rgba(0,0,0,0.5), inset 0 2px 0 rgba(255,255,255,.18);
      display:flex; align-items:center; justify-content:center;
      font-family:'Oswald'; font-weight: 700; font-size: 30px; color: white;
      text-shadow: 0 1px 2px rgba(0,0,0,0.5);
  }}
  .wc-vs .name {{
      font-family: 'Oswald'; font-weight: 700; font-size: 26px; text-transform: uppercase;
      letter-spacing: .03em; text-align:center;
  }}
  .wc-vs .meta {{ font-size: 11px; color: {TOKENS['text_dim']}; letter-spacing: .14em; text-transform: uppercase; font-weight: 700; }}
  .wc-vs .center {{ display:flex; flex-direction:column; align-items:center; gap: 8px; position:relative; z-index:1; }}
  .wc-vs .vs-pill {{
      font-family: 'Bebas Neue'; font-size: 36px; letter-spacing: 0.12em;
      background: linear-gradient(135deg, {TOKENS['accent']}, {TOKENS['accent_dim']});
      color: #0B1020; padding: 4px 18px; border-radius: 10px;
      box-shadow: 0 10px 24px rgba(245,158,11,0.40);
  }}
  .wc-vs .kickoff {{
      font-size: 10px; color: {TOKENS['text_dim']};
      letter-spacing: .18em; text-transform: uppercase; font-weight: 700;
  }}

  /* ============================================
     SCOREBOARD W/D/L
     ============================================ */
  .wc-board {{
      display:grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
      padding: 0; border-radius: 0; border: 0;
  }}
  .wc-board .cell {{
      padding: 18px 18px 20px 18px; border-radius: 12px;
      background: linear-gradient(180deg, {TOKENS['bg_card']}, {TOKENS['bg_alt']});
      border: 1px solid {TOKENS['border_soft']};
      position: relative; overflow: hidden;
  }}
  .wc-board .cell .lbl {{
      font-family:'Oswald'; font-weight:700; font-size: 11px;
      letter-spacing: .16em; text-transform: uppercase; color: {TOKENS['text_dim']};
  }}
  .wc-board .cell .team {{ font-weight: 600; color:{TOKENS['text']}; margin-top: 2px; font-size: 14px; }}
  .wc-board .cell .pct {{
      font-family: 'Bebas Neue'; font-size: 56px; line-height: 1;
      margin-top: 10px; letter-spacing: .02em;
  }}
  .wc-board .cell .bar {{
      height: 6px; border-radius: 999px; background: rgba(255,255,255,0.05);
      margin-top: 12px; overflow: hidden;
  }}
  .wc-board .cell .bar > div {{ height: 100%; border-radius: 999px; }}
  .wc-board .cell.win  .bar > div {{ background: linear-gradient(90deg, {TOKENS['pitch_deep']}, {TOKENS['pitch']}); }}
  .wc-board .cell.draw .bar > div {{ background: linear-gradient(90deg, #475569, {TOKENS['draw']}); }}
  .wc-board .cell.loss .bar > div {{ background: linear-gradient(90deg, {TOKENS['accent_dim']}, {TOKENS['accent']}); }}
  .wc-board .cell.win  .pct {{ color: {TOKENS['pitch']}; }}
  .wc-board .cell.draw .pct {{ color: {TOKENS['draw']}; }}
  .wc-board .cell.loss .pct {{ color: {TOKENS['accent']}; }}
  .wc-board .cell.pick {{
      box-shadow: 0 0 0 2px {TOKENS['accent']}, 0 0 30px rgba(245,158,11,0.22);
      background: linear-gradient(180deg, rgba(245,158,11,0.08), {TOKENS['bg_alt']});
  }}
  .wc-board .cell.pick::after {{
      content: "★ PICK"; position: absolute; top: 12px; right: 12px;
      font-family:'Oswald'; font-weight:700; font-size: 10px; letter-spacing: .18em;
      color: #0B1020; background: {TOKENS['accent']};
      padding: 3px 8px; border-radius: 5px;
  }}

  /* ============================================
     SCORELINE PILLS
     ============================================ */
  .wc-scorelines {{ display:flex; flex-wrap:wrap; gap: 8px; margin-top: 4px; }}
  .wc-scoreline {{
      display:inline-flex; align-items:baseline; gap:12px;
      padding: 10px 16px; border-radius: 10px;
      background: rgba(255,255,255,0.02);
      border: 1px solid {TOKENS['border_soft']};
      font-family: 'Fira Code'; font-size: 13px;
  }}
  .wc-scoreline .score {{
      font-family:'Oswald'; font-weight: 700; font-size: 20px;
      color: {TOKENS['text']};
  }}
  .wc-scoreline .prob {{ color: {TOKENS['accent']}; font-weight: 600; font-size: 13px; }}
  .wc-scoreline.top {{
      border-color: {TOKENS['accent']};
      background: rgba(245,158,11,0.06);
      box-shadow: 0 0 0 1px rgba(245,158,11,0.22);
  }}

  /* ============================================
     BUTTONS
     ============================================ */
  div.stButton > button[kind="primary"], div.stButton > button[kind="primaryFormSubmit"] {{
      background: linear-gradient(135deg, {TOKENS['accent']}, {TOKENS['accent_dim']}) !important;
      border: 0 !important; color: #0B1020 !important;
      font-family: 'Oswald' !important; font-weight: 700 !important;
      letter-spacing: 0.10em !important; text-transform: uppercase !important;
      box-shadow: 0 10px 24px rgba(245,158,11,0.35);
      transition: transform 150ms ease;
  }}
  div.stButton > button[kind="primary"]:hover {{ transform: translateY(-1px); }}
  div.stButton > button {{
      border-radius: 10px !important;
      border: 1px solid {TOKENS['border']} !important;
      background: {TOKENS['bg_alt']} !important;
      color: {TOKENS['text']} !important;
      font-family: 'Oswald' !important; font-weight: 600 !important;
      letter-spacing: 0.06em !important; text-transform: uppercase !important;
  }}

  /* ===== INPUTS ===== */
  [data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, .stDateInput input, textarea {{
      background: {TOKENS['bg_alt']} !important;
      border: 1px solid {TOKENS['border']} !important;
      border-radius: 10px !important;
      color: {TOKENS['text']} !important;
  }}
  .stSlider [data-baseweb="slider"] > div > div > div {{ background: {TOKENS['pitch']} !important; }}

  /* ============================================
     CHAT — broadcast booth
     ============================================ */
  .wc-booth {{
      display:flex; gap: 14px; align-items:center;
      padding: 16px 22px; border-radius: 14px;
      background:
        radial-gradient(320px 120px at 0% 50%, rgba(34,197,94,0.12), transparent 70%),
        linear-gradient(180deg, {TOKENS['bg_card']}, {TOKENS['bg_alt']});
      border: 1px solid {TOKENS['border']};
      margin-bottom: 16px;
  }}
  .wc-booth .mic {{
      flex: 0 0 56px; width: 56px; height: 56px; border-radius: 14px;
      display:flex; align-items:center; justify-content:center;
      background: linear-gradient(135deg, {TOKENS['pitch']}, {TOKENS['pitch_deep']});
      font-size: 28px;
      box-shadow: 0 10px 22px rgba(34,197,94,0.40);
  }}
  .wc-booth .who {{
      font-family:'Oswald'; font-weight:700; letter-spacing: .04em; text-transform: uppercase;
      font-size: 18px;
  }}
  .wc-booth .who .live {{
      display:inline-flex; align-items:center; gap:6px;
      margin-left: 10px; font-size: 10px; letter-spacing: .22em;
      color: {TOKENS['pitch']}; padding: 3px 8px; border-radius: 5px;
      background: rgba(34,197,94,0.10); border: 1px solid rgba(34,197,94,0.30);
  }}
  .wc-booth .who .live::before {{
      content:""; width:6px; height:6px; border-radius:50%;
      background:{TOKENS['pitch']}; box-shadow: 0 0 10px {TOKENS['pitch']};
      animation: wc-pulse 1.6s ease-in-out infinite;
  }}
  .wc-booth .tag {{ color: {TOKENS['text_muted']}; font-size: 13px; margin-top: 2px; }}

  div[data-testid="stChatMessage"] {{
      background: {TOKENS['bg_card']};
      border: 1px solid {TOKENS['border_soft']};
      border-radius: 14px;
      padding: 14px 16px;
      margin-bottom: 10px;
  }}
  /* Quick-pick chip buttons: target Streamlit buttons inside a wrapper marker */
  .wc-chip-row-marker + div div.stButton > button {{
      border-radius: 999px !important;
      padding: 8px 16px !important;
      font-family: 'Fira Sans' !important;
      font-weight: 500 !important;
      font-size: 13px !important;
      letter-spacing: 0 !important;
      text-transform: none !important;
      background: linear-gradient(135deg, rgba(34,197,94,0.10), rgba(59,130,246,0.05)) !important;
      border: 1px solid rgba(34,197,94,0.28) !important;
      color: {TOKENS['text']} !important;
      transition: transform 120ms ease, border-color 180ms ease, background 180ms ease;
      width: 100% !important;
      text-align: left !important;
      justify-content: flex-start !important;
      min-height: 0 !important;
  }}
  .wc-chip-row-marker + div div.stButton > button:hover {{
      border-color: {TOKENS['pitch']} !important;
      background: linear-gradient(135deg, rgba(34,197,94,0.18), rgba(59,130,246,0.08)) !important;
      transform: translateY(-1px);
  }}
  .wc-chip-row-marker + div div.stButton > button p {{
      font-family: 'Fira Sans' !important; margin: 0 !important;
  }}
  .wc-quick-label {{
      font-family:'Oswald'; font-size:11px; font-weight:700;
      color:{TOKENS['text_dim']}; letter-spacing:.18em; text-transform:uppercase;
      margin: 10px 0 8px 0;
  }}

  /* ===== DISCLAIMER (footer strip) ===== */
  .wc-disclaimer {{
      display:flex; gap: 10px; align-items: flex-start;
      padding: 10px 14px; border-radius: 8px;
      background: rgba(245,158,11,0.04);
      border-left: 2px solid {TOKENS['accent']};
      color: {TOKENS['text_dim']}; font-size: 12px; line-height: 1.55;
      margin: 28px 0 0 0;
  }}

  /* ===== LOADER (pitch + ball) ===== */
  .wc-loader-stage {{
      min-height: 75vh; display:flex; align-items:center; justify-content:center;
      flex-direction: column; gap: 22px;
  }}
  .wc-pitch-loader {{
      position: relative; width: 380px; height: 230px;
      background: linear-gradient(180deg, {TOKENS['pitch']}, {TOKENS['pitch_deep']});
      border-radius: 14px;
      box-shadow: 0 0 0 2px rgba(255,255,255,0.08), 0 30px 60px rgba(0,0,0,0.5),
                  inset 0 0 80px rgba(0,0,0,0.35);
      overflow: hidden;
  }}
  .wc-pitch-loader::before {{
      content: ""; position: absolute; inset: 0;
      background: repeating-linear-gradient(90deg,
          rgba(0,0,0,0) 0px, rgba(0,0,0,0) 40px,
          rgba(255,255,255,0.04) 40px, rgba(255,255,255,0.04) 80px);
  }}
  .wc-pitch-loader::after {{
      content: ""; position: absolute; left: 50%; top: 50%;
      width: 70px; height: 70px; transform: translate(-50%, -50%);
      border: 2px solid rgba(255,255,255,0.7); border-radius: 50%;
  }}
  .wc-halfline {{
      position: absolute; left: 50%; top: 0; bottom: 0; width: 2px;
      background: rgba(255,255,255,0.7); transform: translateX(-50%);
  }}
  .wc-ball {{
      position: absolute; width: 24px; height: 24px; border-radius: 50%;
      background:
        radial-gradient(circle at 35% 30%, #fff 0%, #f4f4f4 35%, #cfcfcf 60%, #888 100%);
      box-shadow: 0 6px 14px rgba(0,0,0,0.45), 0 0 0 1px rgba(0,0,0,0.10) inset;
      top: 50%; left: 50%; margin-top: -12px; margin-left: -12px;
      animation: wc-ball-orbit 2.0s linear infinite;
  }}
  @keyframes wc-ball-orbit {{
      0%   {{ transform: translate(-85px, 0) rotate(0deg); }}
      25%  {{ transform: translate(0, -58px) rotate(360deg); }}
      50%  {{ transform: translate(85px, 0) rotate(720deg); }}
      75%  {{ transform: translate(0, 58px) rotate(1080deg); }}
      100% {{ transform: translate(-85px, 0) rotate(1440deg); }}
  }}
  .wc-kickoff {{
      font-family: 'Bebas Neue'; font-size: 44px; letter-spacing: 0.20em;
      text-transform: uppercase; color: {TOKENS['text']};
  }}
  .wc-kickoff .accent {{ color: {TOKENS['accent']}; }}
  .wc-loader-sub {{
      color: {TOKENS['text_muted']}; font-size: 13px; letter-spacing: 0.08em;
  }}
  .wc-dot-bounce {{ display:inline-block; }}
  .wc-dot-bounce span {{
      display:inline-block; width:6px; height:6px; border-radius:50%;
      background: {TOKENS['accent']}; margin: 0 3px;
      animation: wc-dot 1.2s ease-in-out infinite;
  }}
  .wc-dot-bounce span:nth-child(2) {{ animation-delay: .15s; }}
  .wc-dot-bounce span:nth-child(3) {{ animation-delay: .30s; }}
  @keyframes wc-dot {{ 0%,80%,100% {{ transform: translateY(0); opacity:.4 }} 40% {{ transform: translateY(-6px); opacity:1 }} }}
  @keyframes wc-pulse {{
      0%,100% {{ opacity:1; transform: scale(1); }}
      50%    {{ opacity:.5; transform: scale(.8); }}
  }}

  /* dataframes */
  div[data-testid="stDataFrame"] {{
      border-radius: 12px; overflow:hidden;
      border: 1px solid {TOKENS['border_soft']};
  }}
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def show_loader(duration_s: float = 1.6) -> None:
    if st.session_state.get("wc_loaded"):
        return
    placeholder = st.empty()
    placeholder.markdown(
        """
        <div class="wc-loader-stage">
          <div class="wc-pitch-loader">
            <div class="wc-halfline"></div>
            <div class="wc-ball"></div>
          </div>
          <div class="wc-kickoff">Kick<span class="accent">·</span>Off</div>
          <div class="wc-loader-sub">
            Loading 49,306 matches · building Elo · warming the pitch
            <span class="wc-dot-bounce"><span></span><span></span><span></span></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    time.sleep(duration_s)
    placeholder.empty()
    st.session_state["wc_loaded"] = True


def live_ticker(matches: Iterable[tuple[str, str, str, int, int, str]]) -> None:
    """Render a scrolling marquee of recent results.

    `matches` is iterable of (date_iso, home, away, home_score, away_score, tournament).
    Duplicates the items so the marquee loops seamlessly.
    """
    items = list(matches)
    if not items:
        return
    rendered = ""
    for date, home, away, hs, as_, tour in items * 2:
        # Compact label
        rendered += (
            f'<span class="item">'
            f'<span class="date">{date}</span>'
            f'<span class="team">{home}</span>'
            f'<span class="score">{hs}–{as_}</span>'
            f'<span class="team">{away}</span>'
            f"</span>"
            f'<span class="sep">·</span>'
        )
    st.markdown(
        f'<div class="wc-bleed"><div class="wc-ticker">'
        f'<div class="pill">WC 2022 · ARCHIVE</div>'
        f'<div class="track">{rendered}</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )


def stadium_hero(
    title_html: str,
    lede: str,
    stats: list[tuple[str, str, str, str]],
    badge: str = "Matchday · Live Analyst",
) -> None:
    """Full-bleed stadium hero with headline on the left and stat tiles on the right."""
    tiles = ""
    for num, lbl, sub, bar in stats:
        tiles += (
            f'<div class="tile" style="--bar:{bar};">'
            f'<div class="num">{num}</div>'
            f'<div class="lbl">{lbl}</div>'
            f'<div class="sub">{sub}</div>'
            f"</div>"
        )
    st.markdown(
        f"""
        <div class="wc-bleed"><div class="wc-stadium">
          <div class="grid">
            <div>
              <span class="matchday">{badge}</span>
              <div class="eyebrow">World Cup Match Predictor &amp; Analyst</div>
              <h1 class="display">{title_html}</h1>
              <p class="lede">{lede}</p>
              <div class="hint"><span class="arrow"></span> Pick a tab below to start</div>
            </div>
            <div class="wc-statpanel">{tiles}</div>
          </div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, tag: str = "") -> None:
    tag_html = f'<span class="tag">{tag}</span>' if tag else ""
    st.markdown(
        f'<div class="wc-section"><div class="mark"></div><h2>{title}</h2>{tag_html}</div>'
        f'<div class="wc-rule"></div>',
        unsafe_allow_html=True,
    )


def disclaimer(text: str) -> None:
    st.markdown(
        f'<div class="wc-disclaimer"><div>{text}</div></div>',
        unsafe_allow_html=True,
    )


def stat_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return (
        f'<div class="wc-card"><h4>{label}</h4>'
        f'<div class="big">{value}</div>{sub_html}</div>'
    )


def vs_card(home: str, away: str, as_of: str, neutral: bool, home_tone: str, away_tone: str) -> None:
    venue = "Neutral venue" if neutral else "Home advantage applied"
    home_short = home[:3].upper()
    away_short = away[:3].upper()
    st.markdown(
        f"""
        <div class="wc-vs">
          <div class="side">
            <div class="crest" style="--tone:{home_tone};">{home_short}</div>
            <div class="name">{home}</div>
            <div class="meta">Home</div>
          </div>
          <div class="center">
            <div class="kickoff">Kick-off · {as_of}</div>
            <div class="vs-pill">VS</div>
            <div class="kickoff">{venue}</div>
          </div>
          <div class="side">
            <div class="crest" style="--tone:{away_tone};">{away_short}</div>
            <div class="name">{away}</div>
            <div class="meta">Away</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def wdl_board(home: str, away: str, p_home: float, p_draw: float, p_away: float) -> None:
    probs = [
        ("win",  home,   p_home,  "Home win"),
        ("draw", "Draw", p_draw,  "Draw"),
        ("loss", away,   p_away,  "Away win"),
    ]
    pick_idx = max(range(3), key=lambda i: probs[i][2])
    cells = ""
    for i, (kind, label, p, label_top) in enumerate(probs):
        cls = f"cell {kind}" + (" pick" if i == pick_idx else "")
        cells += f"""
          <div class="{cls}">
            <div class="lbl">{label_top}</div>
            <div class="team">{label}</div>
            <div class="pct">{p * 100:.1f}%</div>
            <div class="bar"><div style="width:{max(p * 100, 1):.1f}%"></div></div>
          </div>
        """
    st.markdown(f'<div class="wc-board">{cells}</div>', unsafe_allow_html=True)


def scoreline_pills(home: str, away: str, scorelines: list) -> None:
    items = ""
    for i, (h, a, p) in enumerate(scorelines):
        cls = "wc-scoreline" + (" top" if i == 0 else "")
        items += (
            f'<div class="{cls}">'
            f'<span>{home}</span>'
            f'<span class="score">{h}&nbsp;–&nbsp;{a}</span>'
            f'<span>{away}</span>'
            f'<span class="prob">{p * 100:.1f}%</span>'
            f"</div>"
        )
    st.markdown(f'<div class="wc-scorelines">{items}</div>', unsafe_allow_html=True)


def booth(name: str = "The Analyst",
          subtitle: str = "Ask about any international match. Every claim cites a match_id."
          ) -> None:
    st.markdown(
        f"""
        <div class="wc-booth">
          <div class="mic">🎙️</div>
          <div>
            <div class="who">{name}<span class="live">ON AIR</span></div>
            <div class="tag">{subtitle}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Fira Sans, sans-serif", color=TOKENS["text"], size=12),
    colorway=[TOKENS["pitch"], TOKENS["accent"], TOKENS["primary"], "#A78BFA",
              TOKENS["loss"], TOKENS["draw"]],
    xaxis=dict(gridcolor=TOKENS["border_soft"], zerolinecolor=TOKENS["border_soft"]),
    yaxis=dict(gridcolor=TOKENS["border_soft"], zerolinecolor=TOKENS["border_soft"]),
    margin=dict(l=10, r=10, t=40, b=20),
)


def apply_plotly_theme(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


TEAM_TONES = [
    "#3B82F6", "#22C55E", "#F59E0B", "#EF4444", "#A78BFA", "#06B6D4",
    "#EC4899", "#84CC16", "#F97316", "#14B8A6",
]


def team_tone(name: str) -> str:
    return TEAM_TONES[hash(name) % len(TEAM_TONES)]


def recent_world_cup_results(df: pd.DataFrame, n: int = 22) -> list[tuple[str, str, str, int, int, str]]:
    """Return latest N World Cup matches in ticker format."""
    wc = df[df["tournament"].str.fullmatch("FIFA World Cup", case=False, na=False)]
    wc = wc.sort_values("date").tail(n)
    out = []
    for _, r in wc.iterrows():
        out.append((
            r["date"].strftime("%d %b ’%y").upper(),
            r["home_team"], r["away_team"],
            int(r["home_score"]), int(r["away_score"]),
            r["tournament"],
        ))
    return out


__all__ = [
    "TOKENS", "inject_theme", "show_loader", "live_ticker", "stadium_hero",
    "section", "disclaimer", "stat_card", "vs_card", "wdl_board",
    "scoreline_pills", "booth", "apply_plotly_theme", "team_tone",
    "recent_world_cup_results",
]
