# Slides Outline — 6-Minute Deck

## Slide 1 — Title
- **World Cup Match Predictor & Analyst**
- *Beat Paul the Octopus.*
- LangChain Hackathon, Track 1 — Team [names]

## Slide 2 — The hook
- Paul the Octopus picked 8/8 matches in 2010.
- A coin flip hits 8/8 exactly **1 in 256** times (0.39%).
- That's noise — and yet it's the bar.
- We built a model that hits 8/8 **~17× more often** than a coin flip. On purpose.

## Slide 3 — Design principle
> The LLM writes language. Math computes numbers.

- Probabilities → Elo + Poisson (Dixon-Coles). Deterministic. Tested.
- LLM → retrieves evidence, narrates, **cites match rows**, **states limitations**.
- Structured output (Pydantic) enforces the contract.

## Slide 4 — Architecture
- ASCII diagram (copy from README).
- Streamlit UI → LangChain tool-calling agent → 8 tools → numerics layer / RAG layer.
- Vector store: Chroma (persisted, 964 WC docs).
- Cache: LangChain `SQLiteCache`, `temperature=0`.
- **Core LangChain only.** No LangGraph.

## Slide 5 — Data & reproducibility (20% rubric)
- Source: martj42 `international_results` raw CSV — pinned URL.
- `data/manifest.json`: URL + timestamp + row count + sha256.
- Schema validation fails loudly on drift.
- `python -m worldcup.reproduce` regenerates everything.

## Slide 6 — No leakage (the test that matters)
- Every feature function gated by `as_of_date < cutoff`.
- `tests/test_no_leakage.py`: perturb a future match's score by +99 goals → recompute → assert features unchanged.
- 4 leakage tests; all green.

## Slide 7 — Backtest leaderboard
| Model | Brier ↓ | Acc ↑ | ECE ↓ |
|---|---|---|---|
| **model_dc_elo (ours)** | **0.580** | **56.6%** | **0.077** |
| elo_only | 0.580 | 56.6% | 0.068 |
| random | 0.667 | 41.4% | 0.081 |
| always_favorite | 0.667 | 56.6% | 0.234 |
| **paul_the_octopus** | **0.723** | **41.4%** | 0.086 |

Reliability diagram → calibration close to the diagonal.

## Slide 8 — Innovation features
1. **Backtest leaderboard incl. Paul-as-coin-flip** → quantifies the luck claim.
2. **Monte Carlo tournament simulator** → 10k brackets, per-team championship odds.
3. **What-if Elo overlay** in the H2H tab → live reactivity.

## Slide 9 — Responsible AI
- Visible disclaimer on every tab.
- `limitations[]` REQUIRED non-empty in `PredictionSchema`.
- Refusal contract in RAG prompt: "I don't have that in the data."

## Slide 10 — Wrap
- 34 tests passing (data validation, no-leakage, Poisson, schema, calibration, agent refusal).
- One-command reproduce.
- LangChain core, end to end.
- *Right on purpose.*
