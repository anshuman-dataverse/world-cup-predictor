# World Cup Match Predictor & Analyst

> **Beat Paul the Octopus.** Paul went 8/8 in 2010 — a 1-in-256 coin flip. We're right *on purpose*: a transparent Elo + Poisson (Dixon-Coles) model, calibrated and backtested, with an LLM analyst layer that retrieves evidence and cites it.

**LangChain Hackathon — Track 1.** Core LangChain only (no LangGraph, no frameworks beyond what was taught in class).

---

## Design principle (non-negotiable)

**The LLM writes language; math computes numbers.** A deterministic statistical pipeline produces every probability. The LLM is the analyst: it retrieves match rows, narrates reasoning, **cites the exact rows it used**, and **states limitations**. The LLM never outputs a win probability of its own.

## Architecture

```
                              ┌──────────────────────────────┐
                              │       Streamlit UI (app/)    │
                              │ Chat | H2H | Sim | Calibrate │
                              └──────────────┬───────────────┘
                                             │
                              ┌──────────────▼──────────────┐
                              │  LangChain Tool-Calling     │
                              │  Agent  (worldcup/agent)    │
                              │  + ConversationMemory       │
                              │  + UserProfile (json)       │
                              └──┬────────────┬─────────────┘
                                 │            │
       ┌─────────────────────────┴──┐    ┌────┴──────────────────────┐
       │   Deterministic chains     │    │   LLM chains (LCEL)       │
       │  (numbers only, no LLM)    │    │  with_structured_output   │
       │                            │    │                           │
       │ elo · poisson(DC) ·        │    │ intent_router · rag_qa ·  │
       │ calibration · backtest     │    │ synthesis (cites rows)    │
       │ monte_carlo · what_if      │    │                           │
       └────────────┬───────────────┘    └────┬──────────────────────┘
                    │                         │
       ┌────────────▼─────────────────────────▼──────────────┐
       │ Tools layer (worldcup/tools) — 8 LangChain @tools   │
       │ dataset_discovery · data_ingestion · retrieval(RAG) │
       │ form · elo · prediction · synthesis · evaluation    │
       └────────────┬─────────────────────────┬──────────────┘
                    │                         │
        ┌───────────▼──────┐         ┌────────▼──────────┐
        │ Pandas dataframe │         │ Chroma vector DB  │
        │ matches.parquet  │         │ (persisted)       │
        └────────┬─────────┘         └────────┬──────────┘
                 │                            │
                 └──────────┬─────────────────┘
                            │
                   ┌────────▼─────────┐
                   │  data/raw/*.csv  │
                   │  + manifest.json │
                   │  (sha256 + URL)  │
                   └──────────────────┘
```

## Data source

martj42 / **International football results from 1872 to present** — raw CSV, no auth required:

```
https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```

`scripts/download_data.py` writes `data/manifest.json` with the source URL, download timestamp, row count, and SHA256 of the downloaded file. The validation step asserts expected columns, types, date range, and no nulls in key fields — schema drift fails loudly.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                              # makes `worldcup` importable
cp .env.example .env                          # add your OPENAI_API_KEY or ANTHROPIC_API_KEY

python scripts/download_data.py               # fetch raw data + write manifest
python -m worldcup.reproduce                  # regenerate everything from raw

pytest                                        # all tests incl. no-leakage
streamlit run app/streamlit_app.py            # demo UI
```

## Reproducibility

- `python -m worldcup.reproduce` regenerates the cached parquet, builds the Chroma index, refits Elo + Poisson, recalibrates, and reruns the backtest from `data/raw/`. Deterministic — same inputs, same outputs.
- LangChain `SQLiteCache` at `.langchain.db`, `temperature=0` — LLM calls are reproducible after the first run.
- Monte Carlo seed: `42`, N = 10,000.

## No data leakage (the test that matters)

Every feature function is gated by an `as_of_date` cutoff. `tests/test_no_leakage.py` constructs a prediction for a known match, then perturbs a *future* match's result and asserts the prediction is unchanged. Leakage is impossible by construction.

## Responsible AI

This project is **educational**. Outputs are not professional sports-analytics or betting advice. The UI carries a visible disclaimer on every tab. The synthesis prompt requires a non-empty `limitations[]` field — the model is forced to say what it doesn't know.

## Tools (each maps to a pipeline stage)

| Tool | Stage |
|---|---|
| `dataset_discovery_tool` | Resolve + validate source, return manifest |
| `data_ingestion_tool` | Load CSV, validate schema, cache w/ hash |
| `retrieval_tool` | Chroma vector search + structured h2h; returns rows with source indices |
| `form_tool` | Last-N form, win rate, goal diff, rest days |
| `elo_tool` | Compute Elo from PRIOR matches only |
| `prediction_tool` | Elo + Dixon-Coles → calibrated W/D/L + scorelines |
| `synthesis_tool` | Grounded preview; cites evidence; states limitations |
| `evaluation_tool` | Backtest vs baselines; Brier/accuracy/reliability |

## Prompts

- **intent_router** — classifies user query: history / prediction / simulation / what-if / off-topic.
- **rag_qa** — answers from retrieved rows only; **must cite** row indices; **must refuse** with "not in the data" when no relevant rows.
- **synthesis** — produces `PredictionSchema` via `with_structured_output`; `limitations[]` required non-empty.

## Backtest leaderboard (innovation feature)

Walks the model forward over **WC 2010, 2014, 2018, 2022** and compares against:

1. **Random** — 33/33/33 baseline.
2. **Always pick favorite** — based on prior Elo.
3. **Elo-only** — no Poisson, no calibration.
4. **Paul the Octopus** — 8 independent coin flips (the actual benchmark).

Reports **Brier score**, **accuracy**, **log-loss**, and **expected calibration error**, plus a reliability diagram.

## Innovation features

1. **Backtest leaderboard** vs Paul-as-coin-flip — math is right on purpose.
2. **Monte Carlo tournament simulator** — 10k bracket sims, per-team championship odds.
3. **What-if overlay** — adjust a team's recent form and recompute live.

## Repo layout

```
worldcup/    data · features · model · eval · rag · agent · tools · schema
scripts/     download_data.py
app/         streamlit_app.py + components/
notebooks/   end_to_end.ipynb
tests/       data validation, no-leakage, calibration sanity, schema, refusal
docs/        demo_script.md, slides_outline.md
data/        raw/, processed/, chroma/, manifest.json
```

## Team contributions

- **Anshuman Singh** — data layer, validation, features (Elo, form, h2h), no-leakage tests, Poisson/Dixon-Coles, calibration, agent, tools, RAG, Streamlit, demo
- **Evelyna Pavlatos** — presentation slides
- **Karan Veer Singh Jerial** — code review, presentation slides

- **<member>** — data layer + validation
- **<member>** — features (Elo, form, h2h) + no-leakage tests
- **<member>** — Poisson/Dixon-Coles + calibration
- **<member>** — agent, tools, RAG
- **<member>** — Streamlit, demo, docs

## License / attribution

Match data: martj42/international_results (public GitHub repo).
