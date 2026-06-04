# 6-Minute Demo Script — World Cup Match Predictor & Analyst

> **Hook:** Paul the Octopus went 8/8 in 2010. We're going to show that was luck (a 1-in-256 coin flip), and that a LangChain-orchestrated model can do better — *on purpose*.

| Time | Section | Show |
|---|---|---|
| 0:00–0:30 | **The hook** | Open the Streamlit app. Read the banner: "Beat Paul the Octopus." Explain the design principle in one sentence: **"The LLM writes language; math computes numbers."** |
| 0:30–1:30 | **Data + reproducibility** | Open `data/manifest.json` in the README. Point to the source URL, sha256, and timestamp. Run `python -m worldcup.reproduce` to show one command regenerates the full pipeline. |
| 1:30–2:30 | **Chat tab (RAG with citations)** | Type: *"What happened in the Brazil–Germany 2014 semifinal?"* Show that the answer cites `match_id=37928` (the 7-1). Then type: *"Who won the Atlantis vs. Wakanda match?"* — show the refusal: "I don't have that in the data." This proves grounding. |
| 2:30–3:30 | **H2H Predictor tab** | Pick Argentina vs France, as_of=2022-12-18, neutral. Show W/D/L = 43% / 29% / 28% and top scoreline = 1-1 (which is what regulation ended). Drag the what-if slider: bump France +50 Elo — odds shift live. Click "Generate grounded synthesis" — show `PredictionSchema` with non-empty `limitations`. |
| 3:30–4:30 | **Tournament Simulator** | Run 10,000-sim Monte Carlo on the WC 2022 team list. Bar chart: Brazil 23%, Argentina 16% — Argentina actually won, which sits inside the modeled tail. Explain: the bracket is single-elimination, draws resolve 50/50 in knockouts. |
| 4:30–5:30 | **Calibration / Beating Paul** | Backtest tab over 2010 + 2014 + 2018 + 2022 (256 matches). Leaderboard:<br>• `model_dc_elo` Brier **0.58**, Acc **56.6%**, ECE 0.077<br>• `paul_the_octopus` Brier 0.72, Acc 41%<br>Paul-simulation banner: "A coin flipper hits 8/8 only **0.06%** of trials. Our model hits 8/8 **1.01%** of trials — **~17× better than Paul.**" Show the reliability diagram. |
| 5:30–6:00 | **Architecture + close** | One slide: 8 named tools, agent orchestration, deterministic chains under the LLM. Mention `tests/test_no_leakage.py` — we *prove* no future data leaks. Close with the RAI disclaimer. |

## Backup Q&A

- **"Where's the LangChain?"** Show `worldcup/agent/agent.py` — `create_tool_calling_agent`, `AgentExecutor`, `with_structured_output`, `ChatPromptTemplate`, `SQLiteCache`. All core LangChain, no LangGraph.
- **"Could the LLM lie about a number?"** No — see `worldcup/tools/synthesis_tool.py`. After the LLM returns a `PredictionSchema`, we overwrite `win_prob/draw_prob/loss_prob` with the deterministic numbers. The LLM's only job is rationale + limitations.
- **"How is leakage prevented?"** Every feature function takes an `as_of_date` and filters `df[df.date < as_of]`. `tests/test_no_leakage.py` perturbs *future* matches and asserts features are unchanged.
- **"Why is Paul's log-loss huge?"** He puts 0 on draws; the data has lots of draws; `log(0)` is infinity. That *is* the point — Paul's model is structurally wrong.
