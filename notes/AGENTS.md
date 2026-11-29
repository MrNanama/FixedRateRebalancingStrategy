# R&D-Agent(Q) — Project Onboarding for Agents

Read this first. It summarizes the project so you don't need to re-read the whole paper.

## What this project is

A mini-project for a quant trading bootcamp. It reproduces/studies **R&D-Agent(Q)** — a Microsoft Research Asia specialization of the open-source **RD-Agent** framework for automated quantitative-finance research.

- Paper: *R&D-Agent-Quant: A Multi-Agent Framework for Data-Centric Factors and Model Joint Optimization* (Li et al., NeurIPS 2025), arXiv:2505.15155v2
- Official code: https://github.com/microsoft/RD-Agent (the Qlib scenario lives under `rdagent/scenarios/qlib/`)
- Backtesting/data platform it builds on: Microsoft **Qlib** (https://github.com/microsoft/qlib)

## Files in this directory

| Path | Contents |
|---|---|
| `AGENTS.md` | This document |
| `paper/paper.pdf` | The paper (13 pages incl. appendix, downloaded from arXiv) |
| `paper/paper.txt` | Plain-text extraction of the PDF (formulas/tables are mangled; use the PDF for exact figures). Appendix A–E are after ~line 900; prompts for each unit are in Appendix E |

No code has been written yet. Update the "Project status" section below as work proceeds.

## Core idea in one paragraph

An LLM-driven closed loop automates quant research. Each iteration it picks whether to improve **factors** (alpha signals) or the **model** (predictor), proposes a hypothesis, turns it into code, backtests it in Qlib, and feeds results back. A contextual bandit decides factor-vs-model each round. Outputs are executable code + backtest metrics (not LLM-generated trading signals), which is the paper's answer to hallucination/interpretability concerns.

## The five units (the loop)

1. **Specification Unit** — Defines scenario as tuple S = (B, D, F, M): background/priors, data interface, required output format, execution environment (Qlib). Any candidate must map data D → output F and run in M. Prompts expose only *schema-level* info, never raw data or date splits (leakage mitigation).
2. **Synthesis Unit** — Generates the next hypothesis from history: h(t+1) = G(H, F), conditioned on action (factor/model) and SOTA set. Builds a "knowledge forest" of ideas: refine on success, structurally change on failure. Factor hypotheses split into multiple subtasks; a model hypothesis maps to one task.
3. **Implementation Unit — Co-STEER** — Code-generation agent. A scheduling agent orders tasks via a dependency DAG (topological order; repeated failures raise a task's complexity so simpler tasks go first). An implementation agent writes code using a growing knowledge base of (task, code, feedback) triples, retrieving similar past fixes by embedding similarity (text-embedding-ada-002). Max 10 inner debug iterations per task; implementation timeout 600 s.
4. **Validation Unit** — Factors: drop redundant ones whose max time-averaged correlation with any SOTA factor ≥ **0.99**, then backtest combined with the current SOTA (or baseline) model in Qlib. Models: backtest paired with the current SOTA factor set. Timeout 3600 s.
5. **Analysis Unit** — Judges the experiment vs SOTA, adds winners to SOTA(action), writes feedback for Synthesis, and picks the next action with a **contextual two-armed Thompson-sampling bandit** (8-dim performance state vector, linear reward, Bayesian linear model per arm, arms = {factor, model}). The bandit beat LLM-based and random scheduling in ablation.

## Experimental setup (paper)

- **Data**: CSI 300 (China A-shares). Train 2008-01-01→2014-12-31, valid 2015-01-01→2016-12-31, test 2017-01-01→2020-08-01. Extra out-of-sample: CSI 500 and NASDAQ 100 with train 2008–2021, valid 2022–2023, test 2024–Jun 2025.
- **Three configs**: *R&D-Factor* (LightGBM fixed, evolve factors from Alpha 20 start), *R&D-Model* (Alpha 20 fixed, evolve models), *R&D-Agent(Q)* (joint). 6 h per single-axis run, 12 h for joint.
- **Baselines**: factor libs Alpha 101/158/360, AutoAlpha; models Linear, MLP, LightGBM, XGBoost, CatBoost, DoubleEnsemble, GRU, LSTM, ALSTM, Transformer, PatchTST, iTransformer, Mamba, TRA, MASTER, GATs. Baseline results = median over 5 seeds.
- **Label**: 1-day forward return, cross-sectionally z-scored per day. Features: robust (median/MAD) cross-sectional z-score, forward-fill + cross-sectional-mean imputation.
- **Strategy**: daily rank on predicted return; sell all at open of t+1 and buy top 50 (CSI) with retention of consistently high-ranked names; price-limit 0.095; buy cost 0.05%, sell 0.15%, min fee 5 CNY. NASDAQ 100: top 20, 0.1% cost, no price limits.
- **Metrics**: IC, ICIR, Rank IC, Rank ICIR (predictive); ARR, IR (= Sharpe here, since benchmark = risk-free), MDD, Calmar (strategy).
- **LLM settings**: GPT-4o / GPT-4o-mini (temp 0.8, 4096 tokens, streaming); o3-mini / o3 / GPT-4.1 (temp 1.0, 10k tokens). Also o1 and o4-mini in extra experiments.
- **Alpha 20**: 20 hand-picked Alpha 158 factors (RESI5, WVMA5, RSQR5, KLEN, CORR5, …; full formulas in paper Table 5). Fundamental fields (Table 6) come from Wind; market data is generated by `rdagent/scenarios/qlib/experiment/factor_data_template/generate.py`.

## Headline results (CSI 300, Table 1)

| Method | IC | ARR | IR | MDD |
|---|---|---|---|---|
| Alpha 158 (best classic factor lib on ARR) | 0.0341 | 5.70% | 0.85 | -7.7% |
| MASTER (strong DL baseline) | 0.0215 | 8.96% | 1.34 | -8.5% |
| R&D-Factor (GPT-4o) | 0.0489 | 14.61% | 1.68 | -7.5% |
| R&D-Model (o3-mini) | 0.0469 | 10.09% | 1.70 | -6.9% |
| R&D-Agent(Q) (o3-mini) | 0.0532 | 14.21% | 1.74 | -7.4% |

Claims: ~2× ARR vs benchmark factor libraries with ~70% fewer factors; cost under $10 per run; bandit ablation (Table 3): IC 0.0532 / ARR 14.21% vs LLM-scheduler 0.0476 / 10.09% vs random 0.0445 / 8.97%. Out-of-sample on CSI 500 / NASDAQ 100 the R&D-Agent variants still lead on IR and MDD (e.g. o4-mini joint IR 2.17 on CSI 500, 1.77 on NASDAQ 100).

## Caveats to keep in mind

- Absolute numbers are from the authors' setup (their data, costs, hardware: 4× RTX A6000). Don't expect exact reproduction; LLM stochasticity alone makes runs differ.
- Factor-axis optimization gave bigger gains than model-axis early on; the model branch mostly helps drawdown.
- The authors state the framework relies solely on the LLM's internal financial knowledge, and the paper's disclaimer says generated factors/models must be independently risk-tested before real use. This is research/education, not trading advice.
- Fundamental data requires a Wind terminal subscription; for the bootcamp you likely need to use price/volume (Qlib CN/US data) only.
- Transaction cost for NASDAQ 100 is described as 0.1% in one place and "as opposed to 0.5% in CSI 300" in another, which conflicts with the 0.05%/0.15% in C.4.2 — likely a typo in the paper.

## Where to look in the paper

- Method: Section 2 (pp. 3–5); algorithms for Co-STEER and the bandit: Appendix A
- Formal pipeline definition: Appendix B
- Hyperparameters, baselines, metrics, trading strategy: Appendix C
- Extra markets, ablations, factor analysis, Co-STEER pass@k, cost: Appendix D
- Prompts for every unit: Appendix E

## Project status

- [x] Paper downloaded and summarized
- [ ] Environment setup (Qlib + RD-Agent install, LLM API key, data)
- [ ] Run R&D-Factor / R&D-Model / joint loop
- [ ] Compare against baselines and write up

Agents: when you add code or results, record locations and decisions here.
