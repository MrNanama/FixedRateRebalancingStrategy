# Fixed Rate Rebalancing Strategy: experiment record

Snapshot taken 2026-11-28 of a quant bootcamp replication of RD-Agent(Q) (arXiv 2505.15155).

## Start here

| File | Contents |
|---|---|
| `results/experiments.csv` | One row per saved training run (151: 144 with full metrics, 7 without), with model, market, periods, seed, metrics and folder |
| `results/loop_ideas.csv` | One row per recorded RD-Agent loop (81): idea, reasoning, tasks, outcome and the loop's own feedback |
| `results/evaluations.csv` | Scores of saved predictions and random-signal baselines |
| `results/analysis/` | Output of `analyze.py` (15-seed summary) and `analyze_full.py` (yearly and rolling windows), rerun on saved files for this snapshot |

## Phases

| Phase (`phase` column) | Runs | Notes |
|---|---|---|
| `rdagent_loop` | 49 | 43 with metrics, 6 without. 81 loop records: 41 with a backtest result, 34 with an idea but no result, 6 with no idea recorded |
| `seedtest` | 24 | LSTM: 15 seeds on 2017-2020, plus 9 rolling-window retrainings |
| `overnight_train` | 4 | 3 LightGBM walk-forward runs; 1 LSTM run with no result |
| `seedtest2` | 20 | The loop's GRU with and without two added factors, 10 seeds each |
| `further_tests` | 54 | Other markets (CSI500, NASDAQ100) and periods |

## Headline numbers

All are excess Sharpe / information ratio against the index, after costs. `experiments.csv` uses Qlib's
information ratio; `evaluations.csv` uses mean/std of daily excess return x sqrt(252). They differ slightly.

**Best loop backtests (2017-01 to 2020-08, a period used for selection):**
LSTM 1.52 (`53920ccd...`), GRU 1.37 (`6a119a63...`), GRU 1.27 (`e836dc43...`).

**Seed sensitivity, same period:**
- Best LSTM rerun with 15 seeds: mean 0.69, range 0.14 to 1.40. The original run (1.57 on this measure) beat all 15.
- GRU, 10 seeds: 1.07 +/- 0.46. With SMA_10 and RSI_14 added: 1.13 +/- 0.29. The first 10 LSTM seeds on the same measure: 0.65 +/- 0.37.

**Holdout 2021-2023, LSTM, rule fixed in advance (beat LightGBM and the best of 20 random runs): FAILED.**

| 15-seed mean | Seed ensemble | LightGBM | Random mean | Best random |
|---|---|---|---|---|
| 0.52 | 0.47 | -0.17 | -0.03 | 0.94 |

**Further tests (rule in `experiments/further_tests/PLAN.md`: GRU seed mean beats LightGBM-20 and best random):**

| Cell | GRU mean | LightGBM-20 | Best random | Result against rule |
|---|---|---|---|---|
| CSI500 2017-2020, retrained | 1.07 | 0.73 | -0.59 | beats both |
| CSI300 2013-2016, retrained | 1.82 | 1.81 | 0.38 | beats both, 0.01 above LightGBM |
| NASDAQ100 2017 to 2020-10, retrained | -0.65 | -1.17 | -0.32 | fails |
| CSI300 2021 | 1.07 | 1.55 | not in tables | below LightGBM |
| CSI300 2022 | 0.80 | -0.25 | not in tables | above LightGBM only |
| CSI300 2023 | -1.65 | -1.43 | not in tables | below LightGBM |

Transfer scores of saved models (no retraining) are in `evaluations.csv` under cells starting `xfer_`.

## Caveats to keep in a presentation

- 2017-01 to 2020-08 was used to choose models. It is not out of sample.
- 2021-2023 was opened for the LSTM holdout and later scored again for the GRU, so it is no longer untouched.
- CSI 2024 onwards has not been evaluated and is kept for one final test.
- US data lacks some delisted members (survivorship bias); index benchmarks are assumed price-only.

## Layout

- `experiments/rdagent_loop/backtests/`: workspaces with saved runs (code, config, metrics, model, predictions)
- `experiments/rdagent_loop/coding_attempts.tar.gz`: code and logs from the other workspaces
- `experiments/rdagent_loop/traces/`: the loop's records, one archive per session (signed Python pickles: loading them with RD-Agent needs the signing key kept on the VM, and the few settings records that had a key blanked no longer pass the check; `loop_ideas.csv` has the readable content)
- `experiments/rdagent_loop/console_logs/`, `result_cache.tar.gz`
- `experiments/{seedtest,seedtest2,overnight,further_tests}/`: scripts, configs, logs, metrics, saved models
- `code/`: local changes to microsoft/RD-Agent (patch, base commit, changed files)
- `environment/`: package versions, Docker image IDs, original copies of edited files
- `notes/`, `claude_sessions/`: project notes and past Claude Code sessions (gzipped JSONL)

## Not included

API keys and the signing key (blanked with `X`, along with the account email and public IP addresses in
sessions); market data and files derived directly from it (`*.h5`, factor tables, `label.pkl`); Qlib position
and order-indicator dumps; the factor execution cache; conda environment and Docker images; the paper PDF.

This is a record of results, not enough on its own to rerun everything.
