---
name: quant-overnight-run
description: RD-Agent overnight loop (stopped 2026-11-26) and the follow-up seed test of its two best runs
metadata:
  node_type: memory
  type: project
  originSessionId: 1237ac44-1796-4446-967f-aee929d8d804
  modified: 2026-11-26T12:40:07.876Z
---

The overnight loop (`~/rdagent-project/overnight/run_forever.sh`) was stopped at the user's request 2026-11-26 12:38 UTC: 30 backtests, $4.43 of the $10 LLM cap. Best excess Sharpe 1.37 (workspace `6a119a63`) and 1.27 (`e836dc43`); same model file, the 1.37 adds SMA_10 and RSI_14.

Seed test finished 2026-11-26 19:56 UTC (`~/rdagent-project/seedtest2/results.tsv`, seeds 1–10, 2017–2020): GRU model excess IR 1.07 ± 0.46; with SMA_10+RSI_14 1.13 ± 0.29 (paired difference 0.06 ± 0.14, no clear factor effect); old LSTM 0.67 ± 0.34. Not yet scored on 2021–2023.

`RD-Agent_workspace` and `pickle_cache` are bind-mounted from `/mnt/data/rdagent-store` (fstab, backup `/etc/fstab.bak-20261126`).

See [[quant-holdout-status]].
