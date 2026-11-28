---
name: quant-holdout-status
description: Which test periods in the bootcamp RD-Agent(Q) project are already used and which is still sealed
metadata:
  node_type: memory
  type: project
  originSessionId: 1237ac44-1796-4446-967f-aee929d8d804
  modified: 2026-11-26T01:13:24.967Z
---

Project in `~/rdagent-project` (quant bootcamp replication of RD-Agent(Q), arXiv 2505.15155). Data runs to 2026-11-24.

- 2017-01 to 2020-08: used by the loop for selection (not out of sample).
- 2021–2023: opened 2026-11-26. The saved LSTM (15 seeds) failed the pre-set rule: mean excess Sharpe 0.52 beat LightGBM (-0.17) but not the best of 20 random runs (0.94). Script `seedtest/holdout.py`.
- 2024–2026: never evaluated; keep sealed for one final test.

**Why:** tuning against a period turns it into selection data.
**How to apply:** do not load or backtest 2024+ without the user's explicit say-so. Overnight runs started 2026-11-26 log to `~/rdagent-project/overnight/status.log`.
