---
name: quant-github-snapshot
description: "Where the quant experiment record is on GitHub (pushed 2026-11-28), how to push updates, what it leaves out"
metadata:
  type: reference
---

Private repo `MrNanama/FixedRateRebalancingStrategy`, branch `snapshot-2026-11-28` (commit fc8374a). Local clone: `/mnt/data/snapshots/github-export-2026-11-28`. Push with deploy key `~/.ssh/github_quant` (set `GIT_SSH_COMMAND="ssh -i ~/.ssh/github_quant -o IdentitiesOnly=yes"`).

Start at `results/experiments.csv` (151 runs), `results/loop_ideas.csv`, `README.md`. The user wants these for a presentation and wants no past experiment lost, including unsuccessful ones.

Left out: secrets, market data, position/indicator dumps, factor cache, environments. `/mnt/data/snapshots/quant-2026-11-27/quant-project.tar.zst` is truncated (interrupted).

GRU was later scored on 2021–2023 in further tests, so that period is no longer untouched; see [[quant-holdout-status]], [[quant-further-tests]].
