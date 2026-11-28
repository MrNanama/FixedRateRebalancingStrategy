---
name: quant-further-tests
description: "Robustness tests of the loop's GRU on other markets and periods, started 2026-11-26 23:37 UTC"
metadata:
  node_type: memory
  type: project
  originSessionId: 1237ac44-1796-4446-967f-aee929d8d804
  modified: 2026-11-26T23:39:50.608Z
---

`~/rdagent-project/further_tests/` (on `/mnt/data/rdagent-store`). `PLAN.md` holds the pass rule and settings fixed before results. `run_all.sh`: scores saved models (NASDAQ100, CSI300 2021–23, CSI500) into `eval/results.csv`, then retrains `queue.txt` into `results.tsv`. `status.log` ends with `ALLDONE`. Stop: `touch further_tests/STOP; docker stop ftrain feval`.

US data downloaded to `/mnt/data/rdagent-store/us_data_download/` ends 2020-11-10. CSI 2024–2026 stays sealed.

See [[quant-overnight-run]], [[quant-holdout-status]].
