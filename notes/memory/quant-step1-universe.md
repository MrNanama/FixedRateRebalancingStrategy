---
name: quant-step1-universe
description: "Three-step RD-Agent extension; Step 1 done and CSI300 removed 2026-11-28; Step 2 waits for the user's confirmation"
metadata:
  node_type: memory
  type: project
  originSessionId: 1237ac44-1796-4446-967f-aee929d8d804
  modified: 2026-11-28T18:21:01.637Z
---

User gave a three-step spec: (1) NASDAQ100 + bond + FX universe and calendar features, (2) feed research PDFs through `fin_factor_report`, (3) optional economic-mechanism fields and a critic gate on SOTA. **Do one step at a time; start the next only after the user confirms.**

State 2026-11-28: changes **applied (uncommitted) to the main copy** `~/rdagent-project/RD-Agent` at the user's request; run from there. Also committed on branch `feat/step1-data-universe` (worktree `.claude/worktrees/step1-universe`, kept). Nothing pushed (`origin` is microsoft/RD-Agent); user wants the GitHub snapshot left alone. Undo in main: `git diff --binary snapshot/2026-11-27 feat/step1-data-universe | git apply -R`.
- Step 1 committed, then the user asked that CSI300 no longer be usable: `multiasset` is now the only universe (no env switch), and `cn_data` was deleted (copy in the restore point; its `restore.sh data` would bring it back). The main checkout still has old CSI300 code and cannot run until the branch is applied.
- US data ends 2020-11-10.

Survivorship fixes committed 2026-11-28 (same branch): 11 verified renames in `multiasset_data/build.py` (2008 coverage 67% -> 73%); backtest benchmark is now equal-weight priced NASDAQ100 members, with `ndx.*` extra metrics. After rebuilding the dataset, delete `pickle_cache` and the factor-data folders (cache keys ignore data changes). The only full fix would be paid delisted-stock data.

**Step 2** (2026-11-29, branch `feat/step2-reports`, same worktree), **not yet applied to the main copy** (applying also needs `QLIB_FACTOR_REPORT_FOLDER` in main `.env`, and copying the worktree's `git_ignore_folder/paper_cache` so paid readings are reused). `fin_factor_report` now runs ONE loop informed by all PDFs in `/home/azureuser/research-papers` (14, untrusted). Full run cost $3.72; combining step alone ~$0.02. CLI option is `--report-folder`.

Known weaknesses: hypothesis rests on only 2-3 papers (others judged unrelated); only 6 of 14 papers give computable signals; market-wide signals cannot rank instruments. Look-ahead check added and committed 2026-11-29 (`factor_coder/past_data_check.py`). User approved widening paper coverage (stronger model finds themes, test each); design question (sequential per-theme loops vs adaptive allocation) awaiting the user's choice. Wait for confirmation before Step 3.

**Harvey focus** (2026-11-29, committed on `feat/step2-reports`): user wants only Harvey et al. for now (worktree `.env` points the report folder at it). Hand-written signals in `experiment/pinned_factors/harvey_2025_rebalancing/`, used via `--pinned-factors`; SPY added to the pool (shared dataset rebuilt). `research/harvey_next_day_test.py`: paper regression reproduces at next-day timing (Threshold -0.416 vs paper -0.414; Calendar*week4 -0.277 vs -0.303), vanishes with a full-day delay, mostly survives open-to-close on day t+1, weak 2017-2020. Trading test run 2026-11-29 (`research/harvey_trading_test.py`, rule fixed in advance): **FAIL**. Open-to-close at 1bp/side Sharpe 0.48, 95% CI [-0.03, 0.92]; 2017-2020 0.69; gains mostly 2008 and 2020; excluding crises 0.07; break-even 2.3bp. Do not tune on this data. Untouched data would be after 2023-03 (end of paper sample), not yet downloaded.

**Lou-Polk-Skouras** (2026-11-29, `research/lou_polk_skouras_test.py`): rule fixed in advance **PASSED** on 2014-2020 (after the paper's sample): past-overnight sort, next month top-minus-bottom overnight +0.76% (t 4.7), daytime -0.65%, close-to-close ~0. Daytime sort did not hold 2014-2020. Daily overnight trading breaks even at ~0.9bp/side, so not profitable at realistic cost. Data: BMC (and some VIP) opens are corrupt in the dataset; they also sit in the training pool.

Open concern to raise before Step 3: long-only cross-sectional TopK with cross-sectional label normalisation cannot properly score timing/shorting mechanisms.

Cleanup the same day, at the user's request: all past runs, logs and caches deleted (see [[quant-github-snapshot]], [[quant-restore-point]]). `/mnt/data/snapshots` was kept.
