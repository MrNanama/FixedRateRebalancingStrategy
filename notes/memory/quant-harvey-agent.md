---
name: quant-harvey-agent
description: "RD-Agent loop that improves the Harvey rebalancing rule with economic checks; built 2026-11-29; 35 rounds, $4.69 spent, luck not ruled out; 2021-2026 still sealed"
metadata:
  node_type: memory
  type: project
  originSessionId: 1237ac44-1796-4446-967f-aee929d8d804
  modified: 2026-11-29T03:00:08.355Z
---

Purpose (user, 2026-11-29): see whether RD-Agent can reason economically and develop an existing strategy instead of building ML black boxes; reproducing Sharpe matters less. The user said an earlier test of theirs gave Sharpe about 0.60 over 2004-2026.

Built on branch `feat/harvey-agent` (worktree `RD-Agent/.claude/worktrees/step1-universe`, not pushed, not in the main copy): `python -m rdagent.app.qlib_rd_loop.harvey prepare|controls|run|evaluate` (needs PYTHONPATH = worktree). User-approved cap $5 total, ledger `git_ignore_folder/harvey/spend.jsonl`. Records in `research/harvey_agent/`.

**Data periods:** loop sees 2003-2016 only; 2017-2020 via `evaluate` for accepted changes; 2021-2026 not downloaded yet, open once at the very end.

**Rules since 2026-11-29 (user's request):** accept if Sharpe after costs improves (80% of resamples) and a lenient reviewer finds the whole rule still grounded in economics; the paper is a start, not a limit; no testable predictions (removed); gpt-6.2-sol for proposing, coding and review; keep costs low.

Controls under these rules: both mined-day rules rejected, three genuine changes approved. Five rounds (session `log/2026-11-29_03-22-59-754646`): only round 3 accepted (month-end trade sized by drift), dev Sharpe 0.673 -> 0.717. On 2017-2020 it matched the starting rule (0.56 vs 0.56), now looked at once. Free check: plainly halving the month-end trade gives 0.734, so the gain is not shown to come from the sizing idea. All five ideas were adjustments of the paper's signals. 

**Rounds 6-15 (user approved: ask for new return sources; accept only with a gain in both halves of 2003-2016):** accepted 8 (fade the day's open-to-close SPY-IEF move) and 14 (long IEF/short SPY into month's last day). Dev Sharpe 0.67 -> 0.81; unseen 2017-2020 0.56 -> 0.80, but about 80% of round 8's extra unseen return came 20 Feb-30 Apr 2020 (without it 0.26 -> 0.32). Rule saved as `research/harvey_agent/session2_lenient/best_rule_round_14.py`. $1.84 of $5 spent. 

**Luck tests of round 14 (`research/harvey_agent/luck_test_results.txt`):** unseen timing test passed (0.9%), without early-2020 not significant (20%); search-luck FAILED (23% of worthless 15-round searches reach dev 0.81); constants robust; month-end tilt weak on unseen. Unseen Sharpe 95% interval includes zero.

**Overnight 2026-11-29 (done):** rounds 16-35, only 31 accepted (SPY skewness tilt): dev 0.81 -> 0.85, 2017-2020 0.80 -> 0.72; luck tests on it fail (timing 12.7%, search 39.5%; worthless searches accept 3.8 changes vs real 4). Total spent $4.69 of $5. No process left running. Recommended: stop training; open 2021-2026 once on start, round 14 (named primary beforehand) and round 31; awaiting the user.

**Alpha (2026-11-29, `research/harvey_agent/alpha_results.txt`, excess of T-bill):** round 31 vs 60/40: 2003-2016 +7.3%/yr (t 2.6), 2017-2020 +4.4% (t 0.6), excess Sharpe +0.20 / -0.01; its own unseen Sharpe 0.72 is below 60/40's 0.90.

(Earlier: first session used predictions and a strict reviewer; its one round was rejected, see `research/harvey_agent/round_1.md`.)

Related: [[quant-step1-universe]], [[quant-holdout-status]]
