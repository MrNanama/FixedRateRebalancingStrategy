# Fixed Rate Rebalancing Strategy: version of 2026-11-29

Multi-asset universe, research-paper factor step and the Harvey rebalancing agent.
The earlier version and its experiment record stay on branch `snapshot-2026-11-28`.

## What is here

| Path | Contents |
|---|---|
| `code/rd-agent/` | Full source of the newest branch, `feat/harvey-agent`, including `research/` results |
| `code/branches.bundle` | Git commits of the four local branches on top of upstream microsoft/RD-Agent |
| `code/BRANCHES.txt`, `code/commits.txt` | Commit IDs, upstream base, change summary |
| `code/main-copy-state.txt` | The main copy has uncommitted changes equal to `feat/step1-data-universe`; it is behind the newest version |
| `experiments/harvey_agent/` | Agent round records, controls and LLM spend ledger |
| `experiments/traces/` | Loop traces and session state, one archive per session (the largest is `.tar.zst`) |
| `experiments/paper_readings/` | Saved LLM readings of the research papers |
| `experiments/workspaces.tar.gz`, `console_logs/`, `main_copy/` | Run folders and logs |
| `environment/` | Package versions, Docker image IDs, settings files without keys |
| `notes/`, `claude_sessions/` | Project notes and Claude Code sessions (gzipped JSONL) |

## Results so far (from `code/rd-agent/research/`)

- **Harvey rule, trading test:** FAIL against the rule fixed in advance. Open-to-close at 1 bp per side: Sharpe 0.48.
- **Harvey agent, 35 rounds:** Sharpe on 2003-2016 (seen by the agent) went from 0.67 to 0.81 (round 14) and 0.85 (round 31).
  On 2017-2020: starting rule 0.56, round 14 0.80, round 31 0.72.
- **Luck tests:** both rounds fail the search-luck test (23.15% for round 14, 39.50% for round 31; pass mark under 5%).
  Round 14 passes the timing test on 2017-2020 (0.9%), but not once the early-2020 crash is removed (20.1%).
- **Lou-Polk-Skouras replication, 2014-2020:** PASS (overnight +0.76% a month, t 4.7). The daily overnight trade
  breaks even at about 0.9 bp per side.

US data ends 2020-11-10. 2021-2026 has not been downloaded for this version and is kept for a final look.

## Recovering the code

Quickest: use `code/rd-agent/` directly.

With git history:

    git clone https://github.com/microsoft/RD-Agent.git
    cd RD-Agent
    git fetch /path/to/this-repo/code/branches.bundle 'refs/heads/feat/*:refs/heads/feat/*'
    git checkout feat/harvey-agent

To run it you also need: your own `.env` (see `environment/`), the Python and Docker environments, the Qlib
US data, and the dataset built by `rdagent/scenarios/qlib/experiment/multiasset_data/build.py` (Qlib US data
plus public FRED exchange rates).

## Not included

API keys and signing keys (blanked with `X`, as are the account email and public IP addresses in sessions);
market data and factor files; the factor execution cache and LLM prompt cache; Qlib position and order dumps;
research paper PDFs and the paper excerpt; environments and Docker images. Loading the signed traces with
RD-Agent needs the signing key kept on the VM.
