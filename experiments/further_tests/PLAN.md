# Further tests of the loop's GRU (written before any of these results were seen)
Pass rule, per cell: GRU seed-mean excess Sharpe (after costs, vs the cell's index) must exceed BOTH the
LightGBM 20-feature baseline AND the best of 20 random-signal runs in that cell.
Also reported: gap to random mean, IC, and Qlib's stock GRU / LightGBM-158 where run.
Nothing after 2023-12-31 is evaluated (CSI300/CSI500 2024-2026 stays sealed). US data ends 2020-11-10.
NASDAQ100 settings (fixed in advance): top 20, drop 2, 0.05% each side, no price limit, benchmark ^NDX.
Caveats: US data lacks some delisted members (survivorship bias); index benchmarks are assumed price-only.
