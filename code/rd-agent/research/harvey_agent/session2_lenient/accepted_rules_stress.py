"""Free stress checks of the accepted rules (diagnostics only, nothing is selected from them)."""
import sys

import numpy as np
import pandas as pd

from rdagent.app.qlib_rd_loop import harvey
from rdagent.scenarios.qlib.timing import backtest
from rdagent.scenarios.qlib.timing.runner import run_position

harvey._configure(0.0)
loop = harvey.TimingLoop.load(sys.argv[1], checkout=False)
scen = loop.trace.scen
data = pd.read_hdf(harvey.WORK / "hidden/daily_pv.h5", key="data").sort_index()
market = backtest.market_frame(data)
rules = {"start": scen.baseline_code}
rules.update({f"round {i + 1}": e.result["code"] for i, (e, f) in enumerate(loop.trace.hist) if f.decision})
pos = {k: run_position(v, scen, data, market) for k, v in rules.items()}
PERIODS = {"2003-2016 (seen)": ("2003-08-01", "2016-12-31"), "2017-2020 (unseen)": ("2017-01-01", "2020-11-10")}
S = backtest.sharpe


def table(title, series_of):
    print(f"\n== {title}")
    print(" " * 34 + "".join(f"{k:>10s}" for k in pos))
    for label, (a, b) in PERIODS.items():
        for sub, fn in series_of(a, b):
            print(f"  {label:18s} {sub:13s}" + "".join(f"{fn(p):10.2f}" for p in pos.values()))


def run(p, a, b, cost=1.0, next_open=False, lag=0):
    return backtest.daily_returns(p.shift(lag).fillna(0.0), market, cost_bp=cost, next_open=next_open).net.loc[a:b]


table("Sharpe by timing, 1 bp", lambda a, b: [
    ("at the close", lambda p: S(run(p, a, b))),
    ("next day", lambda p: S(run(p, a, b, next_open=True))),
    ("one day late", lambda p: S(run(p, a, b, lag=1))),
])
table("Sharpe by cost per side, at the close", lambda a, b: [(f"{c} bp", lambda p, c=c: S(run(p, a, b, cost=c))) for c in (0, 2, 3, 5)])


def calm(r):
    keep = ~(((r.index >= "2008-09-01") & (r.index <= "2009-03-31")) | ((r.index >= "2020-02-20") & (r.index <= "2020-04-30")))
    return r[keep]


table("Sharpe without Sep 2008-Mar 2009 and 20 Feb-30 Apr 2020", lambda a, b: [("calm days", lambda p: S(calm(run(p, a, b))))])
print("\n== Sharpe by year, unseen period (at the close, 1 bp)")
for year in (2017, 2018, 2019, 2020):
    print(f"  {year}" + "".join(f"{S(run(p, f'{year}-01-01', f'{year}-12-31')):10.2f}" for p in pos.values()))
print("  return per year, 2017-2020" + "".join(f"  {run(p, *PERIODS['2017-2020 (unseen)']).mean() * 252:7.2%}" for p in pos.values()))
print("\n== what each accepted step adds on unseen years (return summed over 2017-2020, and share of it from the best 10 days)")
names = list(pos)
for before, after in zip(names, names[1:]):
    d = run(pos[after], *PERIODS["2017-2020 (unseen)"]) - run(pos[before], *PERIODS["2017-2020 (unseen)"])
    index = backtest.block_indices(len(d))
    a = run(pos[after], *PERIODS["2017-2020 (unseen)"]).to_numpy()[index]
    b = run(pos[before], *PERIODS["2017-2020 (unseen)"]).to_numpy()[index]
    share = np.mean(a.mean(1) / a.std(1) > b.mean(1) / b.std(1))
    best = d.sort_values(ascending=False).head(10).sum()
    crash = d.loc["2020-02-20":"2020-04-30"].sum()
    print(f"  {before} -> {after}: total {d.sum():+.2%} | best 10 days {best:+.2%} | 20 Feb-30 Apr 2020 {crash:+.2%} | better in {share:.0%} of resamples")
for name, p in pos.items():
    x = backtest.daily_returns(p, market)
    print(f"  {name}: position traded per year {x.held.diff().abs().sum() / (len(x) / 252):.0f}, break-even cost over all years {x.gross.mean() / (2 * x.held.diff().abs().mean()) * 1e4:.1f} bp")
