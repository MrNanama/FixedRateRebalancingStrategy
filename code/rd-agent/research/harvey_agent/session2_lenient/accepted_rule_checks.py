"""Free checks of the accepted rule on the development sample only: independent rebuild, sensitivity, halves."""
import runpy
import sys

import numpy as np
import pandas as pd

from rdagent.app.qlib_rd_loop import harvey
from rdagent.scenarios.qlib.timing import backtest

harvey._configure(0.0)
loop = harvey.TimingLoop.load(sys.argv[1], checkout=False)
scen = loop.trace.scen
print("rounds:", len(loop.trace.hist), "accepted:", [i + 1 for i, (_, f) in enumerate(loop.trace.hist) if f.decision])
experiment = next(e for e, f in loop.trace.hist if f.decision)
position, base, m = experiment.result["position"], scen.baseline_position, scen.market
rule = runpy.run_path("rdagent/scenarios/qlib/timing/baseline_strategy.py", run_name="x")
T = rule["threshold_signal"](m.spy_return, m.ief_return)
C = rule["calendar_signal"](m.spy_return, m.ief_return, m.to_end == 0)
month = m.index.to_period("M")


def rebuild(scale):
    calendar = pd.Series(0.0, index=m.index)
    week = m.to_end <= 4
    calendar[week] = np.sign(-C[week]) if scale is None else (-C[week] / scale).clip(-1, 1)
    reference = C.where(m.to_end == 3).groupby(month).max()
    first = m.since_start == 0
    calendar[first] = np.sign(pd.Series(reference.reindex(month - 1).to_numpy(), index=m.index)[first]).fillna(0.0)
    return (0.5 * (-T / 0.015) + 0.5 * calendar).clip(-1.5, 1.5)


print("accepted code vs independent rebuild of its formula, largest difference:", float((rebuild(0.005) - position).abs().max()))
print("rebuild without the new sizing vs starting rule:", float((rebuild(None) - base).abs().max()))
print("sensitivity of the new constant (development Sharpe; starting rule has full size, i.e. scale near 0):")
for scale in (None, 0.001, 0.0025, 0.004, 0.005, 0.006, 0.0075, 0.01, 0.015, 0.02):
    p = rebuild(scale)
    print(f"  scale {'sign' if scale is None else scale}: Sharpe {backtest.metrics(p, m)['sharpe']:.3f}")
a, b = backtest.daily_returns(position, m).net, backtest.daily_returns(base, m).net
for start, end in (("2003-08-01", "2007-12-31"), ("2008-01-01", "2009-12-31"), ("2010-01-01", "2016-12-31")):
    x, y = a.loc[start:end], b.loc[start:end]
    print(f"  {start[:4]}-{end[:4]}: starting {backtest.sharpe(y):.2f} accepted {backtest.sharpe(x):.2f}")
yearly = (a - b).groupby(a.index.year).sum()
print("yearly extra return:", {int(k): round(float(v) * 100, 2) for k, v in yearly.items()}, "| total", round(float((a - b).sum()) * 100, 2), "%")
d = rebuild(None) - base
days = d[d.abs() > 1e-9].index
print("  differing days:", len(days), [str(x.date()) for x in days[:8]])
print("  at those days (to_end, since_start):", [(float(m.to_end[x]), float(m.since_start[x])) for x in days[:8]])
print("  rows around the first:", [(str(x.date()), float(m.since_start[x])) for x in m.index[max(0, m.index.get_loc(days[0]) - 2): m.index.get_loc(days[0]) + 2]])
print("  Sharpe starting rule", round(backtest.metrics(base, m)["sharpe"], 4), "| same rule with calendar-field first day", round(backtest.metrics(rebuild(None), m)["sharpe"], 4))
week = m.to_end <= 4
k = float((-C[week] / 0.005).clip(-1, 1).abs().mean())
def flat(weight):
    p = rebuild(None)
    calendar = np.sign(-C).where(week & (m.since_start != 0), 0.0)
    return (p - 0.5 * (1 - weight) * calendar).clip(-1.5, 1.5)
print(f"average size of the new month-end trade, relative to the old: {k:.2f}")
for w in (1.0, round(k, 2), 0.5, 0.25, 0.0):
    p = flat(w)
    print(f"  plain shrink of the month-end trade to {w}: Sharpe {backtest.metrics(p, m)['sharpe']:.3f} | against accepted: {backtest.improvement(position, p, m)}")
