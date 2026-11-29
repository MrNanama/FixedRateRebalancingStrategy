"""Trading test of the paper's front-running strategy (Harvey, Mazzoleni, Melone, section 4) on SPY and IEF.

Position (long SPY and short IEF by the same amount when positive), decided at the close of day t:

    w_t = (m_threshold + m_calendar) / 2
    m_threshold = -Threshold_t / 1.5%
    m_calendar  = sign(-Calendar_t)           in the last five trading days of a month
                = sign(Calendar_{4th-last day of the previous month})   on the first trading day of a month
                = 0                           otherwise

Three ways of earning it:
    open to close   enter at the open of day t+1, exit at its close (what we propose to trade)
    paper timing    held from the close of day t to the close of t+1 (assumes trading at the signal's own close)
    one day late    held from the close of t+1 to the close of t+2 (the horizon RD-Agent's backtest uses)

Costs are c per unit traded, per side, on each of the two funds. Open to close trades in and out every day
(traded: 4 |w|); the close-to-close versions trade the change in position (traded: 2 |change in w|).
Borrowing and financing costs of the short leg are not included.

PASS RULE, fixed before any result was seen: open to close, after 1 basis point per side, must have
(a) a positive Sharpe ratio over all years with a 95% bootstrap interval above zero, and
(b) a positive Sharpe ratio in 2017-2020.

Run inside the Qlib image:  python research/harvey_trading_test.py
"""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "rdagent/scenarios/qlib/experiment/pinned_factors/harvey_2025_rebalancing"
START, END = "2003-08-01", "2020-11-10"
PERIODS = {"all 2003-2020": (START, END), "2003-2007": (START, "2007-12-31"), "2008-2014": ("2008-01-01", "2014-12-31"),
           "2015-2016": ("2015-01-01", "2016-12-31"), "2017-2020": ("2017-01-01", END)}
CRISES = (("2008-09-01", "2009-03-31"), ("2020-02-20", "2020-04-30"))
COSTS_BP = (0.0, 0.5, 1.0, 2.0, 5.0)
BASE_COST_BP = 1.0


def positions(threshold: pd.Series, calendar: pd.Series, to_end: pd.Series) -> pd.DataFrame:
    """The paper's modified signals and combined position for each decision day t."""
    m_threshold = -threshold / 0.015
    m_calendar = pd.Series(0.0, index=threshold.index)
    last_week = to_end <= 4
    m_calendar[last_week] = np.sign(-calendar[last_week])
    month = threshold.index.to_period("M")
    first_day = pd.Series(month, index=threshold.index).ne(pd.Series(month, index=threshold.index).shift(1))
    fourth_last = calendar.where(to_end == 3)
    previous = fourth_last.groupby(month).max().shift(1)  # one value per month, moved to the following month
    reversal = pd.Series(previous.reindex(month).to_numpy(), index=threshold.index)
    m_calendar[first_day] = np.sign(reversal[first_day]).fillna(0.0)
    return pd.DataFrame({"threshold": m_threshold, "calendar": m_calendar, "combined": (m_threshold + m_calendar) / 2})


def sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else float("nan")


def bootstrap_interval(r: pd.Series, block: int = 20, draws: int = 4000) -> tuple[float, float]:
    values = r.to_numpy()
    rng = np.random.default_rng(0)
    n = len(values)
    starts = rng.integers(0, n, size=(draws, n // block + 1))
    index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    samples = values[index]
    ratios = samples.mean(axis=1) / samples.std(axis=1, ddof=1) * np.sqrt(252)
    return tuple(np.percentile(ratios, [2.5, 97.5]))


def stats(r: pd.Series) -> str:
    total = r.cumsum()
    drawdown = (total - total.cummax().clip(lower=0)).min()
    return f"return {r.mean() * 252:+6.2%}/yr  vol {r.std() * np.sqrt(252):5.2%}  Sharpe {sharpe(r):+5.2f}  max drawdown {drawdown:6.1%}"


def main() -> None:
    import qlib  # imported here so the rule can be tested without Qlib installed
    from qlib.data import D

    qlib.init(provider_uri="~/.qlib/qlib_data/us_data", region="us")
    raw = D.features(["SPY", "IEF"], ["$close", "$open"], start_time="2002-07-30", end_time=END)
    close = raw["$close"].unstack("instrument").dropna().astype(float)
    opens = raw["$open"].unstack("instrument").reindex(close.index).astype(float)
    returns = close.pct_change().dropna()
    calendar_days = pd.DatetimeIndex(D.calendar(start_time="1999-12-31", end_time=END))
    to_end = pd.Series(calendar_days, index=calendar_days).groupby(calendar_days.to_period("M")).cumcount(ascending=False)
    to_end[calendar_days.to_period("M") == calendar_days[-1].to_period("M")] = np.nan
    to_end = to_end.reindex(returns.index)

    threshold_file = runpy.run_path(str(FOLDER / "harvey_threshold_signal.py"))
    calendar_file = runpy.run_path(str(FOLDER / "harvey_calendar_signal.py"))
    threshold = threshold_file["threshold_signal"](returns["SPY"], returns["IEF"])
    calendar = calendar_file["calendar_signal"](returns["SPY"], returns["IEF"], to_end == 0)
    w = positions(threshold, calendar, to_end)

    intraday = (close / opens - 1).reindex(returns.index)
    gap = returns["SPY"] - returns["IEF"]
    day_gap = intraday["SPY"] - intraday["IEF"]
    # each series is indexed by the day the return is earned; held[t] is the position in force on that day
    modes = {"open to close": (day_gap, 1), "paper timing": (gap, 1), "one day late": (gap, 2)}

    def run(signal: str, mode: str, cost_bp: float) -> pd.DataFrame:
        leg_gap, lag = modes[mode]
        held = w[signal].shift(lag)
        traded = 4 * held.abs() if mode == "open to close" else 2 * held.diff().abs()
        out = pd.DataFrame({"gross": held * leg_gap, "traded": traded, "held": held})
        out["net"] = out.gross - cost_bp * 1e-4 * out.traded
        return out.loc[START:END].dropna()

    def calm(index: pd.DatetimeIndex) -> np.ndarray:
        keep = np.ones(len(index), bool)
        for a, b in CRISES:
            keep &= ~((index >= a) & (index <= b))
        return keep

    print(f"data: SPY and IEF, trading days {START} to {END}")
    opens_check = (opens / close.shift(1) - 1).loc[START:END]
    print(f"open-price check: days with open equal to previous close SPY {np.mean(opens_check.SPY.abs() < 1e-7):.1%}, "
          f"IEF {np.mean(opens_check.IEF.abs() < 1e-7):.1%}; largest intraday move SPY {intraday.SPY.loc[START:END].abs().max():.1%}, "
          f"IEF {intraday.IEF.loc[START:END].abs().max():.1%}")
    base = run("combined", "open to close", 0)
    print(f"position size |w|: average {base.held.abs().mean():.2f}, 99th percentile {base.held.abs().quantile(0.99):.2f}, maximum {base.held.abs().max():.2f}")
    print("paper (1997-2023, futures, paper timing, before costs): return +10.20%/yr  vol 9.17%  Sharpe +1.11")

    print("\n== PASS RULE: combined, open to close, 1 bp per side")
    main_run = run("combined", "open to close", BASE_COST_BP)
    low, high = bootstrap_interval(main_run.net)
    recent = sharpe(main_run.net.loc["2017-01-01":])
    print(f"all years: Sharpe {sharpe(main_run.net):+.2f}, 95% interval [{low:+.2f}, {high:+.2f}] | 2017-2020: Sharpe {recent:+.2f}")
    print(f"(a) {'met' if sharpe(main_run.net) > 0 and low > 0 else 'NOT met'}   (b) {'met' if recent > 0 else 'NOT met'}   "
          f"VERDICT: {'PASS' if sharpe(main_run.net) > 0 and low > 0 and recent > 0 else 'FAIL'}")

    print("\n== combined strategy by timing and cost per side (all years)")
    for mode in modes:
        gross = run("combined", mode, 0)
        breakeven = gross.gross.mean() / gross.traded.mean() * 1e4
        row = "  ".join(f"{c:g}bp: {sharpe(run('combined', mode, c).net):+.2f}" for c in COSTS_BP)
        low, high = bootstrap_interval(gross.gross)
        print(f"{mode:14s} Sharpe {row}  | break-even {breakeven:5.2f}bp | before costs {gross.gross.mean() * 252:+.2%}/yr, interval [{low:+.2f}, {high:+.2f}]")

    for mode in ("open to close", "paper timing"):
        for cost in (0.0, BASE_COST_BP):
            print(f"\n== combined, {mode}, {cost:g} bp per side, by period")
            r = run("combined", mode, cost).net
            for name, (a, b) in PERIODS.items():
                print(f"  {name:20s} {stats(r.loc[a:b])}")
            print(f"  {'all, without crises':20s} {stats(r[calm(r.index)])}")

    print("\n== parts of the strategy, open to close (all years | 2017-2020)")
    for signal in ("threshold", "calendar", "combined"):
        for cost in (0.0, BASE_COST_BP):
            r = run(signal, "open to close", cost).net
            print(f"  {signal:9s} {cost:g}bp: Sharpe {sharpe(r):+.2f} | {sharpe(r.loc['2017-01-01':]):+.2f}   {r.mean() * 252:+.2%}/yr")

    r = run("combined", "open to close", BASE_COST_BP).net
    best = r.sort_values(ascending=False)
    print("\n== concentration (combined, open to close, 1 bp)")
    print(f"total {r.sum():+.1%} | best 10 days {best.head(10).sum():+.1%} | best 20 days {best.head(20).sum():+.1%} | "
          f"without best 10 days {r.drop(best.head(10).index).sum():+.1%} | skew {r.skew():+.1f}")
    print("by year: " + "  ".join(f"{y}:{v:+.1%}" for y, v in r.groupby(r.index.year).sum().items()))

    print("\n== for comparison, buy and hold (same days)")
    for name, series in (("SPY", returns.SPY), ("IEF", returns.IEF), ("60/40", 0.6 * returns.SPY + 0.4 * returns.IEF)):
        s = series.loc[START:END]
        print(f"  {name:6s} {stats(s)} | 2017-2020 Sharpe {sharpe(s.loc['2017-01-01':]):+.2f}")
    spy = returns.SPY.reindex(r.index)
    print(f"correlation of the strategy with SPY: {r.corr(spy):+.2f}")


if __name__ == "__main__":
    main()
