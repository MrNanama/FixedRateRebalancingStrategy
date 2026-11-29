"""Alpha and excess Sharpe ratio of the loop's rules, 2003-2020 (2021 onwards is not loaded; no model calls).

The strategy is long one fund and short the other, so its daily return after 1 bp costs is already a return in
excess of cash (assuming the collateral earns the Treasury bill rate; no borrowing fee). Benchmarks are SPY, IEF
and 60/40 in excess of the 3-month Treasury bill (FRED series DTB3, csv path given as the second argument).

alpha: annualised intercept of a daily regression, t-statistic with Newey-West errors (20 lags).
excess Sharpe over a benchmark: Sharpe ratio of (strategy return - benchmark excess return).

    python research/harvey_agent/alpha.py log/<session> <dtb3.csv>
"""

import sys

import numpy as np
import pandas as pd

from rdagent.app.qlib_rd_loop import harvey
from rdagent.scenarios.qlib.timing import backtest
from rdagent.scenarios.qlib.timing.runner import run_position

PERIODS = {"2003-2016 (seen by the agent)": (backtest.START, "2016-12-31"),
           "2017-2020 (unseen)": ("2017-01-01", "2020-11-10"), "2003-2020": (backtest.START, "2020-11-10")}
S = backtest.sharpe


def regression(y: np.ndarray, factors: np.ndarray, lags: int = 20):
    """Intercept and slopes of y on factors, with Newey-West standard errors."""
    x = np.column_stack([np.ones(len(y)), factors])
    inverse = np.linalg.inv(x.T @ x)
    coefficients = inverse @ x.T @ y
    scores = x * (y - x @ coefficients)[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    errors = np.sqrt(np.diag(inverse @ meat @ inverse))
    return coefficients, errors


def main(session: str, bills: str) -> None:
    harvey._configure(0.0)
    loop = harvey.TimingLoop.load(session, checkout=False)
    scen = loop.trace.scen
    data = pd.read_hdf(harvey.WORK / "hidden/daily_pv.h5", key="data").sort_index()
    market = backtest.market_frame(data)
    assert market.index[-1] <= pd.Timestamp("2020-11-10")
    rate = pd.read_csv(bills, parse_dates=["observation_date"], index_col="observation_date")["DTB3"]
    rate = pd.to_numeric(rate, errors="coerce").dropna()
    # the rate known the day before, per trading day
    cash = rate.reindex(rate.index.union(market.index)).ffill().shift(1).reindex(market.index) / 100 / 252
    assert cash.loc[backtest.START:].notna().all()
    spy, ief = market.spy_return - cash, market.ief_return - cash
    benchmarks = {"SPY": spy, "IEF": ief, "60/40": 0.6 * spy + 0.4 * ief}

    rules = {"starting rule": scen.baseline_code}
    rules.update({f"round {n}": loop.trace.hist[n - 1][0].result["code"] for n in (14, 31)})
    positions = {name: run_position(code, scen, data, market) for name, code in rules.items()}

    for label, (a, b) in PERIODS.items():
        print(f"\n================ {label}")
        returns = {name: backtest.daily_returns(p, market).net.loc[a:b] for name, p in positions.items()}
        days = returns["starting rule"].index
        print("benchmarks, Sharpe in excess of cash: "
              + ", ".join(f"{k} {S(v.loc[days]):.2f}" for k, v in benchmarks.items())
              + f" | average bill rate {cash.loc[days].mean() * 252:.2%}")
        for name, r in returns.items():
            print(f"\n{name}: Sharpe {S(r):.3f}, return {r.mean() * 252:+.2%}/yr, volatility {r.std() * np.sqrt(252):.2%}")
            models = [(k, [v]) for k, v in benchmarks.items()] + [("SPY and IEF together", [spy, ief])]
            if name != "starting rule":
                models.append(("the starting rule", [returns["starting rule"]]))
            for model, factors in models:
                matrix = np.column_stack([f.loc[days].to_numpy() for f in factors])
                c, e = regression(r.loc[days].to_numpy(), matrix)
                residual = r.loc[days].to_numpy() - matrix @ c[1:]
                betas = ", ".join(f"{v:+.2f}" for v in c[1:])
                print(f"   alpha against {model:22s} {c[0] * 252:+6.2%}/yr (t {c[0] / e[0]:+.2f}) | beta {betas:13s} "
                      f"| alpha / remaining volatility {c[0] * 252 / (residual.std(ddof=1) * np.sqrt(252)):.2f}")
            others = dict(benchmarks)
            if name != "starting rule":
                others["the starting rule"] = returns["starting rule"]
            print("   excess Sharpe over " + " | ".join(f"{k} {S(r - v.loc[days]):+.2f}" for k, v in others.items()))

    print("\n================ entering at the next open instead, alpha against SPY and IEF together")
    cash_free = np.column_stack([spy, ief])
    for label, (a, b) in PERIODS.items():
        cells = []
        for name, p in positions.items():
            r = backtest.daily_returns(p, market, next_open=True).net.loc[a:b]
            c, e = regression(r.to_numpy(), pd.DataFrame(cash_free, index=market.index).loc[r.index].to_numpy())
            cells.append(f"{name} {c[0] * 252:+.2%} (t {c[0] / e[0]:+.2f})")
        print(f"  {label:30s} " + " | ".join(cells))


if __name__ == "__main__":
    main(*sys.argv[1:3])
