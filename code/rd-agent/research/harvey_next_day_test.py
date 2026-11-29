"""Do the rebalancing signals predict stocks minus bonds? (Harvey, Mazzoleni, Melone, eq. 1, 3 and 4.)

Uses SPY and IEF for the paper's S&P 500 and 10-year Treasury futures. Horizon 1 is the paper's: the signal at
the close of day t against the return from t to t+1, which assumes trading at the very close the signal is
computed from. Horizon 2 waits one day (the return from t+1 to t+2), the horizon RD-Agent's backtest uses.
Standard errors are heteroskedasticity-robust (HC1), as in the paper.

Run inside the Qlib image:  python research/harvey_next_day_test.py
"""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.data import D

FOLDER = Path(__file__).resolve().parents[1] / "rdagent/scenarios/qlib/experiment/pinned_factors/harvey_2025_rebalancing"
PERIODS = {
    "all 2003-2020": ("2003-08-01", "2020-11-10"),
    "2003-2007": ("2003-08-01", "2007-12-31"),
    "2008-2014": ("2008-01-01", "2014-12-31"),
    "2015-2016": ("2015-01-01", "2016-12-31"),
    "2017-2020": ("2017-01-01", "2020-11-10"),
}
CRISES = (("2008-09-01", "2009-03-31"), ("2020-02-20", "2020-04-30"))


def ols(y: pd.Series, x: pd.DataFrame) -> pd.DataFrame:
    frame = pd.concat([y.rename("y"), x], axis=1).dropna()
    design = np.column_stack([np.ones(len(frame)), frame[x.columns].to_numpy(float)])
    target = frame["y"].to_numpy(float)
    inverse = np.linalg.pinv(design.T @ design)
    beta = inverse @ design.T @ target
    residual = target - design @ beta
    n, k = design.shape
    cov = n / (n - k) * inverse @ (design.T * residual**2) @ design @ inverse
    out = pd.DataFrame({"coef": beta, "se": np.sqrt(np.diag(cov))}, index=["const", *x.columns])
    out["t"] = out.coef / out.se
    out.attrs.update(n=n, r2=1 - residual.var() / target.var())
    return out


def main() -> None:
    qlib.init(provider_uri="~/.qlib/qlib_data/us_data", region="us")
    close = D.features(["SPY", "IEF"], ["$close"], start_time="2002-07-30", end_time="2020-11-10")["$close"]
    close = close.unstack("instrument").dropna().astype(float)
    returns = close.pct_change().dropna()
    stocks, bonds = returns["SPY"], returns["IEF"]
    calendar = pd.DatetimeIndex(D.calendar(start_time="1999-12-31", end_time="2020-11-10"))
    to_end = pd.Series(calendar, index=calendar).groupby(calendar.to_period("M")).cumcount(ascending=False)
    to_end[calendar.to_period("M") == calendar[-1].to_period("M")] = np.nan  # the last month is incomplete
    to_end = to_end.reindex(returns.index)

    threshold_file = runpy.run_path(str(FOLDER / "harvey_threshold_signal.py"))
    calendar_file = runpy.run_path(str(FOLDER / "harvey_calendar_signal.py"))
    gap = stocks - bonds
    x = pd.DataFrame(index=returns.index)
    x["Threshold"] = threshold_file["threshold_signal"](stocks, bonds)
    x["Calendar"] = calendar_file["calendar_signal"](stocks, bonds, to_end == 0)
    x["week4"] = (to_end <= 4).astype(float).where(to_end.notna())
    x["Calendar*week4"] = x["Calendar"] * x["week4"]
    horizons = [*range(11, 21), 21, 42, 63, 126, 252]
    x["Momentum"] = sum(np.sign(gap.rolling(h).sum()) for h in horizons) / len(horizons)
    x.loc[gap.rolling(252).sum().isna(), "Momentum"] = np.nan
    x["Ret"] = gap

    print(f"data: SPY and IEF daily, {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"signal standard deviation: Threshold {x.Threshold.std():.5f} | Calendar {x.Calendar.std():.5f}")

    def table(horizon, keep, label):
        y = gap.shift(-horizon)
        one = ols(y[keep], x.loc[keep, ["Threshold"]])
        cal = ols(y[keep], x.loc[keep, ["Calendar", "week4", "Calendar*week4"]])
        full = ols(y[keep], x.loc[keep, ["Threshold", "Calendar", "week4", "Calendar*week4", "Momentum", "Ret"]])
        sd_t, sd_c = x.loc[keep, "Threshold"].std(), x.loc[keep & (x.week4 == 1), "Calendar"].std()
        month_end_slope = cal.coef["Calendar"] + cal.coef["Calendar*week4"]
        print(
            f"{label:22s} h={horizon} n={full.attrs['n']:5d} | Threshold alone {one.coef['Threshold']:+.3f} (t {one.t['Threshold']:+.2f}), "
            f"{one.coef['Threshold'] * sd_t * 1e4:+6.1f}bp per sd | Calendar*week4 {cal.coef['Calendar*week4']:+.3f} (t {cal.t['Calendar*week4']:+.2f}), "
            f"month-end {month_end_slope * sd_c * 1e4:+6.1f}bp per sd | paper-style: Thr {full.coef['Threshold']:+.3f} (t {full.t['Threshold']:+.2f}) "
            f"Cal*w4 {full.coef['Calendar*week4']:+.3f} (t {full.t['Calendar*week4']:+.2f}) Cal {full.coef['Calendar']:+.3f} (t {full.t['Calendar']:+.2f}) "
            f"Mom {full.coef['Momentum']:+.4f} (t {full.t['Momentum']:+.2f})"
        )

    print("\nPAPER (1997-2023, futures), h=1: Thr -0.414 (t -3.61) | Cal*week4 -0.303 (t -3.75) | Cal +0.055 (t +0.78) | Mom +0.0023 (t +3.8)")
    print("\nStocks minus bonds on day t+h")
    for horizon in (1, 2):
        for name, (a, b) in PERIODS.items():
            keep = pd.Series((x.index >= a) & (x.index <= b), index=x.index) & x.Momentum.notna()
            table(horizon, keep, name)
        calm = pd.Series(x.index >= "2003-08-01", index=x.index)
        for a, b in CRISES:
            calm &= ~((x.index >= a) & (x.index <= b))
        table(horizon, calm, "all, without crises")
        print()

    print("Day t+1 split at the open: overnight (close t to open t+1) and daytime (open t+1 to close t+1)")
    opens = D.features(["SPY", "IEF"], ["$open"], start_time="2002-07-30", end_time="2020-11-10")["$open"]
    opens = opens.unstack("instrument").reindex(close.index).astype(float)
    night = (opens / close.shift(1) - 1).reindex(returns.index)
    day = (close / opens - 1).reindex(returns.index)
    for name, (a, b) in PERIODS.items():
        keep = pd.Series((x.index >= a) & (x.index <= b), index=x.index) & x.Momentum.notna()
        parts = []
        for label, leg in (("overnight", night), ("daytime", day)):
            y = (leg["SPY"] - leg["IEF"]).shift(-1)
            one = ols(y[keep], x.loc[keep, ["Threshold"]])
            full = ols(y[keep], x.loc[keep, ["Threshold", "Calendar", "week4", "Calendar*week4", "Momentum", "Ret"]])
            parts.append(f"{label}: Thr alone {one.coef['Threshold']:+.3f} (t {one.t['Threshold']:+.2f}) | paper-style Thr {full.coef['Threshold']:+.3f} "
                         f"(t {full.t['Threshold']:+.2f}) Cal*w4 {full.coef['Calendar*week4']:+.3f} (t {full.t['Calendar*week4']:+.2f})")
        print(f"  {name:14s} " + "  ||  ".join(parts))

    keep = pd.Series(x.index >= "2003-08-01", index=x.index)
    print("\nEach leg separately, Threshold alone, all years (paper: stocks about -16bp, bonds about +4bp per sd)")
    for horizon in (1, 2):
        for label, leg in (("stocks (SPY)", stocks), ("bonds (IEF)", bonds)):
            r = ols(leg.shift(-horizon)[keep], x.loc[keep, ["Threshold"]])
            print(f"  h={horizon} {label:13s} {r.coef['Threshold'] * x.loc[keep, 'Threshold'].std() * 1e4:+6.1f}bp per sd (t {r.t['Threshold']:+.2f})")

    print("\nThreshold: t-statistic by reset band, h=1 | h=2, all years (paper figure 2: about -4 to -3 for 0-2.5%)")
    for delta in (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04):
        s = threshold_file["threshold_signal_one"](stocks, bonds, delta)
        t = [ols(gap.shift(-h)[keep], s[keep].to_frame("s")).t["s"] for h in (1, 2)]
        print(f"  band {delta:5.1%}: {t[0]:+.2f} | {t[1]:+.2f}")
    print("\nCalendar x last-N-days: t-statistic of the interaction, h=1 | h=2 (paper figure 3: strongest at N=4-5, about -3)")
    for n in range(1, 11):
        dummy = (to_end <= n - 1).astype(float).where(to_end.notna())
        design = pd.DataFrame({"C": x.Calendar, "C*D": x.Calendar * dummy, "D": dummy})
        t = [ols(gap.shift(-h)[keep], design[keep]).t["C*D"] for h in (1, 2)]
        print(f"  last {n:2d} days: {t[0]:+.2f} | {t[1]:+.2f}")


if __name__ == "__main__":
    main()
