"""Do overnight and daytime returns persist from one month to the next? (Lou, Polk, Skouras 2019, table 1.)

Stocks are the NASDAQ100 members that have prices. On the last day of each month they are ranked by that month's
compounded overnight return (or daytime return) and split into fifths. Over the next month the top fifth minus
the bottom fifth is measured separately overnight and in the daytime, equally weighted (the paper uses value-
weighted tenths of nearly all US stocks, 1993-2013).

    daytime   = close / open - 1
    overnight = (1 + close-to-close) / (1 + daytime) - 1     (dividends fall in the overnight part, as in the paper)

Fixed before any result was seen:
  * Cleaning: a stock-day whose open lies outside that day's low-high range is a data error; it and the next
    day's overnight return are dropped. No return is removed for being large.
  * A stock needs 15 usable days in the ranking month; it must be a member on the ranking day.
  * REPLICATION RULE, judged on 2014-2020 (after the paper's sample): ranked on past overnight returns, the next
    month's overnight spread is positive with t above 2, AND the daytime spread is negative.
  * t-statistics use Newey-West standard errors with 12 monthly lags, as in the paper.
Trading: long the top fifth and short the bottom fifth overnight only (buy at the close, sell at the next open),
re-ranked monthly. Per unit of capital on each side, 4 units are traded each day, so with a cost of c per unit
traded per side the daily profit is the overnight spread minus 4c.

Run inside the Qlib image:  python research/lou_polk_skouras_test.py
"""

import numpy as np
import pandas as pd

PERIODS = {"2008-2013 (paper overlap)": ("2008-01-01", "2013-12-31"), "2014-2020 (TEST)": ("2014-01-01", "2020-11-10"),
           "all 2008-2020": ("2008-01-01", "2020-11-10")}
MIN_DAYS = 15
COSTS_BP = (0.0, 1.0, 2.0, 3.0, 5.0)
RANGE_TOLERANCE = 0.001


def components(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame):
    """Daily overnight and daytime returns (dates x stocks), with data errors removed."""
    bad = (open_ > high * (1 + RANGE_TOLERANCE)) | (open_ < low * (1 - RANGE_TOLERANCE))
    daytime = close / open_ - 1
    overnight = (close / close.shift(1)) / (1 + daytime) - 1
    daytime = daytime.mask(bad)
    overnight = overnight.mask(bad | bad.shift(1, fill_value=False))
    return overnight, daytime, bad


def monthly(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compounded return and number of usable days per calendar month."""
    month = returns.index.to_period("M")
    total = np.expm1(np.log1p(returns).groupby(month).sum(min_count=1))
    return total, returns.notna().groupby(month).sum()


def form_groups(past: pd.DataFrame, days: pd.DataFrame, member_at_end: pd.DataFrame, groups: int = 5):
    """For each holding month: which stocks are in the top and bottom group, using only the month before."""
    eligible = past.where((days >= MIN_DAYS) & member_at_end)
    rank = eligible.rank(axis=1, pct=True, method="first")
    top = (rank > 1 - 1 / groups).shift(1, fill_value=False)
    bottom = (rank <= 1 / groups).shift(1, fill_value=False)
    return top.astype(bool), bottom.astype(bool)


def spread(held: pd.DataFrame, top: pd.DataFrame, bottom: pd.DataFrame) -> pd.Series:
    """Top-group average minus bottom-group average of the holding month's returns."""
    result = held.where(top).mean(axis=1) - held.where(bottom).mean(axis=1)
    return result[(top.sum(axis=1) >= 5) & (bottom.sum(axis=1) >= 5)]


def newey_west_t(series: pd.Series, lags: int = 12) -> float:
    x = series.dropna().to_numpy()
    n = len(x)
    if n < lags + 2:
        return float("nan")
    u = x - x.mean()
    variance = u @ u / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return float(x.mean() / np.sqrt(variance / n))


def daily_overnight_spread(overnight: pd.DataFrame, top: pd.DataFrame, bottom: pd.DataFrame) -> pd.Series:
    month = overnight.index.to_period("M")
    t = top.reindex(month).fillna(False).astype(bool).set_axis(overnight.index)
    b = bottom.reindex(month).fillna(False).astype(bool).set_axis(overnight.index)
    result = overnight.where(t).mean(axis=1) - overnight.where(b).mean(axis=1)
    return result[(t.sum(axis=1) >= 5) & (b.sum(axis=1) >= 5)].dropna()


def main() -> None:
    import qlib  # imported here so the calculations can be tested without Qlib installed
    from qlib.data import D

    qlib.init(provider_uri="~/.qlib/qlib_data/multiasset_data", region="us")
    start, end = "2007-11-01", "2020-11-10"
    names = D.list_instruments(D.instruments("nasdaq100"), start_time=start, end_time=end, as_list=True)
    raw = D.features(names, ["$open", "$high", "$low", "$close"], start_time=start, end_time=end).astype(float)
    wide = {c: raw[c].unstack("instrument").sort_index() for c in raw.columns}
    close = wide["$close"]
    overnight, daytime, bad = components(wide["$open"], wide["$high"], wide["$low"], close)
    inside = D.features(D.instruments("nasdaq100"), ["$close"], start_time=start, end_time=end)["$close"].unstack("instrument")
    member = inside.reindex(index=close.index, columns=close.columns).notna()
    month = close.index.to_period("M")
    member_at_end = member.groupby(month).last()

    night_m, night_n = monthly(overnight)
    day_m, day_n = monthly(daytime)
    held_close = (1 + night_m) * (1 + day_m) - 1

    member_bad = (bad & member).loc["2008-01-01":]
    print(f"data: {len(names)} symbols, {close.index[0].date()} to {close.index[-1].date()}; usable members per day "
          f"{(member & overnight.notna()).sum(axis=1).loc['2008-01-01':].median():.0f} (median)")
    print(f"cleaning: {int(member_bad.sum().sum())} member stock-days dropped as errors; by symbol: "
          f"{member_bad.sum().sort_values(ascending=False).head(4).astype(int).to_dict()}")
    clean_night = overnight.where(member).stack()
    clean_day = daytime.where(member).stack()
    print(f"after cleaning: sd overnight {clean_night.std():.2%}, daytime {clean_day.std():.2%}, "
          f"|overnight|>25% left: {int((clean_night.abs() > 0.25).sum())}")
    print("\nPAPER 1993-2013, tenths, per month: ranked on past overnight -> overnight +3.47% (t 16.6), daytime -3.24% (t -9.3)")
    print("                                    ranked on past daytime   -> overnight -1.81% (t -8.4), daytime +2.19% (t 6.7)")

    def report(groups, label, ov, dy, extreme=None):
        night_total, night_count = monthly(ov)
        day_total, day_count = monthly(dy)
        both = (1 + night_total) * (1 + day_total) - 1
        for signal_name, past, count in (("past overnight", night_total, night_count), ("past daytime", day_total, day_count)):
            top, bottom = form_groups(past, count, member_at_end, groups)
            series = {k: spread(v, top, bottom) for k, v in (("overnight", night_total), ("daytime", day_total), ("close-to-close", both))}
            print(f"  [{label}] ranked on {signal_name}")
            for period, (a, b) in PERIODS.items():
                cells = []
                for k, s in series.items():
                    part = s[(s.index >= pd.Period(a, "M")) & (s.index <= pd.Period(b, "M")) & (s.index >= pd.Period("2008-01", "M"))]
                    cells.append(f"{k} {part.mean():+.2%} (t {newey_west_t(part):+.2f})")
                print(f"    {period:26s} months {len(part):3d} | " + " | ".join(cells))

    print("\n== MAIN (fifths), next-month top minus bottom")
    report(5, "main", overnight, daytime)

    top, bottom = form_groups(night_m, night_n, member_at_end, 5)
    night_spread = spread(night_m, top, bottom)
    day_spread = spread(day_m, top, bottom)
    test_n = night_spread[night_spread.index >= pd.Period("2014-01", "M")]
    test_d = day_spread[day_spread.index >= pd.Period("2014-01", "M")]
    passed = test_n.mean() > 0 and newey_west_t(test_n) > 2 and test_d.mean() < 0
    print(f"\n== REPLICATION RULE (2014-2020): overnight {test_n.mean():+.2%} (t {newey_west_t(test_n):+.2f}), daytime {test_d.mean():+.2%}"
          f"  ->  VERDICT: {'PASS' if passed else 'FAIL'}")

    # placebo: the same calculation with random rankings of the same eligible stocks
    rng = np.random.default_rng(0)
    placebo = []
    for _ in range(500):
        noise = pd.DataFrame(rng.random(night_m.shape), index=night_m.index, columns=night_m.columns)
        t_, b_ = form_groups(noise.where(night_m.notna()), night_n, member_at_end, 5)
        s = spread(night_m, t_, b_)
        placebo.append(s[s.index >= pd.Period("2014-01", "M")].mean())
    placebo = np.array(placebo)
    print(f"placebo, 500 random rankings, 2014-2020 overnight spread: mean {placebo.mean():+.3%}, 99th percentile {np.percentile(placebo, 99):+.2%}, "
          f"share at least as large as the real one {np.mean(placebo >= test_n.mean()):.1%}")

    print("\n== TRADING the overnight spread (ranked on past overnight), per day")
    daily = daily_overnight_spread(overnight, top, bottom).loc["2008-01-01":]
    for period, (a, b) in PERIODS.items():
        r = daily.loc[a:b]
        breakeven = r.mean() / 4 * 1e4
        row = "  ".join(f"{c:g}bp: {(r - 4 * c * 1e-4).mean() * 252:+.1%}/yr (Sharpe {(r - 4 * c * 1e-4).mean() / r.std() * np.sqrt(252):+.2f})" for c in COSTS_BP)
        print(f"  {period:26s} gross {r.mean() * 1e4:+.2f}bp/day | break-even {breakeven:.2f}bp per side\n      {row}")
    print("  by year (before costs): " + "  ".join(f"{y}:{v:+.0%}" for y, v in daily.groupby(daily.index.year).sum().items()))

    print("\n== ROBUSTNESS (reported only; not part of the verdict)")
    report(3, "thirds", overnight, daytime)
    big = (overnight.abs() > 0.25) | (daytime.abs() > 0.25)
    report(5, "also dropping any move above 25%", overnight.mask(big), daytime.mask(big))


if __name__ == "__main__":
    main()
