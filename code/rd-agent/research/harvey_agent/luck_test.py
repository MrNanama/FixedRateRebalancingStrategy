"""Was the final accepted rule luck? (First run after round 14, again after round 35 with the same pass marks.) Uses 2003-2020 only; 2021 onwards is not loaded. No model calls.

PASS MARKS, written before any result of this file was seen:
  A. Timing (2017-2020, unseen by the loop): move the final rule's extra trades (final minus starting rule) to
     every other point in time within the period. The real Sharpe gain must beat at least 95% of those.
  B. Search luck (2003-2016): replay all the rounds with each round's change moved to a random point in time, so it
     keeps its shape but has no real timing, under the same acceptance rule. Fewer than 5% of such worthless
     searches may reach the real final Sharpe.
  C. Constants: multiply each of the round 14 rule's own constants by a random factor between 0.5 and 1.5. At least
     80% of the variants must beat the starting rule in both 2003-2016 and 2017-2020.
Reported without a pass mark: each accepted step on its own, the month-end tilt tried on every other day of the
month, and bootstrap intervals.

    python research/harvey_agent/luck_test.py log/<session>
"""

import runpy
import sys

import numpy as np
import pandas as pd

from rdagent.app.qlib_rd_loop import harvey
from rdagent.scenarios.qlib.timing import backtest
from rdagent.scenarios.qlib.timing.runner import run_position

SIMULATIONS = 2000
DEV = (backtest.START, "2016-12-31")
UNSEEN = ("2017-01-01", "2020-11-10")
CRASH = ("2020-02-20", "2020-04-30")
S = backtest.sharpe


def main(session: str) -> None:
    harvey._configure(0.0)
    loop = harvey.TimingLoop.load(session, checkout=False)
    scen = loop.trace.scen
    data = pd.read_hdf(harvey.WORK / "hidden/daily_pv.h5", key="data").sort_index()
    assert data.index.get_level_values("datetime").max() <= pd.Timestamp(UNSEEN[1])
    market = backtest.market_frame(data)
    dev_days = scen.market.index
    start = run_position(scen.baseline_code, scen, data, market)

    rounds, best = [], start  # (full-period position, position it was compared with, accepted)
    for experiment, feedback in loop.trace.hist:
        position = run_position(experiment.result["code"], scen, data, market)
        assert np.abs(position.loc[dev_days] - experiment.result["position"]).max() < 1e-9
        rounds.append((position, best, bool(feedback.decision)))
        if feedback.decision:
            best = position
    final = best
    accepted = [i + 1 for i, r in enumerate(rounds) if r[2]]
    print(f"rounds {len(rounds)}, accepted {accepted}; data used to {market.index[-1].date()}")

    def net(position, period):
        return backtest.daily_returns(position, market).net.loc[period[0]:period[1]]

    def gain(new, old, period, calm=False):
        a, b = net(new, period), net(old, period)
        if calm:
            keep = ~((a.index >= CRASH[0]) & (a.index <= CRASH[1]))
            a, b = a[keep], b[keep]
        return S(a) - S(b)

    print(f"starting rule Sharpe {S(net(start, DEV)):.3f} / {S(net(start, UNSEEN)):.3f}; "
          f"final {S(net(final, DEV)):.3f} / {S(net(final, UNSEEN)):.3f}  (2003-2016 / 2017-2020)")

    def shifted_gains(new, old, period, calm=False):
        """The Sharpe gain when the extra trades are moved to every other starting point within the period."""
        days = market.index[(market.index >= period[0]) & (market.index <= period[1])]
        extra = (new - old).loc[days].to_numpy()
        values = []
        for offset in range(1, len(days)):
            moved = old.copy()
            moved.loc[days] = (old.loc[days].to_numpy() + np.roll(extra, offset)).clip(-backtest.CAP, backtest.CAP)
            values.append(gain(moved, old, period, calm))
        return np.array(values)

    print("\n== A. timing: real gain against the same extra trades moved in time")
    steps = [("final vs starting rule", final, start)]
    previous = start
    for i in accepted:
        steps.append((f"round {i} step alone", rounds[i - 1][0], previous))
        previous = rounds[i - 1][0]
    results = {}
    for name, new, old in steps:
        for label, period, calm in (("2017-2020", UNSEEN, False), ("2017-2020 without crash", UNSEEN, True),
                                    ("2003-2016 (chosen on it)", DEV, False)):
            real, moved = gain(new, old, period, calm), shifted_gains(new, old, period, calm)
            results[name, label] = share = float(np.mean(moved >= real))
            print(f"  {name:24s} {label:26s} gain {real:+.3f} | moved versions doing as well: {share:6.1%} "
                  f"| moved median {np.median(moved):+.3f}, 95th pct {np.percentile(moved, 95):+.3f}")
    a_share = results["final vs starting rule", "2017-2020"]
    print(f"  PASS MARK A (under 5%): {a_share:.1%} -> {'PASS' if a_share < 0.05 else 'FAIL'}")

    print(f"\n== B. search luck: {len(rounds)} rounds of changes with no real timing, same acceptance rule")
    m = scen.market
    n_dev = len(backtest.daily_returns(scen.baseline_position, m))
    index = backtest.block_indices(n_dev, draws=1000)

    def accepts(new, old):
        x, y = (backtest.daily_returns(p, m).net.to_numpy() for p in (new, old))
        ratio = lambda v: v.mean() / v.std(ddof=1) if v.std() > 0 else 0.0
        middle = len(x) // 2
        if not (ratio(x) > ratio(y) and ratio(x[:middle]) > ratio(y[:middle]) and ratio(x[middle:]) > ratio(y[middle:])):
            return False
        sample = lambda v: v[index].mean(axis=1) / v[index].std(axis=1, ddof=1)
        return np.mean(sample(x) > sample(y)) >= backtest.REQUIRED_SHARE

    overlays = [(position - old).to_numpy() for position, old, _ in rounds]

    def search(offsets):
        current, count = start, 0
        for overlay, offset in zip(overlays, offsets):
            candidate = pd.Series((current.to_numpy() + np.roll(overlay, offset)).clip(-backtest.CAP, backtest.CAP), index=market.index)
            if accepts(candidate.loc[dev_days], current.loc[dev_days]):
                current, count = candidate, count + 1
        return current, count

    check, count = search([0] * len(overlays))
    print(f"  sanity check, unmoved changes: accepted {count}, final Sharpe {S(net(check, DEV)):.3f} (real: {len(accepted)}, {S(net(final, DEV)):.3f})")
    rng = np.random.default_rng(0)
    outcomes = []
    for _ in range(SIMULATIONS):
        current, count = search(rng.integers(63, len(market) - 63, size=len(overlays)))
        outcomes.append((count, S(net(current, DEV)), gain(current, start, UNSEEN)))
    counts, dev, unseen = np.array(outcomes).T
    real_dev, real_unseen = S(net(final, DEV)), gain(final, start, UNSEEN)
    b_share = float(np.mean(dev >= real_dev))
    print(f"  {SIMULATIONS} worthless searches: changes accepted on average {counts.mean():.1f} (at least one in {np.mean(counts > 0):.0%}; "
          f"{len(accepted)} or more in {np.mean(counts >= len(accepted)):.1%})")
    print(f"  their final 2003-2016 Sharpe: median {np.median(dev):.3f}, 95th pct {np.percentile(dev, 95):.3f}, max {dev.max():.3f}; real {real_dev:.3f}")
    print(f"  their 2017-2020 gain: median {np.median(unseen):+.3f}, 95th pct {np.percentile(unseen, 95):+.3f}; real {real_unseen:+.3f}")
    print(f"  reaching the real 2003-2016 Sharpe: {b_share:.2%} | reaching both real numbers: {np.mean((dev >= real_dev) & (unseen >= real_unseen)):.2%}")
    print(f"  PASS MARK B (under 5%): {b_share:.2%} -> {'PASS' if b_share < 0.05 else 'FAIL'}")

    print("\n== C. constants of the round 14 rule changed at random")
    rule = runpy.run_path("rdagent/scenarios/qlib/timing/baseline_strategy.py", run_name="x")
    T = rule["threshold_signal"](market.spy_return, market.ief_return)
    C = rule["calendar_signal"](market.spy_return, market.ief_return, market.to_end == 0)
    month = market.index.to_period("M")
    reference = C.where(market.to_end == 3).groupby(month).max()
    reversal = pd.Series(np.sign(reference.reindex(month - 1).to_numpy()), index=market.index).fillna(0.0)
    opens, closes = (data[c].unstack("instrument").reindex(market.index).astype(float) for c in ("$open", "$close"))
    day_move = np.log(closes / opens)
    intraday = day_move["SPY"] - day_move["IEF"]

    def build(size=0.005, fade=0.20, floor=0.005, width=0.015, tilt=0.25, tilt_day=1, tilt_sign=-1):
        calendar = (-C / size).clip(-1, 1).where(market.to_end <= 4, 0.0)
        calendar = calendar.where(market.since_start != 0, reversal)
        fade_part = (-fade * np.sign(intraday) * ((intraday.abs() - floor) / width).clip(0, 1)).fillna(0.0)
        tilt_part = tilt_sign * tilt * (market.to_end == tilt_day)
        return (-0.5 * T / 0.015 + 0.5 * calendar + fade_part + tilt_part).clip(-backtest.CAP, backtest.CAP)

    difference = (build() - rounds[13][0]).loc[backtest.START:].abs().max()
    print(f"  rebuilt rule vs the agent's code, largest difference: {difference:.2e}")
    assert difference < 1e-9
    base = (S(net(start, DEV)), S(net(start, UNSEEN)))
    variants = []
    for _ in range(500):
        factors = rng.uniform(0.5, 1.5, 5)
        p = build(*(np.array([0.005, 0.20, 0.005, 0.015]) * factors[:4]), tilt=0.25 * factors[4])
        variants.append((S(net(p, DEV)), S(net(p, UNSEEN))))
    variants = np.array(variants)
    c_share = float(np.mean((variants[:, 0] > base[0]) & (variants[:, 1] > base[1])))
    for j, label in enumerate(("2003-2016", "2017-2020")):
        v = variants[:, j]
        print(f"  {label}: variants median {np.median(v):.3f}, range {v.min():.3f} to {v.max():.3f}; beat the starting rule ({base[j]:.3f}) in {np.mean(v > base[j]):.0%}")
    print(f"  PASS MARK C (at least 80% beat it in both): {c_share:.0%} -> {'PASS' if c_share >= 0.8 else 'FAIL'}")

    print("\n== month-end tilt tried on other days (gain over the same rule without a tilt; 40 choices of day and direction)")
    plain = build(tilt=0.0)
    table = {(day, sign): (gain(build(tilt_day=day, tilt_sign=sign), plain, DEV), gain(build(tilt_day=day, tilt_sign=sign), plain, UNSEEN))
             for day in range(20) for sign in (-1, 1)}
    for j, label in enumerate(("2003-2016 (chosen on it)", "2017-2020")):
        real = table[1, -1][j]
        rank = 1 + sum(v[j] > real for v in table.values())
        print(f"  {label:26s} chosen tilt gain {real:+.3f}, rank {rank} of 40")

    print("\n== bootstrap 95% intervals, 2017-2020")
    a, b = net(final, UNSEEN), net(start, UNSEEN)
    idx = backtest.block_indices(len(a), draws=10000)
    ratio = lambda v: v.to_numpy()[idx].mean(1) / v.to_numpy()[idx].std(1, ddof=1) * np.sqrt(252)
    for label, sample in (("final rule Sharpe", ratio(a)), ("gain over starting rule", ratio(a) - ratio(b))):
        low, high = np.percentile(sample, [2.5, 97.5])
        print(f"  {label:24s} {low:+.2f} to {high:+.2f}; above zero in {np.mean(sample > 0):.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
