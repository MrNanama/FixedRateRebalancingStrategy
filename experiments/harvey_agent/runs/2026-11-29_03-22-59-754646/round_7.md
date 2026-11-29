# Round 7: rejected

**Change:** Add a modest long-SPY, short-IEF position over the turn of the month to capture the investment of fresh cash. Leave the threshold, month-end rebalancing, and first-day reversal signals unchanged.

**Reason:** The current rule models transfers between stocks and bonds, but not new money entering both markets with an equity tilt. A single position held across the turn of the month tests that separate source of demand without requiring daily changes to the overlay.

**Learned from earlier rounds:** Scaling down weak month-end rebalancing trades improved net Sharpe, but shrinking the first-day reversal or slowing threshold trades did not. Slow relative momentum added a distinct forecast, but its Sharpe contribution was positive in the first half and negative in the second.

**Economic mechanism:** Payroll-linked retirement contributions and other recurring investment flows can cluster around month boundaries. If those inflows are tilted toward equities and are large relative to the liquidity available when they are invested, they can lift SPY relative to IEF. This is a net-inflow effect, distinct from rebalancing existing assets, and it can occur regardless of which fund outperformed during the month.

**Justification:** The new component is a directional forecast, not a calendar multiplier on the existing rule. It adds a fixed positive spread position during the funding window, reinforcing or offsetting the rebalancing trade depending on its sign. The hypothesis is that equity demand is stronger relative to available liquidity, not that Treasuries receive no inflows.

**Formula:** From paired adjusted closes, compute simple close-to-close returns r_S,t and r_B,t. Define D(w,t) = w*(1+r_S,t) / [w*(1+r_S,t) + (1-w)*(1+r_B,t)]. Initialize 26 stored weights w_delta to 0.60 for delta in {0, 0.001, ..., 0.025}. On each valid return date, calculate d_delta = D(w_delta,t) and T_t = mean(d_delta) - 0.60. Then store 0.60 if abs(w_delta - 0.60) >= delta - 1e-12, and d_delta otherwise; the reset test uses the pre-drift weight. For the calendar portfolio, initialize stored weight v to 0.60 and the previous-month-end flag to false. Calculate C_t = D(v,t) - 0.60, then store v = 0.60 if the previous-month-end flag was true and v = 0.60 + C_t otherwise. Update the flag to whether the current date has $days_to_month_end == 0. On the first trading day of the month ($days_since_month_start == 0), set M_t to the sign of the previous calendar month's C on its date with $days_to_month_end == 3, taking the maximum C if multiple observations qualify and using zero if none qualify. Otherwise, set M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4, and zero on other dates. Set F_t = 0.25 if $days_to_month_end is 0 or 1, or if $days_since_month_start is 0 or 1; otherwise set F_t = 0. The position at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + F_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.748, "sharpe_before_costs": 0.834, "sharpe_if_traded_next_open_to_close": 0.512, "return_per_year": 0.0782, "volatility_per_year": 0.1045, "max_drawdown": -0.111, "position_traded_per_year": 45.3, "average_absolute_position": 0.251, "share_of_days_with_a_position": 1.0}

Against accepted change: Replace the full-size month-end calendar trade with a position that scales linearly with the simulated weight deviation until it reaches the current full size. Leave the threshold signal and first-day reversal unchanged.: {"sharpe_difference": 0.031, "share_of_resamples_better": 0.705, "sharpe_difference_first_half": 0.014, "sharpe_difference_second_half": 0.066, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 99%
Share of days on which the position differs: 19%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions combine return-driven portfolio rebalancing and a first-day reversal with a fixed long-SPY, short-IEF tilt around month boundaries to anticipate recurring equity inflows.",
 "change_type": "new idea",
 "concerns": "The code matches the proposal, but the calendar only proxies for fresh cash: the rule does not observe inflows, their equity tilt, or whether their price impact falls in the next close-to-close interval.",
 "reasons": "The existing signals still use modeled portfolio-weight drift, and the new 0.25 tilt applies only at the last two and first two trading-day closes of each month, when recurring contributions could plausibly favor equities over Treasuries."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The existing signals still use modeled portfolio-weight drift, and the new 0.25 tilt applies only at the last two and first two trading-day closes of each month, when recurring contributions could plausibly favor equities over Treasuries.

## Code change

```diff
--- previous best
+++ new
@@ -19,7 +19,7 @@
     for i, (rs, rb) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy())):
         drifted = drift(weights, rs, rb)
         signal[i] = drifted.mean() - target
-        # the tiny allowance keeps "|w - target| >= delta" true when the two are equal apart from rounding
+        # The tiny allowance preserves threshold equality apart from rounding.
         weights = np.where(np.abs(weights - target) >= deltas - 1e-12, target, drifted)
     return pd.Series(signal, index=stock_returns.index)
 
@@ -50,7 +50,10 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
+
+    funding_window = days_to_month_end.isin([0, 1]) | days_since_month_start.isin([0, 1])
+    funding = 0.25 * funding_window.astype(float)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + funding).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
```
