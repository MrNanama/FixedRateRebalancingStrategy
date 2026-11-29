# Round 5: rejected

**Change:** Add a 0.05-position-unit no-trade band to the threshold component only. Hold its previous value inside the band and, when the new target moves outside it, trade only to the nearest edge.

**Reason:** The threshold component can call for small position changes on any day. A narrow band tests whether those adjustments earn enough to cover trading costs, while leaving the month-end and first-day trades free to respond immediately.

**Learned from earlier rounds:** Scaling down weak month-end trades improved net Sharpe from 0.673 to 0.717 and beat the prior best in 87.7% of resamples. Applying the same sizing to the first-day reversal reduced turnover but did not improve net Sharpe. Volatility scaling and heavier quarter-end weighting also failed. The next test targets trading costs without changing the scheduled calendar trades.

**Economic mechanism:** Relative stock and bond returns push balanced portfolios away from their target weights. Institutions rebalancing toward those weights sell the outperforming asset and buy the underperforming asset. Scheduled rebalancing can create temporary price pressure near month-end that partly unwinds after the turn.

**Justification:** The band is an execution refinement, not a new return forecast. It assumes that a small difference between the current and desired threshold position may not justify paying the spread-trading cost. The institutional rebalancing signals and their calendar timing are unchanged.

**Formula:** Compute T_t and C_t from adjusted close-to-close simple returns using the current code's threshold_signal and calendar_signal functions unchanged: target 0.60, threshold deltas 0, 0.001, ..., 0.025, and last_day = ($days_to_month_end == 0). Let B_t = -0.5 * T_t / 0.015 be the desired threshold contribution. Initialize H to zero before the first valid return observation, then update H_t = clip(H_{t-1}, B_t - 0.05, B_t + 0.05). On the first trading day of the month ($days_since_month_start == 0), set M_t to the sign of the previous calendar month's C value for $days_to_month_end == 3, using the maximum C if multiple rows qualify and zero if none qualify. On other days with 0 <= $days_to_month_end <= 4, set M_t = clip(-C_t / 0.005, -1, 1). On all other days set M_t = 0. The position decided at close t is clip(H_t + 0.5 * M_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.696, "sharpe_before_costs": 0.764, "sharpe_if_traded_next_open_to_close": 0.497, "return_per_year": 0.0692, "volatility_per_year": 0.0994, "max_drawdown": -0.1125, "position_traded_per_year": 34.3, "average_absolute_position": 0.244, "share_of_days_with_a_position": 1.0}

Against accepted change: Replace the full-size month-end calendar trade with a position that scales linearly with the simulated weight deviation until it reaches the current full size. Leave the threshold signal and first-day reversal unchanged.: {"sharpe_difference": -0.021, "share_of_resamples_better": 0.176, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 96%
Share of days on which the position differs: 100%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions use stock-versus-bond returns to estimate drift from a 60/40 target, trade against that drift as a proxy for institutional rebalancing, and seek a reversal on the first trading day of the month, with a no-trade band on the threshold component.",
 "change_type": "refinement",
 "concerns": "The band matches the proposal, but it applies to the threshold component rather than the total traded position, so calendar changes can still trigger trades. The inherited threshold logic tests pre-return weights, and the calendar logic resets after computing the first post-month-end signal; neither is a literal same-close rebalance.",
 "reasons": "The 0.05 band retains the previous threshold contribution when it is close enough to the desired value and otherwise moves it only to the nearest edge. This is a plausible response to trading costs that leaves the underlying portfolio-drift and calendar signals unchanged."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (refinement): The 0.05 band retains the previous threshold contribution when it is close enough to the desired value and otherwise moves it only to the nearest edge. This is a plausible response to trading costs that leaves the underlying portfolio-drift and calendar signals unchanged.

## Code change

```diff
--- previous best
+++ new
@@ -7,6 +7,7 @@
 WINDOW = 5  # trading days at the end of the month in which the calendar signal is traded
 THRESHOLD_SHARE = 0.5
 CALENDAR_SCALE = 0.005
+NO_TRADE_BAND = 0.05
 
 def drift(weight, stock_return, bond_return):
     grown = weight * (1.0 + stock_return)
@@ -37,7 +38,13 @@
              scale=SCALE, window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
-    m_threshold = -threshold / scale
+    desired = -threshold_share * threshold.to_numpy() / scale
+    held = np.empty(len(desired), dtype=float)
+    h = 0.0
+    for i, b in enumerate(desired):
+        h = np.clip(h, b - NO_TRADE_BAND, b + NO_TRADE_BAND)
+        held[i] = h
+    threshold_position = pd.Series(held, index=stock_returns.index)
 
     first_day = days_since_month_start == 0
     last_week = days_to_month_end.between(0, window - 1) & ~first_day
@@ -50,7 +57,7 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
+    return (threshold_position + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
```
