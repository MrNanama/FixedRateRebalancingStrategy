# Round 4: rejected

**Change:** Apply the same capped linear sizing to the first-day reversal that the current rule uses for the month-end trade, keeping the reversal's direction, timing, and reference observation unchanged.

**Reason:** The accepted change reduced exposure to weak month-end signals. The reversal leg still turns a tiny reference deviation into a full-size trade, which can add risk and turnover without much expected unwind. Reusing the existing scale tests this idea without introducing a new parameter.

**Learned from earlier rounds:** Sizing the month-end trade by allocation drift rather than taking a full position on its sign raised net Sharpe from 0.673 to 0.717 and improved it in 87.7% of resamples. Volatility scaling and giving quarter-ends more weight did not improve on the baseline. The first-day reversal still takes a full position even when its reference deviation is near zero.

**Economic mechanism:** Balanced portfolios sell the asset that has become overweight and buy the one that has become underweight. Scheduled rebalancing can create temporary price pressure near month-end, and some of that pressure can unwind after the month turns.

**Justification:** A small pre-month-end allocation deviation implies less trading is needed to restore target weights, so it should generally leave less price pressure to unwind. The change uses the magnitude of the existing proxy rather than assuming every nonzero deviation warrants the same reversal exposure.

**Formula:** Use adjusted close-to-close simple returns and the current code's threshold_signal and calendar_signal unchanged, with target 0.60, threshold deltas 0, 0.001, ..., 0.025, and last_day = ($days_to_month_end == 0). Call their outputs T_t and C_t. On the first trading day of a month ($days_since_month_start == 0), let A be the previous calendar month's C value on the day with $days_to_month_end == 3, using the current code's monthly maximum if there are multiple qualifying observations. Set M_t = clip(A / 0.005, -1, 1), or zero if A is unavailable. On all other days with 0 <= $days_to_month_end <= 4, set M_t = clip(-C_t / 0.005, -1, 1). Otherwise set M_t = 0. The position at close t is clip(0.5 * (-T_t / 0.015) + 0.5 * M_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.712, "sharpe_before_costs": 0.789, "sharpe_if_traded_next_open_to_close": 0.47, "return_per_year": 0.0721, "volatility_per_year": 0.1013, "max_drawdown": -0.1091, "position_traded_per_year": 39.4, "average_absolute_position": 0.246, "share_of_days_with_a_position": 1.0}

Against accepted change: Replace the full-size month-end calendar trade with a position that scales linearly with the simulated weight deviation until it reaches the current full size. Leave the threshold signal and first-day reversal unchanged.: {"sharpe_difference": -0.005, "share_of_resamples_better": 0.326, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 98%
Share of days on which the position differs: 2%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions use drift from a 60% stock target to anticipate threshold-based and month-end rebalancing, and the first-day calendar component scales the expected unwind by the size of the prior month's reference drift.",
 "change_type": "refinement",
 "concerns": "The proposal matches the code. The reference drift is a proxy for rebalancing pressure, not a measure of actual flows or of how much pressure remains at the first trading day's close.",
 "reasons": "Larger allocation deviations plausibly require larger rebalancing trades and can create more temporary price pressure. The change preserves the reversal component's direction, timing, and reference observation while reducing its size for small deviations."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (refinement): Larger allocation deviations plausibly require larger rebalancing trades and can create more temporary price pressure. The change preserves the reversal component's direction, timing, and reference observation while reducing its size for small deviations.

## Code change

```diff
--- previous best
+++ new
@@ -49,7 +49,7 @@
     reference = calendar[reference_day].groupby(month[reference_day.to_numpy()]).max()
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
-    m_calendar[first_day] = np.sign(reversal).fillna(0.0)
+    m_calendar[first_day] = (reversal / CALENDAR_SCALE).clip(-1.0, 1.0).fillna(0.0)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
```
