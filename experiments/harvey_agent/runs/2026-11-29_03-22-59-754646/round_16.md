# Round 16: rejected

**Change:** Keep the incumbent and add a corporate buyback overlay: go 0.15 units long SPY against IEF during the second month of each calendar quarter, when many large issuers can resume discretionary repurchases after reporting the previous quarter. Take the opposite 0.15-unit tilt during the last ten trading sessions of each quarter, when pre-earnings restrictions are more likely to limit that demand.

**Reason:** The incumbent models institutions trading between stocks and bonds, but not companies buying their own shares. Testing both the reopening and the quiet window makes this a test of changing equity demand rather than simply adding a permanent long-equity position. Holding a constant overlay within each window limits turnover.

**Learned from earlier rounds:** The final-session Treasury tilt improved net Sharpe in both halves, but the proposed Treasury rebound after quarter-end reduced it in both halves. A known reporting boundary is not enough to establish that a price concession exists or that it will unwind after the close.

**Economic mechanism:** The new return source is the predictable withdrawal and return of discretionary corporate share repurchases around earnings. Many issuers restrict discretionary buying before results and resume afterward. If buyback demand matters at index scale and is not fully priced in advance, its return can support SPY relative to IEF, which has no comparable corporate bid. A blackout need not cause outright selling; it only needs to reduce relative equity demand. Fiscal calendars and prearranged buyback plans weaken the proxy, so this tests an average effect rather than assuming all firms follow the same schedule. The incumbent still trades allocation drift, its month-turn unwind, intraday liquidity provision, and month-end Treasury benchmark demand.

**Justification:** This adds a signed forecast independent of past relative returns, not a multiplier on the existing calendar trade. Unlike the rejected turn-of-month contribution trade, it targets issuer demand tied to earnings disclosure, not household cash inflows tied to payroll. No individual earnings dates or repurchase data are assumed available.

**Formula:** Use the incumbent's sorted paired adjusted closes and simple close-to-close returns. Compute T_t with the supplied threshold_signal unchanged, target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal unchanged, target 0.60 and last_day = ($days_to_month_end == 0). On the first trading day of the month ($days_since_month_start == 0), M_t is the sign of the previous calendar month's C on dates with $days_to_month_end == 3, taking the maximum C if multiple observations qualify and using zero if none qualify. Otherwise, M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4 and zero otherwise. Let I_t = log(SPY adjusted close_t / SPY adjusted open_t) - log(IEF adjusted close_t / IEF adjusted open_t). Keep U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), using zero if either open is missing or nonpositive. Keep F_t = -0.25 if $days_to_month_end == 1 and zero otherwise. For the buyback overlay, set A_t = +0.15 if the calendar month of t is February, May, August, or November and $days_to_month_end >= 1, or if the calendar month of t is January, April, July, or October and $days_to_month_end == 0. Set A_t = -0.15 if 1 <= $days_to_quarter_end <= 10. Otherwise set A_t = 0. The position at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + F_t + A_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.783, "sharpe_before_costs": 0.882, "sharpe_if_traded_next_open_to_close": 0.696, "return_per_year": 0.0894, "volatility_per_year": 0.1142, "max_drawdown": -0.1283, "position_traded_per_year": 57.0, "average_absolute_position": 0.281, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.025, "share_of_resamples_better": 0.342, "sharpe_difference_first_half": -0.023, "sharpe_difference_second_half": -0.025, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 49%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its allocation-drift, month-turn, and intraday reversal signals and adds a calendar tilt that favors SPY when discretionary buybacks are more likely to resume and favors IEF when they are more likely to be restricted.",
 "change_type": "new idea",
 "concerns": "The code matches the stated formula: the long tilt starts at the prior month\u2019s final close and the short tilt applies at 1\u201310 sessions before quarter-end, excluding the quarter-end close, because positions earn the next close-to-close return. Calendar dates are only a proxy for actual buybacks: issuer reporting schedules, fiscal calendars, and prearranged plans can weaken the link.",
 "reasons": "The added tilt has a plausible source of relative equity demand: companies repurchase their own shares, not Treasuries. The code implements this proxy using known calendar information and leaves the incumbent rebalancing and reversal signals intact."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The added tilt has a plausible source of relative equity demand: companies repurchase their own shares, not Treasuries. The code implements this proxy using known calendar information and leaves the incumbent rebalancing and reversal signals intact.

## Code change

```diff
--- previous best
+++ new
@@ -34,7 +34,7 @@
     return pd.Series(signal, index=stock_returns.index)
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             days_to_quarter_end, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -52,8 +52,17 @@
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
+
+    month_number = month.month
+    buyback_long = (
+        (month_number.isin([2, 5, 8, 11]) & (days_to_month_end >= 1).fillna(False).to_numpy(dtype=bool)) |
+        (month_number.isin([1, 4, 7, 10]) & (days_to_month_end == 0).fillna(False).to_numpy(dtype=bool))
+    )
+    buyback_short = days_to_quarter_end.between(1, 10).fillna(False).to_numpy(dtype=bool)
+    buyback_overlay = np.select([buyback_long, buyback_short], [0.15, -0.15], default=0.0)
+
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + buyback_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -70,7 +79,7 @@
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, spy['$days_to_quarter_end'])
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
