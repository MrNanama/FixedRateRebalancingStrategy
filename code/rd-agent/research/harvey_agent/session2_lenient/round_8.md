# Round 8: ACCEPTED

**Change:** Keep the accepted rebalancing rule and add a bounded reversal trade against large SPY-versus-IEF moves from the open to the close. Do not fade the overnight portion of the day's move.

**Reason:** The current rule sees the same allocation drift whether a relative move happened before the open or built up during the trading session. That distinction lets us test a new source of return: whether one-sided demand during the session leaves a temporary price concession at the close. A dead zone keeps the overlay from trading on every small move.

**Learned from earlier rounds:** Scaling down weak month-end rebalancing trades improved net Sharpe, but applying the same logic to the first-day reversal or suppressing small threshold trades did not. Slow relative momentum helped in the first half and hurt in the second. The month-turn inflow tilt helped in both halves, but beat the incumbent in only 70.5% of resamples, short of the 80% requirement.

**Economic mechanism:** The new return source is compensation for taking the other side of temporary intraday order imbalances. When demand favors equities over Treasuries, or vice versa, liquidity providers may require a price concession to absorb the imbalance. As they unwind inventory and the imbalance subsides, some of the relative move may reverse. Opening gaps can incorporate information released when markets were closed, so the overlay does not automatically bet against them. The incumbent still trades institutional allocation drift and its month-turn unwind.

**Justification:** This adds a directional forecast rather than resizing the incumbent. Two days with the same close-to-close returns and calendar state can get different overlay positions because their opening prices differ. The overlay can reinforce or oppose the rebalancing trade. Intraday returns are only a proxy for order imbalances; the test is whether any reversal survives through the next close and covers incremental costs.

**Formula:** Compute simple close-to-close returns r_S,t and r_B,t from paired adjusted closes. Define D(w,t) = w*(1+r_S,t)/(w*(1+r_S,t)+(1-w)*(1+r_B,t)). Initialize 26 stored weights w_delta to 0.60, for delta in {0, 0.001, ..., 0.025}. On each valid return date, compute d_delta = D(w_delta,t) and T_t = mean(d_delta)-0.60. Then store 0.60 if abs(w_delta-0.60) >= delta-1e-12 and d_delta otherwise; the reset test uses the pre-drift weight. For the calendar portfolio, initialize stored weight v to 0.60 and a previous-month-end flag to false. Compute C_t = D(v,t)-0.60, then store v = 0.60 if the previous-month-end flag was true and v = 0.60+C_t otherwise. Update the flag to whether the current date has $days_to_month_end == 0. On the first trading day of a month ($days_since_month_start == 0), set M_t to the sign of the previous calendar month's C on the date with $days_to_month_end == 3, taking the maximum C if multiple dates qualify and using zero if none qualify. Otherwise, set M_t = clip(-C_t/0.005, -1, 1) if 0 <= $days_to_month_end <= 4 and zero on other dates. Let O_S,t and O_B,t be the same-day opens on the same adjustment basis as the respective closes P_S,t and P_B,t. Compute I_t = log(P_S,t/O_S,t)-log(P_B,t/O_B,t). Set U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), or zero if either open is missing or nonpositive. The position at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.765, "sharpe_before_costs": 0.861, "sharpe_if_traded_next_open_to_close": 0.592, "return_per_year": 0.0836, "volatility_per_year": 0.1094, "max_drawdown": -0.1271, "position_traded_per_year": 53.0, "average_absolute_position": 0.27, "share_of_days_with_a_position": 1.0}

Against accepted change: Replace the full-size month-end calendar trade with a position that scales linearly with the simulated weight deviation until it reaches the current full size. Leave the threshold signal and first-day reversal unchanged.: {"sharpe_difference": 0.048, "share_of_resamples_better": 0.82, "sharpe_difference_first_half": 0.042, "sharpe_difference_second_half": 0.065, "improves": true}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 99%
Share of days on which the position differs: 51%

## Checks

{
 "improves_after_costs": true,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its trades based on portfolio-weight drift and month-turn flows, and adds a bounded trade against large open-to-close SPY\u2013IEF moves as a proxy for temporary liquidity pressure.",
 "change_type": "new idea",
 "concerns": "The code assumes $open is on the same adjustment basis as $close, but the data description explicitly confirms adjustment only for $close. Even with consistently adjusted prices, large intraday moves can reflect news rather than temporary order imbalances.",
 "reasons": "The incumbent rebalancing signals are unchanged. The overlay adds an independent directional signal that fades only the intraday relative move, not the opening gap, consistent with a plausible liquidity-provision mechanism."
}

## Verdict

Accepted: all checks passed. Reviewer (new idea): The incumbent rebalancing signals are unchanged. The overlay adds an independent directional signal that fades only the intraday relative move, not the opening gap, consistent with a plausible liquidity-provision mechanism.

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
 
@@ -33,8 +33,9 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
-def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, target=TARGET, deltas=DELTAS,
-             scale=SCALE, window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
+def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
+             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
     m_threshold = -threshold / scale
@@ -50,7 +51,7 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -60,8 +61,14 @@
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
             spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            # Use the adjusted OHLC open directly, without applying $factor a second time.
+            opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
+            log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
+            intraday_spread = log_moves['SPY'] - log_moves['IEF']
+            intraday_overlay = (-0.20 * np.sign(intraday_spread) *
+                                ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'])
+                              spy['$days_since_month_start'], intraday_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
