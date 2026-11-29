# Round 9: rejected

**Change:** Keep the incumbent and add a gradual long-SPY, short-IEF tilt after a sustained equity drawdown accompanied by a Treasury rally. Measure the state through five sessions ago so the tilt does not respond to the same fresh moves as the intraday reversal.

**Reason:** A stock drawdown alongside rising Treasuries is consistent with investors paying for safety. A stock drawdown alongside falling Treasuries may instead reflect an inflation or rate shock. The two episodes need not offer the same payoff for taking equity risk.

**Learned from earlier rounds:** Fading large intraday spread moves improved net Sharpe in both halves, despite higher turnover. The slow relative-momentum overlay helped the first half but hurt the second, while reducing exposure in volatile markets lowered net Sharpe. That argues for testing a directional forecast tied to a specific economic state, rather than another trend signal or volatility multiplier.

**Economic mechanism:** The new return source is a higher equity risk premium relative to Treasuries after a flight to safety. When investors cut equity exposure and bid for Treasuries, investors willing to bear equity risk may be compensated through cheaper stocks and richer bonds. That premium can persist while risk-bearing capacity recovers; the trade does not require the latest price move to reverse the next day. Institutional rebalancing and temporary intraday price pressure remain the incumbent's return sources.

**Justification:** This adds a directional forecast, not a multiplier on existing positions. It can establish a long spread position when the incumbent is flat or offset an incumbent short. The Treasury rally is a proxy for demand for safety, not proof of it. The five-session lag separates this test from fading a fresh selloff.

**Formula:** On the sorted, paired adjusted-close series P_S and P_B, compute simple returns r_S,t and r_B,t as in the incumbent. Define D(w,t) = w*(1+r_S,t)/(w*(1+r_S,t)+(1-w)*(1+r_B,t)). Initialize stored weights w_delta = 0.60 for delta in {0, 0.001, ..., 0.025}. On each valid return date, compute d_delta = D(w_delta,t) and T_t = mean(d_delta)-0.60. Then reset w_delta to 0.60 if abs(w_delta-0.60) >= delta-1e-12, testing the pre-drift weight; otherwise store d_delta. For the calendar portfolio, initialize v = 0.60 and the previous-month-end flag to false. Compute C_t = D(v,t)-0.60, then store v = 0.60 if the previous-month-end flag was true and v = 0.60+C_t otherwise. Set the flag for the next date to ($days_to_month_end == 0). If $days_since_month_start == 0, set M_t to the sign of the previous calendar month's C on its date with $days_to_month_end == 3, using the maximum C if multiple dates qualify and zero if none qualify. Otherwise, set M_t = clip(-C_t/0.005,-1,1) on dates with 0 <= $days_to_month_end <= 4 and zero on other dates. With same-day adjusted opens O_S,t and O_B,t, set I_t = log(P_S,t/O_S,t)-log(P_B,t/O_B,t) and U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015,0,1), with U_t = 0 if either open is missing or nonpositive. For the new tilt, let j = t-5 on the paired close series. Compute equity drawdown A_t = 1-P_S,j/max(P_S,j-62,...,P_S,j) and Treasury rally B_t = log(P_B,j/P_B,j-21). Set F_t = 0.25*clip((A_t-0.04)/0.08,0,1)*clip(B_t/0.015,0,1), or zero until both inputs are available. The position at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + F_t,-1.5,1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.751, "sharpe_before_costs": 0.843, "sharpe_if_traded_next_open_to_close": 0.561, "return_per_year": 0.0865, "volatility_per_year": 0.1151, "max_drawdown": -0.1359, "position_traded_per_year": 53.1, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the accepted rebalancing rule and add a bounded reversal trade against large SPY-versus-IEF moves from the open to the close. Do not fade the overnight portion of the day's move.: {"sharpe_difference": -0.013, "share_of_resamples_better": 0.376, "sharpe_difference_first_half": -0.04, "sharpe_difference_second_half": 0.033, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 99%
Share of days on which the position differs: 20%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains portfolio-rebalancing and intraday-reversal signals and adds a long-SPY, short-IEF tilt when a lagged equity drawdown coincides with a Treasury rally, consistent with a higher relative equity risk premium after a flight to safety.",
 "change_type": "new idea",
 "concerns": "The drawdown measures distance from a recent peak, not how long stocks have been depressed, so it can also capture a sharp selloff; the Treasury rally could reflect changing rate expectations rather than demand for safety.",
 "reasons": "The code preserves the incumbent and adds a separate, capped directional tilt that increases with both the equity drawdown and the Treasury gain. Both inputs end five paired trading observations before the position date, so the tilt does not use the fresh move targeted by the intraday reversal."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code preserves the incumbent and adds a separate, capped directional tilt that increases with both the equity drawdown and the Treasury gain. Both inputs end five paired trading observations before the position date, so the tilt does not use the fresh move targeted by the intraday reversal.

## Code change

```diff
--- previous best
+++ new
@@ -33,7 +33,7 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
-def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
+def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay, flight_to_safety_tilt,
              target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
@@ -51,7 +51,7 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay).clip(-1.5, 1.5)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay + flight_to_safety_tilt).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -67,8 +67,14 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+
+            spy_peak = close['SPY'].rolling(63, min_periods=63).max()
+            drawdown = (1.0 - close['SPY'] / spy_peak).shift(5).reindex(returns.index)
+            treasury_rally = np.log(close['IEF'] / close['IEF'].shift(21)).shift(5).reindex(returns.index)
+            flight_to_safety_tilt = (0.25 * ((drawdown - 0.04) / 0.08).clip(0.0, 1.0) *
+                                     (treasury_rally / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, flight_to_safety_tilt)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
