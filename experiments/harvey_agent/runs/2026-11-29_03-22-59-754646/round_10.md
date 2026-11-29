# Round 10: rejected

**Change:** Keep the incumbent and add a bounded continuation trade after large opening gaps in which SPY and IEF move in opposite directions. Follow the opening move rather than fade it.

**Reason:** A relative move already present at the open can have a different cause from one that builds during the session. Requiring both legs to move in opposite directions screens out gaps driven solely by one fund. The test is whether any continuation remains after today's close and is large enough to pay for the extra trades.

**Learned from earlier rounds:** The intraday reversal overlay raised net Sharpe from 0.717 to 0.765 and improved both halves. The slower flight-to-safety tilt failed, while 12-to-1-month momentum helped one half and hurt the other. The incumbent distinguishes intraday moves from opening gaps, but it does not explicitly trade the information in those gaps.

**Economic mechanism:** The new return source is delayed repricing after overnight news changes the outlook for growth or demand for safety. For example, an equity gap down alongside a Treasury gap up is consistent with a deterioration in the growth outlook. Prices can adjust immediately at the open while investors with slower decision or execution cycles continue to shift toward Treasuries. That follow-through can coexist with reversal of temporary intraday order imbalances and with the incumbent's institutional rebalancing trades.

**Justification:** This is a separate directional forecast, not a change to the intraday fade or a revival of months-long momentum. It follows a fresh, cross-market opening move and can oppose the incumbent even when the intraday spread barely moves. Opposite-signed gaps are a proxy for common news, not proof of it; the hypothesis fails if the repricing is already complete by the close.

**Formula:** Use paired adjusted closes P_S,t and P_B,t and the incumbent's simple close-to-close returns. Compute T_t and C_t using the supplied threshold_signal and calendar_signal functions unchanged: target 0.60, threshold deltas 0, 0.001, ..., 0.025, and last_day = ($days_to_month_end == 0). On the first trading day of the month ($days_since_month_start == 0), let M_t be the sign of the previous calendar month's C value on the date with $days_to_month_end == 3, taking the maximum if multiple observations qualify and zero if none qualify. Otherwise, set M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4, and zero on other dates. With same-day adjusted opens O_S,t and O_B,t, let I_t = log(P_S,t/O_S,t) - log(P_B,t/O_B,t) and keep U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1). For the new overlay, compute g_S,t = log(O_S,t/P_S,t-1) and g_B,t = log(O_B,t/P_B,t-1), where the denominators are the previous closes on the paired close series. Let G_t = g_S,t - g_B,t. If g_S,t and g_B,t have strictly opposite signs, set N_t = 0.30*sign(G_t)*clip((abs(G_t)-0.005)/0.015, 0, 1); otherwise set N_t = 0. At close t, take position clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + N_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.727, "sharpe_before_costs": 0.829, "sharpe_if_traded_next_open_to_close": 0.66, "return_per_year": 0.076, "volatility_per_year": 0.1045, "max_drawdown": -0.1521, "position_traded_per_year": 53.7, "average_absolute_position": 0.267, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the accepted rebalancing rule and add a bounded reversal trade against large SPY-versus-IEF moves from the open to the close. Do not fade the overnight portion of the day's move.: {"sharpe_difference": -0.038, "share_of_resamples_better": 0.311, "sharpe_difference_first_half": 0.004, "sharpe_difference_second_half": -0.093, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 98%
Share of days on which the position differs: 36%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions combine contrarian trades based on portfolio-weight drift, a month-turn rebalancing signal, and an intraday fade with a bounded continuation trade that follows large, opposite-signed SPY and IEF opening gaps.",
 "change_type": "new idea",
 "concerns": "Opposite-signed gaps do not establish that common overnight news drove the move, and any delayed repricing must persist past the close to benefit this trade. The new validity checks also slightly change incumbent behavior on malformed price data.",
 "reasons": "The code implements the proposed overlay using each fund's open relative to its previous paired close, requires strictly opposite gap signs, and trades in the direction of the gap spread. Delayed adjustment to overnight news is a plausible source of continuation, distinct from the retained rebalancing and intraday reversal signals."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code implements the proposed overlay using each fund's open relative to its previous paired close, requires strictly opposite gap signs, and trades in the direction of the gap spread. Delayed adjustment to overnight news is a plausible source of continuation, distinct from the retained rebalancing and intraday reversal signals.

## Code change

```diff
--- previous best
+++ new
@@ -34,7 +34,7 @@
     return pd.Series(signal, index=stock_returns.index)
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             overnight_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -51,24 +51,40 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay).clip(-1.5, 1.5)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
+            intraday_overlay + overnight_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
     result = pd.DataFrame({'position': 0.0}, index=data.index)
     if not data.empty:
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
-        returns = close.pct_change(fill_method=None).dropna()
+        previous_close = close.shift(1)
+        returns = close.pct_change(fill_method=None)
+        returns = returns.loc[np.isfinite(returns).all(axis=1)]
         if not returns.empty:
             spy = data.xs('SPY', level='instrument').reindex(returns.index)
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
-            log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
+            opens = opens.where(np.isfinite(opens) & (opens > 0.0))
+            current_close = close.reindex(returns.index)
+            current_close = current_close.where(np.isfinite(current_close) & (current_close > 0.0))
+            log_moves = np.log(current_close / opens)
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+
+            previous_close = previous_close.reindex(returns.index)
+            previous_close = previous_close.where(np.isfinite(previous_close) & (previous_close > 0.0))
+            gaps = np.log(opens / previous_close)
+            stock_gap, bond_gap = gaps['SPY'], gaps['IEF']
+            opposite = ((stock_gap > 0.0) & (bond_gap < 0.0)) | ((stock_gap < 0.0) & (bond_gap > 0.0))
+            gap_spread = stock_gap - bond_gap
+            overnight_overlay = (0.30 * np.sign(gap_spread) *
+                                 ((gap_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).where(opposite, 0.0)
+
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, overnight_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
