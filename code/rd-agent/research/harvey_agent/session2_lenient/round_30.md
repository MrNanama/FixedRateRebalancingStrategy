# Round 30: rejected

**Change:** Keep the incumbent and add a bounded reversal trade against large daily SPY moves when IEF moves in the same direction and the intraday spread is small. Test whether daily-reset equity funds can push SPY away from fair value near the close even when there is little relative move for the incumbent to fade.

**Reason:** Daily-reset funds rebalance against their own equity benchmark, not against a stock–bond allocation. A large SPY move can therefore trigger substantial equity hedge adjustments even when stocks barely outperform or underperform Treasuries. Focusing on those sessions gives the new forecast a chance to contribute where the existing intraday fade is quiet.

**Learned from earlier rounds:** The confirmed SPY ex-dividend trade added only 0.002 to net Sharpe and improved just 50.1% of resamples. Identifying an event accurately is not enough: its trading pressure has to survive the decision close. The accepted intraday fade suggests some pressure does survive, but it is nearly inactive when stocks and Treasuries move together.

**Economic mechanism:** The new return source is the unwind of price pressure from daily leverage resets. Both leveraged long and inverse equity funds generally need to increase their net equity exposure after a market rise and decrease it after a fall to restore target leverage. If funds or their swap counterparties execute enough of that adjustment near the close, SPY can finish temporarily rich after a rally or cheap after a selloff relative to IEF. The overlay trades against that incremental pressure, not against the common news that moved both assets. It can fail if the reset is executed earlier, is absorbed without a price concession, or is matched by comparable Treasury flows. The incumbent retains its allocation-drift, intraday reversal, and month-end Treasury benchmark trades.

**Justification:** This is a separate directional forecast, not a multiplier on the intraday fade. Its sign comes from SPY's full close-to-close return, and it is most active when the existing intraday spread signal is near zero. It also differs from the rejected risk-budget trade: daily leverage resets follow the day's benchmark return mechanically, whereas risk-budget reallocations respond to changes in estimated volatility. SPY returns proxy for the direction of reset demand, not its actual size.

**Formula:** Run the supplied current-best code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t is threshold_signal, M_t is m_calendar, and U_t is intraday_overlay as supplied. On the same sorted paired adjusted-close index, let r_S,t and r_B,t be the incumbent's simple close-to-close returns. Let I_t = log(SPY close_t / SPY open_t) - log(IEF close_t / IEF open_t), using same-day adjusted opens. If r_S,t*r_B,t > 0, set H_t = -0.30*sign(r_S,t)*clip((abs(r_S,t)-0.015)/0.025,0,1)*clip(1-abs(I_t)/0.005,0,1). Otherwise set H_t = 0. The position decided at close t is clip(B_t + H_t,-1.5,1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.811, "sharpe_before_costs": 0.913, "sharpe_if_traded_next_open_to_close": 0.645, "return_per_year": 0.0887, "volatility_per_year": 0.1094, "max_drawdown": -0.1271, "position_traded_per_year": 56.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": 0.003, "share_of_resamples_better": 0.723, "sharpe_difference_first_half": 0.006, "sharpe_difference_second_half": -0.0, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 0%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains allocation-drift and calendar rebalancing signals and an intraday relative-return fade, while adding a bounded reversal against large SPY moves when IEF moves in the same direction and the intraday spread is small, using SPY's return as a proxy for daily leverage-reset demand.",
 "change_type": "new idea",
 "concerns": "The code does not observe reset flows or isolate late-day price pressure: a large close-to-close SPY move can occur overnight, and the IEF filters do not separate common news from equity-specific flows. The new code also zeros positions on nonfinite-return days but still passes those returns into the incumbent's stateful calculations.",
 "reasons": "The incumbent's rebalancing logic is preserved. The added trade has a distinct economic mechanism: daily leverage resets can generate equity demand in the direction of the day's move, creating temporary price pressure that may unwind after the close."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The incumbent's rebalancing logic is preserved. The added trade has a distinct economic mechanism: daily leverage resets can generate equity demand in the direction of the day's move, creating temporary price pressure that may unwind after the close.

## Code change

```diff
--- previous best
+++ new
@@ -4,7 +4,7 @@
 TARGET = 0.60
 DELTAS = np.arange(26) * 0.001
 SCALE = 0.015
-WINDOW = 5  # trading days at the end of the month in which the calendar signal is traded
+WINDOW = 5
 THRESHOLD_SHARE = 0.5
 CALENDAR_SCALE = 0.005
 
@@ -34,7 +34,7 @@
     return pd.Series(signal, index=stock_returns.index)
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             reset_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +53,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + reset_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -62,15 +62,30 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
+            # Mask the overlay and output without altering the incumbent's return stream.
+            valid_returns = np.isfinite(returns).all(axis=1)
             spy = data.xs('SPY', level='instrument').reindex(returns.index)
-            # Use the adjusted OHLC open directly, without applying $factor a second time.
+            # The opens are already adjusted; do not apply $factor again.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
-            log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
+            current_close = close.reindex(returns.index)
+            log_moves = np.log(current_close / opens.where(opens > 0.0))
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
-            values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+
+            stock_returns = returns['SPY']
+            bond_returns = returns['IEF']
+            valid_prices = ((opens > 0.0) & np.isfinite(opens) &
+                            (current_close > 0.0) & np.isfinite(current_close)).all(axis=1)
+            same_direction = stock_returns * bond_returns > 0.0
+            reset_overlay = (-0.30 * np.sign(stock_returns) *
+                             ((stock_returns.abs() - 0.015) / 0.025).clip(0.0, 1.0) *
+                             (1.0 - intraday_spread.abs() / 0.005).clip(0.0, 1.0))
+            reset_overlay = reset_overlay.where(valid_returns & valid_prices & same_direction, 0.0).fillna(0.0)
+
+            values = position(stock_returns, bond_returns, spy['$days_to_month_end'],
+                              spy['$days_since_month_start'], intraday_overlay, reset_overlay)
+            values = values.where(valid_returns, 0.0)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
