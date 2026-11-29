# Round 19: rejected

**Change:** Keep the incumbent and add a bounded long-IEF, short-SPY overlay after joint three-session losses accompanied by elevated IEF trading volume. Test whether Treasuries recover relative to equities after a broad cash-raising episode.

**Reason:** A Treasury selloff alongside an equity rally can reflect ordinary repricing of growth or rates. A Treasury selloff alongside an equity selloff and unusually heavy Treasury ETF trading is a better candidate for cash-raising pressure. Testing that state separately is more informative than following or fading all large IEF moves.

**Learned from earlier rounds:** Following large five-session IEF moves lowered net Sharpe from 0.808 to 0.800 and underperformed in both halves. Poor SPY liquidity on its own also added little. Neither test isolated episodes in which investors appear to be selling both stocks and Treasuries to raise cash.

**Economic mechanism:** The new return source is the recovery of a temporary Treasury price concession during broad deleveraging. Investors facing redemptions or margin calls may sell liquid Treasuries alongside equities to raise cash. Once urgent selling subsides, intermediate Treasuries may recover faster than equities, whose prices can remain under pressure from weaker risk appetite. Joint losses and elevated volume are only proxies for forced sales: a persistent inflation shock can produce the same pattern without a Treasury rebound. The incumbent still trades allocation drift, its month-turn unwind, intraday price pressure, and month-end Treasury benchmark demand.

**Justification:** This is a separate directional forecast, not a change to the incumbent's intraday fade. It can go long IEF even when the intraday SPY-minus-IEF move is zero. Unlike the rejected mortgage-hedging trade, it takes the other side of Treasury selling, and only when both assets have declined and IEF volume confirms elevated trading activity. Unlike the rejected quarter-end dealer trade, it does not assume that a reporting deadline creates a liquidity discount.

**Formula:** Keep the supplied current-best calculation unchanged through its raw, unclipped score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1]. Here T_t and M_t are the supplied threshold and signed calendar contributions before scaling and weighting, respectively: T_t is threshold_signal's weight deviation and M_t is m_calendar. U_t is the supplied intraday_overlay. On the sorted paired adjusted-close series, define g_S,t = log(SPY close_t / SPY close_{t-3}) and g_B,t = log(IEF close_t / IEF close_{t-3}). Let v_t be IEF's mean volume over t-2 through t divided by its median daily volume over the 63 paired close dates ending at t-3. Define E_t = clip((-g_S,t - 0.02)/0.03, 0, 1), D_t = clip((-g_B,t - 0.005)/0.010, 0, 1), and V_t = clip((v_t - 1.0)/0.75, 0, 1). Set H_t = -0.30*E_t*D_t*V_t. The position decided at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.788, "sharpe_before_costs": 0.891, "sharpe_if_traded_next_open_to_close": 0.62, "return_per_year": 0.0848, "volatility_per_year": 0.1077, "max_drawdown": -0.1223, "position_traded_per_year": 56.1, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.02, "share_of_resamples_better": 0.011, "sharpe_difference_first_half": -0.03, "sharpe_difference_second_half": -0.003, "improves": false}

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
 "economic_idea": "The rule retains its rebalancing and price-pressure signals and adds a bounded tilt toward IEF and away from SPY after both funds fall over three sessions and IEF volume is elevated, betting on a relative Treasury rebound.",
 "change_type": "new idea",
 "concerns": "The code matches the proposed overlay. Joint losses and elevated IEF volume do not identify forced selling: volume measures trading activity, not net selling pressure, and an inflation shock could produce the same signal without a Treasury rebound.",
 "reasons": "The incumbent remains intact, and the new overlay uses observable returns and volume to proxy for a plausible temporary price concession from cash-raising sales."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The incumbent remains intact, and the new overlay uses observable returns and volume to proxy for a plausible temporary price concession from cash-raising sales.

## Code change

```diff
--- previous best
+++ new
@@ -33,8 +33,25 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def cash_raising_overlay(close: pd.DataFrame, ief_volume: pd.Series) -> pd.Series:
+    volume = ief_volume.reindex(close.index).astype(float)
+    volume = volume.where(np.isfinite(volume) & (volume > 0.0))
+    recent_volume = volume.rolling(3, min_periods=3).mean()
+    baseline_volume = volume.rolling(63, min_periods=63).median().shift(3)
+    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
+        volume_ratio = recent_volume / baseline_volume
+        log_moves = np.log(close / close.shift(3))
+    stock_move = log_moves['SPY']
+    bond_move = log_moves['IEF']
+    valid = (np.isfinite(stock_move) & np.isfinite(bond_move) &
+             np.isfinite(recent_volume) & np.isfinite(baseline_volume) & np.isfinite(volume_ratio))
+    equity_loss = ((-stock_move - 0.02) / 0.03).clip(0.0, 1.0)
+    treasury_loss = ((-bond_move - 0.005) / 0.010).clip(0.0, 1.0)
+    elevated_volume = ((volume_ratio - 1.0) / 0.75).clip(0.0, 1.0)
+    return (-0.30 * equity_loss * treasury_loss * elevated_volume).where(valid, 0.0)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             cash_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +70,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + cash_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -69,8 +86,10 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            ief_volume = data['$volume'].xs('IEF', level='instrument')
+            cash_overlay = cash_raising_overlay(close, ief_volume).reindex(returns.index, fill_value=0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, cash_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
