# Round 17: rejected

**Change:** Keep the incumbent and add a short-SPY, long-IEF overlay when SPY's intraday range is unusually wide relative to its trading volume. Test whether a deterioration in equity market depth leads to further equity selling, regardless of whether SPY rose or fell that day.

**Reason:** The incumbent fades signed intraday moves but does not distinguish a large move in an active market from a wide trading range on modest volume. That distinction lets us test whether poor equity liquidity predicts additional selling rather than a reversal. A short rolling average spreads the overlay across sessions without requiring a full entry and exit on each trigger.

**Learned from earlier rounds:** The month-end Treasury benchmark overlay improved net Sharpe in both halves, but the post-quarter-end Treasury rebound and the broad buyback-calendar overlay hurt in both halves. A known execution deadline worked better than those broader calendar proxies. This round uses observed trading conditions rather than another calendar window.

**Economic mechanism:** The new return source is follow-on selling after a deterioration in equity market depth. When the market absorbs less trading without large price moves, large investors may split equity sell orders across sessions, and risk managers may reduce exposure as execution risk rises. If that selling persists after the signal close and falls more heavily on equities than on intermediate Treasuries, SPY can underperform IEF. The incumbent still trades institutional rebalancing, temporary intraday imbalances, and month-end Treasury benchmark demand.

**Justification:** This adds a directional forecast, not a multiplier on the intraday fade. It uses an unsigned high-low range and volume, so it can short SPY after a wide-range rally or on a day that closes near its open. Unlike the rejected flight-to-safety trade, it requires neither an equity drawdown nor a Treasury rally and does not bet on an equity rebound. Range per unit of relative volume is a rough proxy for depth, not a direct measure of it; news can also widen the range without inducing follow-on selling.

**Formula:** Use the supplied incumbent's sorted paired adjusted closes and simple close-to-close returns. Compute T_t with threshold_signal unchanged, using target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with calendar_signal unchanged, using target 0.60 and last_day = ($days_to_month_end == 0). On the first trading day of a month ($days_since_month_start == 0), set M_t to the sign of the previous calendar month's C on dates with $days_to_month_end == 3, taking the maximum if multiple observations qualify and using zero if none qualify. Otherwise set M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4, and zero otherwise. Set I_t = log(SPY adjusted close_t / SPY adjusted open_t) - log(IEF adjusted close_t / IEF adjusted open_t) and U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), with U_t = 0 if either open is missing or nonpositive. Keep F_t = -0.25 if $days_to_month_end == 1, and zero otherwise. For the new overlay, compute SPY's range R_t = log($high_t/$low_t) and volume V_t = $volume_t. Let mR_t and mV_t be their respective medians over the 63 paired close dates strictly before t. Define A_t = R_t/mR_t and L_t = A_t/(V_t/mV_t). Set S_t = clip((A_t-1.25)/0.75, 0, 1) * clip((L_t-1.50)/1.50, 0, 1). Set H_t = -0.25*(S_t + S_{t-1} + S_{t-2})/3. The position decided at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + F_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.806, "sharpe_before_costs": 0.909, "sharpe_if_traded_next_open_to_close": 0.642, "return_per_year": 0.0878, "volatility_per_year": 0.1088, "max_drawdown": -0.1243, "position_traded_per_year": 56.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.001, "share_of_resamples_better": 0.396, "sharpe_difference_first_half": 0.003, "sharpe_difference_second_half": -0.009, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 17%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains rebalancing and intraday reversal signals and shifts toward IEF when SPY's intraday range is unusually wide both on its own and relative to trading volume, betting that poor equity liquidity can lead to follow-on selling.",
 "change_type": "new idea",
 "concerns": "The code matches the proposed overlay, but unsigned range relative to volume does not identify sell pressure: news or buying can also produce a wide range, so next-day SPY underperformance is a hypothesis rather than something the proxy directly measures.",
 "reasons": "The incumbent signals remain intact. The new overlay compares current SPY range and volume with trailing medians that exclude the current day and adds a bounded, three-day-smoothed tilt toward Treasuries. Persistent selling after a deterioration in liquidity is a plausible economic mechanism."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The incumbent signals remain intact. The new overlay compares current SPY range and volume with trailing medians that exclude the current day and adds a bounded, three-day-smoothed tilt toward Treasuries. Persistent selling after a deterioration in liquidity is a plausible economic mechanism.

## Code change

```diff
--- previous best
+++ new
@@ -33,8 +33,27 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def depth_overlay(spy: pd.DataFrame) -> pd.Series:
+    high = spy['$high'].astype(float)
+    low = spy['$low'].astype(float)
+    volume = spy['$volume'].astype(float)
+    valid_range = np.isfinite(high) & np.isfinite(low) & (low > 0.0) & (high >= low)
+    log_range = np.log(high.where(valid_range) / low.where(valid_range))
+    log_range = log_range.where(np.isfinite(log_range))
+    volume = volume.where(np.isfinite(volume) & (volume > 0.0))
+
+    median_range = log_range.shift(1).rolling(63, min_periods=63).median()
+    median_volume = volume.shift(1).rolling(63, min_periods=63).median()
+    median_range = median_range.where(np.isfinite(median_range) & (median_range > 0.0))
+    median_volume = median_volume.where(np.isfinite(median_volume) & (median_volume > 0.0))
+    range_ratio = log_range / median_range
+    depth_ratio = range_ratio / (volume / median_volume)
+    score = (((range_ratio - 1.25) / 0.75).clip(0.0, 1.0) *
+             ((depth_ratio - 1.50) / 1.50).clip(0.0, 1.0)).fillna(0.0)
+    return -0.25 * (score + score.shift(1, fill_value=0.0) + score.shift(2, fill_value=0.0)) / 3
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             depth, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +72,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + depth).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -62,7 +81,9 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
-            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            spy_paired = data.xs('SPY', level='instrument').reindex(close.index)
+            spy = spy_paired.reindex(returns.index)
+            depth = depth_overlay(spy_paired).reindex(returns.index)
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
             log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
@@ -70,7 +91,7 @@
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, depth)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
