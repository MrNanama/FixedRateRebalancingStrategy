# Round 32: rejected

**Change:** Keep the incumbent and add a one-session long-SPY, short-IEF overlay when SPY breaks below its prior 21-session low intraday but closes back above it. Size the trade by how far SPY broke the level and how convincingly it recovered.

**Reason:** The incumbent's intraday fade uses the open and close, so it can miss a selloff and recovery that leave SPY near its opening price. The daily low lets us distinguish that path from an otherwise similar session in which SPY never broke a recent low.

**Learned from earlier rounds:** The equity tail-risk overlay raised net Sharpe from 0.808 to 0.845, improved both halves, and beat the prior rule in 80.9% of resamples. The incumbent already captures broad intraday reversal and a slower equity tail premium. This round tests whether a specific price level can trigger temporary selling that neither signal identifies.

**Economic mechanism:** The new return source is the unwind of price pressure from stop-loss orders and rule-based exits. A break below a widely visible recent low can turn resting stops into sell orders and trigger equity exposure cuts. A close back above the level suggests that the market absorbed the selling rather than settling at a lower valuation. If a price concession remains at the close, SPY can recover relative to IEF after the triggered selling subsides. The rest of the rule continues to trade allocation drift, intraday liquidity provision, month-end Treasury benchmark demand, and the equity tail-risk premium.

**Justification:** This is a new directional forecast, not a multiplier on the existing intraday fade. It requires a break and reclaim of a level fixed before the session; a large intraday decline alone does not qualify. It is one-sided because the hypothesis concerns forced exits from long equity positions. OHLC data cannot identify stop orders, and a reclaim that has already fully reversed the price concession may leave nothing to trade.

**Formula:** Let B_t be the supplied current-best score before its final clip: threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns), all computed exactly as supplied. On the incumbent's sorted paired-close index, let L_t be the minimum SPY adjusted $low over the 21 observations strictly before t. Let A_t be the arithmetic mean of log(SPY $high / SPY $low) over those same 21 observations. Using today's SPY adjusted low l_t and close p_t, compute penetration D_t = log(L_t/l_t) and reclaim R_t = log(p_t/L_t). Set H_t = 0.30 * clip((D_t/A_t - 0.10)/0.50, 0, 1) * clip((R_t/A_t)/0.50, 0, 1). Set H_t = 0 if the full reference window is unavailable, any required price is nonfinite or nonpositive, any reference high is below its low, or A_t <= 0. The close-t position is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.822, "sharpe_before_costs": 0.921, "sharpe_if_traded_next_open_to_close": 0.601, "return_per_year": 0.092, "volatility_per_year": 0.112, "max_drawdown": -0.152, "position_traded_per_year": 56.0, "average_absolute_position": 0.272, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a bounded equity tail-risk premium overlay. Go long SPY against IEF when recent SPY returns have a substantially heavier downside than upside tail, and take the opposite tilt when the upside tail is heavier.: {"sharpe_difference": -0.024, "share_of_resamples_better": 0.27, "sharpe_difference_first_half": 0.004, "sharpe_difference_second_half": -0.066, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 4%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains allocation-drift, calendar, intraday reversal, and equity skew signals, and adds a long-SPY/short-IEF tilt when SPY breaks its prior 21-session low and closes back above it, consistent with a rebound after forced selling.",
 "change_type": "new idea",
 "concerns": "OHLC data cannot establish that stop-loss orders drove the break or that any price concession remains at the close. The retained month-end overlay is a fixed calendar tilt, not a direct measure of Treasury benchmark demand.",
 "reasons": "The code uses only prior paired-close observations to set the reference low and typical range, then sizes the additive tilt by today's penetration and reclaim before clipping the combined position. This implements a plausible temporary selling-pressure hypothesis without replacing the incumbent's economic signals."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code uses only prior paired-close observations to set the reference low and typical range, then sizes the additive tilt by today's penetration and reclaim before clipping the combined position. This implements a plausible temporary selling-pressure hypothesis without replacing the incumbent's economic signals.

## Code change

```diff
--- previous best
+++ new
@@ -50,8 +50,27 @@
     return (j + j.shift(1, fill_value=0.0) + j.shift(2, fill_value=0.0) +
             j.shift(3, fill_value=0.0) + j.shift(4, fill_value=0.0)) / 5.0
 
+def reclaim_overlay(spy, stock_close: pd.Series) -> pd.Series:
+    low = spy['$low'].astype(float)
+    high = spy['$high'].astype(float)
+    low = low.where(np.isfinite(low) & (low > 0.0))
+    high = high.where(np.isfinite(high) & (high > 0.0) & (high >= low))
+    stock_close = stock_close.where(np.isfinite(stock_close) & (stock_close > 0.0))
+
+    prior_low = low.rolling(21, min_periods=21).min().shift(1)
+    with np.errstate(divide='ignore', over='ignore', under='ignore', invalid='ignore'):
+        log_range = np.log(high / low)
+        log_range = log_range.where(np.isfinite(log_range), np.log(high) - np.log(low))
+        average_range = log_range.rolling(21, min_periods=21).mean().shift(1)
+        average_range = average_range.where(average_range > 0.0)
+        penetration = np.log(prior_low / low)
+        reclaim = np.log(stock_close / prior_low)
+        overlay = (0.30 * ((penetration / average_range - 0.10) / 0.50).clip(0.0, 1.0) *
+                   ((reclaim / average_range) / 0.50).clip(0.0, 1.0))
+    return overlay.fillna(0.0)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             stop_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -70,7 +89,8 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns)).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns) +
+            stop_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -79,7 +99,9 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
-            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            spy_paired = data.xs('SPY', level='instrument').reindex(close.index)
+            spy = spy_paired.reindex(returns.index)
+            stop_overlay = reclaim_overlay(spy_paired, close['SPY']).reindex(returns.index)
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
             log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
@@ -87,7 +109,7 @@
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, stop_overlay)
             values = values.where(np.isfinite(returns).all(axis=1), 0.0)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
```
