# Round 34: rejected

**Change:** Keep the incumbent and add a bounded order-splitting overlay. Go long SPY against IEF when SPY repeatedly closes near its session high on unusually heavy volume; take the opposite tilt when it repeatedly closes near its session low.

**Reason:** The incumbent's intraday fade treats two equally large open-to-close moves alike even if one is isolated and the other is part of several heavy-volume sessions with closes near the same end of the range. A five-session signal tests whether the second pattern points to demand that has not finished trading, while limiting the influence of any one session.

**Learned from earlier rounds:** The equity tail-risk overlay improved net Sharpe in both halves. Neither the failed break-and-reclaim trade nor the delayed corporate financing-cost trade improved on it. So far, fading large intraday spread moves has worked, but that does not tell us whether repeated high-volume buying or selling predicts follow-through.

**Economic mechanism:** The new source of return is price pressure from large equity orders executed over several sessions. Institutions may split orders to limit market impact. If repeated high-volume closes near one end of SPY's daily range reflect sustained demand from those orders, the unfinished portion can continue to push SPY relative to IEF after the decision close. The incumbent still trades allocation drift, temporary intraday imbalances, month-end Treasury benchmark demand, and the equity tail-risk premium.

**Justification:** This adds a directional forecast rather than resizing the intraday fade. It can follow repeated equity buying even when the incumbent fades today's relative move. Unlike the rejected opening-gap trade, it does not infer delayed news repricing from a single price jump. Unlike the rejected equity-depth trade, it uses high participation and signed closing location, not a wide range on modest volume. Daily range and volume do not identify institutional orders: news or the final session of a large order can produce the same pattern without leaving any demand to trade.

**Formula:** Let B_t be the supplied current-best score before its final clip: threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns), with every term computed exactly as supplied. On the same sorted paired-close index, let H_t, L_t, P_t, and V_t be SPY's same-day adjusted high, adjusted low, adjusted close, and volume. Compute close location C_t = clip((2*P_t - H_t - L_t)/(H_t - L_t), -1, 1). Let M_t be median SPY volume over the 63 paired observations strictly before t. Compute A_t = clip((V_t/M_t - 1)/1, 0, 1) and X_t = A_t*C_t. Set S_t to the arithmetic mean of X_t through X_{t-4}. Set O_t = 0.25*sign(S_t)*clip((abs(S_t) - 0.10)/0.30, 0, 1). The position decided at close t is clip(B_t + O_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.82, "sharpe_before_costs": 0.923, "sharpe_if_traded_next_open_to_close": 0.633, "return_per_year": 0.0875, "volatility_per_year": 0.1067, "max_drawdown": -0.1268, "position_traded_per_year": 55.4, "average_absolute_position": 0.265, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a bounded equity tail-risk premium overlay. Go long SPY against IEF when recent SPY returns have a substantially heavier downside than upside tail, and take the opposite tilt when the upside tail is heavier.: {"sharpe_difference": -0.026, "share_of_resamples_better": 0.119, "sharpe_difference_first_half": -0.011, "sharpe_difference_second_half": -0.054, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 18%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions retain the incumbent's rebalancing, intraday reversal, calendar, and skew signals and add a bounded continuation tilt based on where SPY closes within its daily range on above-normal volume.",
 "change_type": "new idea",
 "concerns": "Volume and closing location do not identify institutional orders or show that any orders remain unfinished. The five-session average can also trigger on one sufficiently strong session, so repeated buying or selling is not required. The inherited month-end Treasury-demand tilt is calendar-based, not a direct measure of demand.",
 "reasons": "The code adds up to \u00b10.25 before the final position clip, using signed closing location weighted by volume relative to its prior 63-session median. Persistent order flow is a plausible reason for this signal to predict SPY continuation relative to IEF, and the incumbent signals remain intact."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code adds up to ±0.25 before the final position clip, using signed closing location weighted by volume relative to its prior 63-session median. Persistent order flow is a plausible reason for this signal to predict SPY continuation relative to IEF, and the incumbent signals remain intact.

## Code change

```diff
--- previous best
+++ new
@@ -50,8 +50,23 @@
     return (j + j.shift(1, fill_value=0.0) + j.shift(2, fill_value=0.0) +
             j.shift(3, fill_value=0.0) + j.shift(4, fill_value=0.0)) / 5.0
 
+def order_splitting_overlay(spy: pd.DataFrame, prices: pd.Series) -> pd.Series:
+    high = spy['$high'].astype(float)
+    low = spy['$low'].astype(float)
+    volume = spy['$volume'].astype(float)
+    volume = volume.where(np.isfinite(volume) & (volume > 0.0))
+    median_volume = volume.shift(1).rolling(63, min_periods=63).median()
+    valid_prices = (np.isfinite(high) & np.isfinite(low) & np.isfinite(prices) &
+                    (high > low) & (low > 0.0) & (prices > 0.0))
+    location = ((2.0 * prices - high - low).where(valid_prices) /
+                (high - low).where(valid_prices)).clip(-1.0, 1.0)
+    participation = (volume / median_volume - 1.0).clip(0.0, 1.0)
+    x = participation * location
+    s = x.rolling(5, min_periods=5).mean()
+    return (0.25 * np.sign(s) * ((s.abs() - 0.10) / 0.30).clip(0.0, 1.0)).fillna(0.0)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             order_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -70,7 +85,8 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns)).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns) +
+            order_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -79,15 +95,17 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
-            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            spy_paired = data.xs('SPY', level='instrument').reindex(close.index)
+            spy = spy_paired.reindex(returns.index)
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
             log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            order_overlay = order_splitting_overlay(spy_paired, close['SPY']).reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, order_overlay)
             values = values.where(np.isfinite(returns).all(axis=1), 0.0)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
```
