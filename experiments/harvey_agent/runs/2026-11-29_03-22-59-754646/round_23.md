# Round 23: rejected

**Change:** Keep the incumbent and add a five-session January reversal trade that buys whichever ETF had larger estimated tax-loss selling incentives at the December close. Take no overlay when the estimated incentives are equal.

**Reason:** The incumbent models selling winners to restore portfolio weights. Year-end tax-loss harvesting can instead put selling pressure on losers. Using a range of recent purchase prices gives the overlay a way to distinguish which ETF was more exposed to that pressure, rather than assuming a fixed January bid for stocks.

**Learned from earlier rounds:** The accepted Treasury benchmark trade improved net Sharpe in both halves, but the post-quarter-end dealer trade, auction proxy, and Friday premium all hurt in both halves. The recent Treasury uncertainty tilt also failed to improve consistently. A calendar deadline is useful when it identifies a reason to trade, but the deadline alone does not tell us which asset faces more pressure.

**Economic mechanism:** The new return source is the unwind of temporary price pressure from year-end tax-loss harvesting. Taxable investors have an incentive to realize losses before the tax year closes. If that selling depresses one ETF more than the other and the pressure persists through the December close, the more affected ETF can recover relative to the other in early January. The trade relies on the selling pressure ending, not on the same investors buying back immediately. Substitution into similar ETFs and anticipation by other traders can weaken or eliminate the effect.

**Justification:** This is a separate directional forecast, not a change to the incumbent's month-turn reversal. Its sign comes from estimated losses on recent purchase lots in each ETF, not from simulated portfolio drift. Unlike the rejected turn-of-month contribution trade, it can favor either asset and is active only across the tax-year boundary. Adjusted closes are a proxy for economic losses, not a reconstruction of taxable cost bases or actual investor holdings.

**Formula:** Keep the supplied current-best code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t, M_t, and U_t are the supplied threshold_signal, m_calendar, and intraday_overlay. Let d be the date in December with $days_to_month_end == 0. For each ETF i, take the 126 paired adjusted closes strictly before d. For each such date j, calculate the proxy lot loss L_i,j = max(0, 1 - P_i,d/P_i,j), where P is the adjusted close. Let A_i be the arithmetic mean of those 126 losses. At d compute J = 0.40*clip((A_SPY - A_IEF)/0.05, -1, 1). Set H_t = J at d and at the following January closes with $days_since_month_start in {0, 1, 2, 3}. Set H_t = 0 on all other dates and whenever the corresponding December snapshot is unavailable. The position decided at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.806, "sharpe_before_costs": 0.909, "sharpe_if_traded_next_open_to_close": 0.648, "return_per_year": 0.0878, "volatility_per_year": 0.1089, "max_drawdown": -0.1271, "position_traded_per_year": 56.3, "average_absolute_position": 0.275, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.002, "share_of_resamples_better": 0.416, "sharpe_difference_first_half": 0.001, "sharpe_difference_second_half": -0.005, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 2%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its rebalancing and short-term reversal signals and adds a year-turn tilt toward the ETF with larger estimated losses on recent purchase lots, betting that tax-loss selling pressure will fade.",
 "change_type": "new idea",
 "concerns": "No material proposal-code mismatch. Equally weighting hypothetical lots at adjusted closes does not measure taxable cost bases, actual holdings, or selling flows, and the pressure may dissipate before the December close.",
 "reasons": "The overlay uses only the December close and the prior 126 paired closes, favors the ETF with larger average proxy losses, and is zero when those losses are equal. The calendar confines the trade to the tax-year boundary, giving both its direction and timing a plausible economic basis."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The overlay uses only the December close and the prior 126 paired closes, favors the ETF with larger average proxy losses, and is zero when those losses are equal. The calendar confines the trade to the tax-year boundary, giving both its direction and timing a plausible economic basis.

## Code change

```diff
--- previous best
+++ new
@@ -33,8 +33,33 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def january_overlay(close, days_to_month_end, days_since_month_start) -> pd.Series:
+    index = close.index
+    month = index.to_period('M')
+    prices = close.to_numpy()
+    overlay = np.zeros(len(index), dtype=float)
+    snapshots = {}
+
+    december_end = (index.month == 12) & (days_to_month_end == 0).fillna(False).to_numpy(dtype=bool)
+    for i in np.flatnonzero(december_end):
+        if i < 126:
+            continue
+        window_prices = prices[i - 126:i + 1]
+        if not (np.isfinite(window_prices) & (window_prices > 0.0)).all():
+            continue
+        losses = np.maximum(0.0, 1.0 - window_prices[-1] / window_prices[:-1])
+        stock_loss, bond_loss = losses.mean(axis=0)
+        overlay[i] = 0.40 * np.clip((stock_loss - bond_loss) / 0.05, -1.0, 1.0)
+        snapshots[month[i]] = overlay[i]
+
+    early_january = (index.month == 1) & days_since_month_start.isin([0, 1, 2, 3]).to_numpy(dtype=bool)
+    for i in np.flatnonzero(early_january):
+        overlay[i] = snapshots.get(month[i] - 1, 0.0)
+
+    return pd.Series(overlay, index=index)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             tax_loss_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +78,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + tax_loss_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -62,15 +87,18 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
-            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            spy_close = data.xs('SPY', level='instrument').reindex(close.index)
+            spy = spy_close.reindex(returns.index)
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
             log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            tax_loss_overlay = january_overlay(close, spy_close['$days_to_month_end'],
+                                               spy_close['$days_since_month_start']).reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, tax_loss_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
