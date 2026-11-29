# Round 27: rejected

**Change:** Keep the incumbent and add a slow equity cash-flow overlay. Go long SPY against IEF when growth in SPY's estimated cash distributions has accelerated, and take the opposite tilt when it has decelerated.

**Reason:** Most prior directional overlays inferred demand or news from prices. Distribution growth provides a separate observable tied to corporate payouts, and updating it only at quarter-end keeps incremental turnover low.

**Learned from earlier rounds:** The pension funding proxy lowered net Sharpe in both halves, so a new high in modeled funding was not a reliable trigger for follow-on trades. The Treasury carry overlay was cheap to trade but did not improve both halves. The strongest accepted additions remain the intraday liquidity reversal and the final-session Treasury benchmark trade.

**Economic mechanism:** The new return source is delayed equity repricing when aggregate corporate cash-flow growth changes. Firms tend to smooth dividends, so a broad acceleration in payouts can signal that companies see stronger cash generation as durable. If investors only gradually revise their expectations for future cash flows, SPY can outperform IEF, whose underlying Treasury coupons do not participate in corporate earnings growth. Deceleration gives the opposite forecast. Fund distributions are an imperfect proxy: payout policy, index composition, and distribution timing can move them without a corresponding change in underlying earnings.

**Justification:** This is a separate directional forecast, not a multiplier on rebalancing, a price trend, or a repeat of the Treasury carry trade. It compares growth rates in estimated cash paid per share; it neither divides by today's price nor assumes that higher current income directly raises next-period returns. The test is whether a change in payout growth predicts relative repricing after the distributions are observable.

**Formula:** Keep the supplied incumbent unchanged through its unclipped score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t, M_t, and U_t are the supplied threshold_signal, m_calendar, and intraday_overlay. On the same sorted paired-close index, let P_t be SPY's adjusted close and f_t its $factor, with adjusted close = unadjusted close times factor. Compute a_t = 1 - f_{t-1}/f_t. Estimate the cash distribution per unadjusted share as D_t = (P_{t-1}/f_{t-1})*a_t when 0.000001 < a_t <= 0.02, and zero otherwise for valid inputs. At each calendar quarter-end close q, identified by $days_to_quarter_end == 0, compute S0 as the sum of D over quarters q-3 through q, S1 over q-7 through q-4, and S2 over q-11 through q-8. With all three sums valid and positive, set A_q = log(S0/S1) - log(S1/S2) and H_q = 0.25*clip(A_q/0.10, -1, 1); otherwise set H_q = 0. Use the latest H_q from a quarter-end at or before t, or zero before the first update. The position decided at close t is clip(B_t + H_q, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.835, "sharpe_before_costs": 0.935, "sharpe_if_traded_next_open_to_close": 0.569, "return_per_year": 0.0935, "volatility_per_year": 0.112, "max_drawdown": -0.1503, "position_traded_per_year": 56.3, "average_absolute_position": 0.314, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": 0.027, "share_of_resamples_better": 0.588, "sharpe_difference_first_half": -0.015, "sharpe_difference_second_half": 0.104, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 78%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule keeps its rebalancing and short-term reversal signals and adds a quarterly tilt toward SPY over IEF when estimated SPY distribution growth accelerates, betting on gradual repricing of equity cash-flow expectations.",
 "change_type": "new idea",
 "concerns": "Unlike the proposal's zero treatment for out-of-range adjustments with otherwise valid inputs, the code treats absolute factor changes above 2% as missing, which can disable the overlay until the affected quarter rolls out of the 12-quarter window. It also requires a flagged quarter-start observation but does not check for missing interior dates. The cash-flow interpretation depends on $factor encoding distributions as assumed.",
 "reasons": "The incumbent is unchanged before the final clip, and the added tilt is bounded at \u00b10.25 and uses only completed quarters. Acceleration in estimated payouts has a plausible link to durable corporate cash generation and thus to equity cash-flow expectations relative to fixed Treasury coupons, even though its predictive value is untested."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The incumbent is unchanged before the final clip, and the added tilt is bounded at ±0.25 and uses only completed quarters. Acceleration in estimated payouts has a plausible link to durable corporate cash generation and thus to equity cash-flow expectations relative to fixed Treasury coupons, even though its predictive value is untested.

## Code change

```diff
--- previous best
+++ new
@@ -33,8 +33,53 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def cash_flow_overlay(spy_close, spy_data) -> pd.Series:
+    index = spy_close.index
+    factor = spy_data['$factor'].astype(float)
+    previous_factor = factor.shift(1)
+    previous_close = spy_close.shift(1)
+    valid = (np.isfinite(factor) & (factor > 0.0) &
+             np.isfinite(previous_factor) & (previous_factor > 0.0) &
+             np.isfinite(previous_close) & (previous_close > 0.0))
+    with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
+        adjustment = 1.0 - previous_factor / factor
+        valid &= adjustment.abs() <= 0.02
+        payout = (previous_close / previous_factor) * adjustment
+        distributions = payout.where(adjustment > 0.000001, 0.0).where(valid)
+
+    quarters = index.to_period('Q').asi8
+    quarter_start = ((index.month - 1) % 3 == 0) & (spy_data['$days_since_month_start'] == 0).fillna(False).to_numpy()
+    quarter_end = (spy_data['$days_to_quarter_end'] == 0).fillna(False).to_numpy()
+    completed = {}
+    active_quarter = None
+    quarter_valid = False
+    quarter_total = 0.0
+    held = 0.0
+    overlay = np.empty(len(index), dtype=float)
+    for i, (quarter, start, end, distribution) in enumerate(zip(quarters, quarter_start, quarter_end, distributions.to_numpy())):
+        if quarter != active_quarter:
+            active_quarter = quarter
+            quarter_valid = bool(start)
+            quarter_total = 0.0
+        if np.isfinite(distribution):
+            quarter_total += float(distribution)
+        else:
+            quarter_valid = False
+        if end:
+            completed[quarter] = quarter_total if quarter_valid else np.nan
+            held = 0.0
+            totals = np.array([completed.get(quarter - lag, np.nan) for lag in range(11, -1, -1)])
+            if np.isfinite(totals).all():
+                s2, s1, s0 = totals.reshape(3, 4).sum(axis=1)
+                if np.isfinite([s0, s1, s2]).all() and min(s0, s1, s2) > 0.0:
+                    log_s0, log_s1, log_s2 = np.log([s0, s1, s2])
+                    acceleration = (log_s0 - log_s1) - (log_s1 - log_s2)
+                    held = 0.25 * np.clip(acceleration / 0.10, -1.0, 1.0)
+        overlay[i] = held
+    return pd.Series(overlay, index=index)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             cash_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +98,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + cash_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -62,7 +107,9 @@
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
-            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            paired_spy = data.xs('SPY', level='instrument').reindex(close.index)
+            spy = paired_spy.reindex(returns.index)
+            cash_overlay = cash_flow_overlay(close['SPY'], paired_spy).reindex(returns.index)
             # Use the adjusted OHLC open directly, without applying $factor a second time.
             opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
             log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
@@ -70,7 +117,7 @@
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, cash_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
