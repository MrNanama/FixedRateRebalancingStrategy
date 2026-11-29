# Round 31: ACCEPTED

**Change:** Keep the incumbent and add a bounded equity tail-risk premium overlay. Go long SPY against IEF when recent SPY returns have a substantially heavier downside than upside tail, and take the opposite tilt when the upside tail is heavier.

**Reason:** A smooth equity decline and a quiet market punctuated by sharp losses can have the same cumulative return, but they pose different risks to investors. Centering and standardizing the returns lets us test whether that asymmetry predicts relative returns without simply trading the direction or volatility of the recent move.

**Learned from earlier rounds:** The daily leverage-reset reversal added only 0.003 to net Sharpe and did not improve the second half. The equity cost-basis overlay looked stronger in aggregate but also lost in the second half. Neither result justifies changing the incumbent. The next test should use a different source of return than short-lived flow reversals or continuation after a price move.

**Economic mechanism:** The new return source is compensation for holding equity exposure with asymmetric tail risk. Investors who particularly dislike abrupt losses may demand a discount to hold equities when recent returns make downside risk salient. Conversely, investors may pay up for equity exposure when sharp upside moves make it attractive, reducing its prospective return. The overlay tests whether those pricing effects persist relative to intermediate Treasuries. Realized skewness is a proxy for perceived risk, not a direct measure of what investors pay for it. The incumbent retains its institutional rebalancing, intraday liquidity-provision, and month-end Treasury benchmark trades.

**Justification:** This adds a signed directional forecast rather than scaling the incumbent. It needs neither an equity drawdown nor a Treasury rally, and it does not bet that the latest large move will reverse. A symmetric high-volatility window produces no tilt, while a window with a heavy downside tail can produce a long tilt even if SPY rose over the window.

**Formula:** Run the supplied current-best code unchanged through its raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t is the supplied threshold_signal, M_t is the supplied m_calendar, and U_t is the supplied intraday_overlay. On the same sorted paired adjusted close-to-close return index, take the 63 SPY simple returns ending at t. Let m_t be their arithmetic mean and let s_t be the square root of the arithmetic mean of (r-m_t)^2. Compute K_t as the arithmetic mean of ((r-m_t)/s_t)^3. Set J_t = -0.25*sign(K_t)*clip((abs(K_t)-0.25)/1.25,0,1), or zero if the full window is unavailable, any input is nonfinite, or s_t is zero. Set H_t = (J_t + J_{t-1} + J_{t-2} + J_{t-3} + J_{t-4})/5. The position decided at close t is clip(B_t + H_t,-1.5,1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.845, "sharpe_before_costs": 0.946, "sharpe_if_traded_next_open_to_close": 0.654, "return_per_year": 0.0937, "volatility_per_year": 0.1109, "max_drawdown": -0.152, "position_traded_per_year": 56.3, "average_absolute_position": 0.269, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": 0.037, "share_of_resamples_better": 0.809, "sharpe_difference_first_half": 0.055, "sharpe_difference_second_half": 0.017, "improves": true}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 63%

## Checks

{
 "improves_after_costs": true,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its rebalancing, intraday reversal, and month-end signals and adds a bounded tilt toward SPY over IEF when recent SPY returns are negatively skewed, and away from SPY when they are positively skewed.",
 "change_type": "new idea",
 "concerns": "Realized SPY skewness is a noisy proxy for priced tail risk and does not measure Treasury tail risk. The code also adds a final guard that zeros the entire position when either fund's daily return is nonfinite, whereas the proposal specifies a nonfinite-input guard only for the overlay.",
 "reasons": "The code uses the latest 63 SPY returns to compute skewness and adds a smoothed, capped tilt in the proposed direction. Downside-risk aversion and demand for upside exposure give that direction a plausible risk-premium rationale, while the incumbent signals remain intact on finite-return dates."
}

## Verdict

Accepted: all checks passed. Reviewer (new idea): The code uses the latest 63 SPY returns to compute skewness and adds a smoothed, capped tilt in the proposed direction. Downside-risk aversion and demand for upside exposure give that direction a plausible risk-premium rationale, while the incumbent signals remain intact on finite-return dates.

## Code change

```diff
--- previous best
+++ new
@@ -33,6 +33,23 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def tail_risk_overlay(stock_returns: pd.Series) -> pd.Series:
+    returns = stock_returns.to_numpy(dtype=float)
+    raw = np.zeros(len(returns), dtype=float)
+    for end in range(63, len(returns) + 1):
+        sample = returns[end - 63:end]
+        if not np.isfinite(sample).all() or np.all(sample == sample[0]):
+            continue
+        centered = sample - sample.mean()
+        scale = np.sqrt(np.mean(centered ** 2))
+        if scale == 0.0:
+            continue
+        skew = np.mean((centered / scale) ** 3)
+        raw[end - 1] = -0.25 * np.sign(skew) * np.clip((abs(skew) - 0.25) / 1.25, 0.0, 1.0)
+    j = pd.Series(raw, index=stock_returns.index)
+    return (j + j.shift(1, fill_value=0.0) + j.shift(2, fill_value=0.0) +
+            j.shift(3, fill_value=0.0) + j.shift(4, fill_value=0.0)) / 5.0
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
              target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
@@ -53,7 +70,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns)).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -71,6 +88,7 @@
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
                               spy['$days_since_month_start'], intraday_overlay)
+            values = values.where(np.isfinite(returns).all(axis=1), 0.0)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
