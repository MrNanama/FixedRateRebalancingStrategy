# Round 25: rejected

**Change:** Keep the incumbent and add a slow Treasury income-carry overlay. Go long IEF against SPY when IEF's estimated trailing cash distribution yield is high relative to its own history, and take the opposite tilt when it is low.

**Reason:** The last test inferred investor behavior from the path of equity prices and volume. This test uses a different observable: the cash income IEF has paid relative to its price. The overlay should change slowly, so it can test a distinct source of return without requiring frequent trades.

**Learned from earlier rounds:** The disposition-effect overlay cleared the resampling hurdle but hurt net Sharpe in the second half, so its full-sample gain was not enough. Earlier price-based trend and risk-premium proxies also failed to deliver consistent gains across halves. The incumbent's most convincing improvement came from a specific source of Treasury demand at month-end.

**Economic mechanism:** The new return source is variation in the income earned per dollar invested in intermediate Treasuries. When IEF pays more income per dollar than usual, that income provides a larger cushion against price declines. If higher income persists as the fund rolls its holdings and is not offset by further yield increases or a higher equity premium, IEF's prospective total return can improve relative to SPY. The other components continue to trade institutional rebalancing, temporary intraday price pressure, and month-end benchmark demand.

**Justification:** This is a separate directional forecast, not a multiplier on the incumbent or a bet that a recent IEF move will continue or reverse. Changes in distributions can change the overlay even at the same IEF price. Comparing IEF with its own history avoids treating Treasury distributions and equity dividends as directly comparable. Trailing distributions are a lagging proxy for carry, not a yield-to-maturity estimate; the test can fail if rate or inflation repricing overwhelms the income advantage.

**Formula:** Run the supplied current-best code unchanged through its unclipped score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t is the supplied threshold_signal, M_t is the supplied m_calendar, and U_t is the supplied intraday_overlay. On the same sorted paired close index, let P_t be IEF's adjusted close and f_t its $factor, using the convention adjusted close = unadjusted close times factor. For each date t with valid positive inputs, compute a_t = f_t/f_{t-1} - 1. Define the cash distribution proxy in adjusted price units as D_t = P_{t-1}*a_t if 0.000001 < a_t <= 0.02 and D_t = 0 otherwise. If either required factor or prior close is missing, nonfinite, or nonpositive, mark D_t unavailable. Set Y_t = sum(D_{t-251}, ..., D_t)/P_t with a full 252-observation window. Let Z_t be the median of the 504 Y observations strictly before t, requiring all 504. Set H_t = -0.25*clip((Y_t-Z_t)/0.015, -1, 1), or zero when either input is unavailable. The close-t position is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.818, "sharpe_before_costs": 0.918, "sharpe_if_traded_next_open_to_close": 0.651, "return_per_year": 0.0916, "volatility_per_year": 0.112, "max_drawdown": -0.1366, "position_traded_per_year": 56.4, "average_absolute_position": 0.272, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": 0.011, "share_of_resamples_better": 0.624, "sharpe_difference_first_half": -0.02, "sharpe_difference_second_half": 0.064, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 79%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its rebalancing and short-term reversal signals and adds a tilt toward IEF when its estimated trailing distribution yield exceeds its own historical median, and toward SPY when it falls below.",
 "change_type": "new idea",
 "concerns": "The carry interpretation depends on $factor following the assumed convention and qualifying jumps reflecting cash distributions rather than other adjustments. Trailing distribution yield is not a forward Treasury yield or a direct measure of expected return relative to SPY.",
 "reasons": "The incumbent is unchanged, and the code adds a bounded, independent tilt in the stated direction using a median calculated only from prior observations. Persistent Treasury income can plausibly support IEF's relative total return, even though price moves can outweigh it."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The incumbent is unchanged, and the code adds a bounded, independent tilt in the stated direction using a median calculated only from prior observations. Persistent Treasury income can plausibly support IEF's relative total return, even though price moves can outweigh it.

## Code change

```diff
--- previous best
+++ new
@@ -33,8 +33,24 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def carry_overlay(ief_close: pd.Series, ief_factor: pd.Series) -> pd.Series:
+    # Convention: adjusted close = unadjusted close times factor.
+    factor = ief_factor.reindex(ief_close.index).astype(float)
+    factor = factor.where(np.isfinite(factor) & (factor > 0.0))
+    price = ief_close.where(np.isfinite(ief_close) & (ief_close > 0.0))
+    prior_factor = factor.shift(1)
+    prior_price = price.shift(1)
+    jump = factor / prior_factor - 1.0
+    valid = factor.notna() & prior_factor.notna() & prior_price.notna()
+    qualifying = (jump > 0.000001) & (jump <= 0.02)
+    distribution = (prior_price * jump.where(qualifying, 0.0)).where(valid)
+    trailing_yield = distribution.rolling(252, min_periods=252).sum() / price
+    trailing_yield = trailing_yield.where(np.isfinite(trailing_yield))
+    historical_median = trailing_yield.shift(1).rolling(504, min_periods=504).median()
+    return (-0.25 * ((trailing_yield - historical_median) / 0.015).clip(-1.0, 1.0)).fillna(0.0)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             income_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +69,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + income_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -69,8 +85,10 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            ief_factor = data['$factor'].xs('IEF', level='instrument')
+            income_overlay = carry_overlay(close['IEF'], ief_factor).reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, income_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
