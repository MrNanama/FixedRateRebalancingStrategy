# Round 26: rejected

**Change:** Keep the incumbent and add a bounded short-SPY, long-IEF overlay when a proxy for defined-benefit pension funding rises above its recent high. Test whether pension plans lock in improved funding by shifting from equities into duration over the following sessions.

**Reason:** The incumbent assumes institutions trade to restore existing allocation targets. Pension plans with funding-based glide paths can instead change their targets when their funded status improves. A recent high tests for newly improved funding rather than keeping the overlay active whenever funding looks strong.

**Learned from earlier rounds:** Month-end Treasury benchmark demand improved net Sharpe in both halves, but the Treasury income-carry overlay improved it only in aggregate. The equity cost-basis overlay likewise passed the resampling hurdle but failed in the second half. A new test should target a distinct source of demand rather than treat either pooled improvement as a reliable signal.

**Economic mechanism:** The new return source is demand from defined-benefit pension plans that de-risk as their assets rise relative to the present value of their liabilities. Equity gains improve the asset side, while rising yields can reduce the value of long-duration liabilities by more than they reduce the value of the plan's bond holdings. Plans that reach a funded-status milestone may sell growth assets and buy duration to lock in the improvement. If that transition is executed in stages and some of the duration demand reaches intermediate Treasuries, IEF can outperform SPY after the signal close. The incumbent still trades allocation drift, temporary intraday price pressure, and month-end benchmark demand.

**Justification:** This is a separate directional trade, not a multiplier on fixed-weight rebalancing. It models the gap between asset and liability duration, so it can signal equity selling even after SPY falls if the estimated value of liabilities falls further. The overlay is one-sided because locking in a funding gain need not imply reversing the allocation after a setback. A recent high in the proxy is not an observed funding milestone; actual plans differ in their funding levels, liability duration, and execution.

**Formula:** Use the supplied current-best code unchanged through its unclipped score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t - 0.25*1[$days_to_month_end == 1], where T_t is threshold_signal, M_t is m_calendar, and U_t is intraday_overlay, all computed exactly as supplied. On the same sorted paired adjusted-close series, define Q_t = 0.60*log(P_SPY,t) - 1.60*log(P_IEF,t). This proxies the log asset-to-liability ratio of a 60/40 plan whose liabilities have twice IEF's interest-rate sensitivity: the IEF coefficient is 0.40 - 2.00. Let N_t = max(Q_{t-4}, ..., Q_t) and A_t = max(Q_{t-130}, ..., Q_{t-5}). Set H_t = -0.25*clip((N_t - A_t)/0.03, 0, 1). The position decided at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.786, "sharpe_before_costs": 0.888, "sharpe_if_traded_next_open_to_close": 0.618, "return_per_year": 0.0863, "volatility_per_year": 0.1098, "max_drawdown": -0.1271, "position_traded_per_year": 56.5, "average_absolute_position": 0.283, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.022, "share_of_resamples_better": 0.039, "sharpe_difference_first_half": -0.004, "sharpe_difference_second_half": -0.054, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 11%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains allocation-drift, calendar, and intraday reversal signals and adds a bounded short-SPY, long-IEF tilt when a pension funding proxy makes a recent breakout, anticipating equity sales and bond purchases by plans locking in funding gains.",
 "change_type": "new idea",
 "concerns": "The code matches the formula. The proxy uses IEF total returns rather than liability discount rates, and its rolling high is not an observed funding trigger. It also remains active while a breakout stays in the five-session window, even if the proxy has since fallen. Whether pension demand reaches intermediate Treasuries by the next close is uncertain.",
 "reasons": "The existing rebalancing signals remain intact. The overlay has a plausible economic direction: equity gains or a decline in estimated liabilities can improve funding, giving pension plans a reason to sell equities and buy duration."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The existing rebalancing signals remain intact. The overlay has a plausible economic direction: equity gains or a decline in estimated liabilities can improve funding, giving pension plans a reason to sell equities and buy duration.

## Code change

```diff
--- previous best
+++ new
@@ -33,9 +33,16 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
+def funding_overlay(close: pd.DataFrame) -> pd.Series:
+    log_close = np.log(close.where(np.isfinite(close) & (close > 0.0)))
+    q = 0.60 * log_close['SPY'] - 1.60 * log_close['IEF']
+    recent_high = q.rolling(5, min_periods=5).max()
+    prior_high = q.rolling(126, min_periods=126).max().shift(5)
+    return (-0.25 * ((recent_high - prior_high) / 0.03).clip(0.0, 1.0)).fillna(0.0)
+
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
              target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
-             threshold_share=THRESHOLD_SHARE) -> pd.Series:
+             threshold_share=THRESHOLD_SHARE, funding=0.0) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
     m_threshold = -threshold / scale
@@ -53,7 +60,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + funding).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -69,8 +76,9 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            funding = funding_overlay(close).reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, funding=funding)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
