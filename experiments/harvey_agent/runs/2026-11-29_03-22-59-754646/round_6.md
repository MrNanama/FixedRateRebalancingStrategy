# Round 6: rejected

**Change:** Add a slow relative-momentum position that follows the SPY-versus-IEF trend from 12 months ago to one month ago. Keep every existing rebalancing component unchanged.

**Reason:** The current rule trades against allocation drift or anticipates the reversal of temporary flows. It does not separately trade persistent repricing. Skipping the most recent month keeps the new signal from simply taking the opposite side of the latest rebalancing signal, and the long lookback should limit incremental turnover.

**Learned from earlier rounds:** Sizing the month-end trade by allocation drift improved net Sharpe from 0.673 to 0.717 and beat the prior rule in 87.7% of resamples. Volatility sizing, quarter-end upweighting, smaller first-day reversals, and a threshold no-trade band all failed. The band cut turnover but gave up too much gross return.

**Economic mechanism:** The new return source is medium-term continuation from gradual repricing of growth and interest-rate expectations. Investors can update those expectations at different speeds, and strategic allocators can take time to implement changes, so the relative move in stocks versus Treasuries may persist. That can coexist with short-lived price pressure from institutions trading against portfolio drift.

**Justification:** This is a new directional forecast, not a sizing rule. It can add to or offset the rebalancing position, or establish a position when the current rule is near flat. Its direction follows older relative performance while deliberately excluding the latest 21 trading observations.

**Formula:** Use paired adjusted closes P_S and P_B and their close-to-close simple returns r_S,t and r_B,t. Define D(w,t) = w*(1+r_S,t) / (w*(1+r_S,t) + (1-w)*(1+r_B,t)). For each delta in {0, 0.001, ..., 0.025}, initialize its stored weight w_delta to 0.60. On each valid return date, compute d_delta = D(w_delta,t) and set T_t = mean(d_delta) - 0.60. Then update each stored weight to 0.60 if abs(w_delta - 0.60) >= delta - 1e-12, and to d_delta otherwise; the reset test uses the pre-drift weight. For the calendar portfolio, initialize its stored weight v to 0.60 and a previous-month-end flag to false. Each day compute C_t = D(v,t) - 0.60, then store v = 0.60 if the previous-month-end flag was true and v = 0.60 + C_t otherwise; then set the flag to ($days_to_month_end == 0) for the current date. On the first trading day of a month ($days_since_month_start == 0), set M_t to the sign of the previous calendar month's C on its date with $days_to_month_end == 3, taking the maximum C if multiple dates qualify and using zero if none qualify. Otherwise, on dates with 0 <= $days_to_month_end <= 4, set M_t = clip(-C_t / 0.005, -1, 1); on other dates set M_t = 0. On the paired close series let L_t = log(P_S,t / P_B,t). Set U_t = 0.30 * clip((L_{t-21} - L_{t-252}) / 0.15, -1, 1), using zero when either lag is unavailable. The position decided at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.696, "sharpe_before_costs": 0.775, "sharpe_if_traded_next_open_to_close": 0.322, "return_per_year": 0.0741, "volatility_per_year": 0.1065, "max_drawdown": -0.1841, "position_traded_per_year": 42.3, "average_absolute_position": 0.281, "share_of_days_with_a_position": 1.0}

Against accepted change: Replace the full-size month-end calendar trade with a position that scales linearly with the simulated weight deviation until it reaches the current full size. Leave the threshold signal and first-day reversal unchanged.: {"sharpe_difference": -0.021, "share_of_resamples_better": 0.448, "sharpe_difference_first_half": 0.132, "sharpe_difference_second_half": -0.189, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 96%
Share of days on which the position differs: 93%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule combines contrarian trades based on estimated institutional rebalancing with a momentum position that follows SPY's performance relative to IEF from 252 to 21 paired trading observations ago.",
 "change_type": "new idea",
 "concerns": "No material mismatch: the 12-month and one-month horizons are observation-based approximations, not exact calendar intervals.",
 "reasons": "The code preserves the existing rebalancing signals and adds a bounded directional forecast based on lagged relative returns. Gradual repricing and slow portfolio adjustments give relative performance a plausible reason to persist."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code preserves the existing rebalancing signals and adds a bounded directional forecast based on lagged relative returns. Gradual repricing and slow portfolio adjustments give relative performance a plausible reason to persist.

## Code change

```diff
--- previous best
+++ new
@@ -33,8 +33,9 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
-def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, target=TARGET, deltas=DELTAS,
-             scale=SCALE, window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
+def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, momentum,
+             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
     m_threshold = -threshold / scale
@@ -50,18 +51,20 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + momentum).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
     result = pd.DataFrame({'position': 0.0}, index=data.index)
     if not data.empty:
         close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
+        log_relative = np.log(close['SPY'] / close['IEF'])
+        momentum = (0.30 * ((log_relative.shift(21) - log_relative.shift(252)) / 0.15).clip(-1.0, 1.0)).fillna(0.0)
         returns = close.pct_change(fill_method=None).dropna()
         if not returns.empty:
             spy = data.xs('SPY', level='instrument').reindex(returns.index)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'])
+                              spy['$days_since_month_start'], momentum.reindex(returns.index))
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
