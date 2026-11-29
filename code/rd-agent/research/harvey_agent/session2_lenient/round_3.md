# Round 3: ACCEPTED

**Change:** Replace the full-size month-end calendar trade with a position that scales linearly with the simulated weight deviation until it reaches the current full size. Leave the threshold signal and first-day reversal unchanged.

**Reason:** The baseline takes the same calendar position for a near-zero deviation as for a large one and can flip that position at full size when the deviation crosses zero. Scaling down small deviations tests whether those trades contribute enough gross return to justify their risk and turnover.

**Learned from earlier rounds:** Neither broad volatility scaling nor giving quarter-end trades more weight improved net Sharpe. The next test should distinguish between stronger and weaker rebalancing signals within the existing month-end window, rather than rescale whole groups of trades.

**Economic mechanism:** When returns push a balanced portfolio away from its target weights, institutions that rebalance sell the overweight asset and buy the underweight asset. The resulting price pressure can partially reverse after month-end.

**Justification:** For a portfolio returning to its target, the amount it needs to trade is proportional to the weight deviation. The proposed sizing uses that link for small deviations while retaining the baseline's full calendar exposure for larger deviations. It does not change the reversal trade.

**Formula:** From adjusted close-to-close simple returns, compute T_t and C_t with the supplied threshold_signal and calendar_signal functions unchanged: target 0.60, threshold deltas 0, 0.001, ..., 0.025, and last_day = ($days_to_month_end == 0). Define M_t in this order: (1) if $days_since_month_start == 0, set M_t to sign(C on the previous calendar month's day with $days_to_month_end == 3), or zero if that observation is unavailable; (2) otherwise, if 0 <= $days_to_month_end <= 4, set M_t = clip(-C_t / 0.005, -1, 1); (3) otherwise set M_t = 0. The position at close t is clip(0.5 * (-T_t / 0.015) + 0.5 * M_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.717, "sharpe_before_costs": 0.799, "sharpe_if_traded_next_open_to_close": 0.499, "return_per_year": 0.0728, "volatility_per_year": 0.1016, "max_drawdown": -0.1089, "position_traded_per_year": 41.7, "average_absolute_position": 0.25, "share_of_days_with_a_position": 1.0}

Against the paper's starting rule: {"sharpe_difference": 0.044, "share_of_resamples_better": 0.877, "improves": true}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 98%
Share of days on which the position differs: 10%

## Checks

{
 "improves_after_costs": true,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions anticipate institutional rebalancing by trading against simulated stock\u2013bond weight drift, sizing the month-end trade by the amount of drift up to a cap, and taking the opposite direction on the first trading day of the next month.",
 "change_type": "refinement",
 "concerns": "The reversal formula is preserved, but first-day detection now uses the supplied calendar field rather than the first observed row of each month, so the two implementations can differ when observations are missing. The final position is also newly clipped. The inherited calendar simulation resets its weight after computing the first trading day's drift, not immediately at the prior month-end close.",
 "reasons": "The dollar amount needed to restore a target allocation is proportional to the weight deviation for a given portfolio value. The code uses that deviation to size the month-end trade and retains economically motivated threshold and reversal signals."
}

## Verdict

Accepted: all checks passed. Reviewer (refinement): The dollar amount needed to restore a target allocation is proportional to the weight deviation for a given portfolio value. The code uses that deviation to size the month-end trade and retains economically motivated threshold and reversal signals.

## Code change

```diff
--- previous best
+++ new
@@ -1,20 +1,3 @@
-"""Front-running rebalancing flows: Harvey, Mazzoleni and Melone, "The Unintended Consequences of Rebalancing".
-
-The position decided at the close of day t is long SPY and short IEF by the same amount when positive:
-
-    position = (m_threshold + m_calendar) / 2
-
-A simulated 60/40 stock-bond portfolio drifts with returns, drift(w) = w (1 + R_s) / (w (1 + R_s) + (1 - w)(1 + R_b)).
-Threshold signal: the drifted weight minus 60%, averaged over 26 portfolios that are each reset to 60% after a day
-on which their weight was at least delta away from it, delta = 0%, 0.1%, ..., 2.5%.
-Calendar signal: the drifted weight minus 60% of a portfolio reset to 60% after the last business day of each month.
-
-    m_threshold = -Threshold / 1.5%
-    m_calendar  = sign(-Calendar)                                    in the last five trading days of a month
-                = sign(Calendar on the 4th-last day of the previous month)   on the first trading day of a month
-                = 0                                                  otherwise
-"""
-
 import numpy as np
 import pandas as pd
 
@@ -23,12 +6,11 @@
 SCALE = 0.015
 WINDOW = 5  # trading days at the end of the month in which the calendar signal is traded
 THRESHOLD_SHARE = 0.5
-
+CALENDAR_SCALE = 0.005
 
 def drift(weight, stock_return, bond_return):
     grown = weight * (1.0 + stock_return)
     return grown / (grown + (1.0 - weight) * (1.0 + bond_return))
-
 
 def threshold_signal(stock_returns: pd.Series, bond_returns: pd.Series, target=TARGET, deltas=DELTAS) -> pd.Series:
     deltas = np.asarray(deltas, dtype=float)
@@ -41,7 +23,6 @@
         weights = np.where(np.abs(weights - target) >= deltas - 1e-12, target, drifted)
     return pd.Series(signal, index=stock_returns.index)
 
-
 def calendar_signal(stock_returns: pd.Series, bond_returns: pd.Series, last_day: pd.Series, target=TARGET) -> pd.Series:
     signal = np.empty(len(stock_returns))
     weight, previous_was_last = target, False
@@ -52,34 +33,37 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
-
-def position(stock_returns, bond_returns, days_to_month_end, target=TARGET, deltas=DELTAS, scale=SCALE,
-             window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
+def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, target=TARGET, deltas=DELTAS,
+             scale=SCALE, window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
     m_threshold = -threshold / scale
-    last_week = days_to_month_end <= window - 1
+
+    first_day = days_since_month_start == 0
+    last_week = days_to_month_end.between(0, window - 1) & ~first_day
     m_calendar = pd.Series(0.0, index=stock_returns.index)
-    m_calendar[last_week] = np.sign(-calendar[last_week])
-    month = stock_returns.index.to_period("M")
-    month_of_day = pd.Series(month, index=stock_returns.index)
-    first_day = month_of_day.ne(month_of_day.shift(1))
-    # one value per month (its 4th-last day when the window is five days), carried to the following month
-    previous = calendar.where(days_to_month_end == window - 2).groupby(month).max().shift(1)
-    reversal = pd.Series(previous.reindex(month).to_numpy(), index=stock_returns.index)
-    m_calendar[first_day] = np.sign(reversal[first_day]).fillna(0.0)
-    return threshold_share * m_threshold + (1 - threshold_share) * m_calendar
+    m_calendar[last_week] = (-calendar[last_week] / CALENDAR_SCALE).clip(-1.0, 1.0)
 
+    month = stock_returns.index.to_period('M')
+    reference_day = days_to_month_end == window - 2
+    reference = calendar[reference_day].groupby(month[reference_day.to_numpy()]).max()
+    reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
+                         index=stock_returns.index[first_day.to_numpy()])
+    m_calendar[first_day] = np.sign(reversal).fillna(0.0)
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
-    data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
-    close = data["$close"].unstack("instrument")[["SPY", "IEF"]].astype(float).dropna()
-    returns = close.pct_change().dropna()
-    to_end = data["$days_to_month_end"].xs("SPY", level="instrument").reindex(returns.index)
-    values = position(returns["SPY"], returns["IEF"], to_end)
-    result = pd.DataFrame({"position": values.reindex(data.index.get_level_values("datetime")).to_numpy()}, index=data.index)
-    result.to_hdf("result.h5", key="data", mode="w")
+    data = pd.read_hdf('daily_pv.h5', key='data')
+    result = pd.DataFrame({'position': 0.0}, index=data.index)
+    if not data.empty:
+        close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
+        returns = close.pct_change(fill_method=None).dropna()
+        if not returns.empty:
+            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
+                              spy['$days_since_month_start'])
+            result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
+    result.to_hdf('result.h5', key='data', mode='w')
 
-
-if __name__ == "__main__":
+if __name__ == '__main__':
     calculate_position()
```
