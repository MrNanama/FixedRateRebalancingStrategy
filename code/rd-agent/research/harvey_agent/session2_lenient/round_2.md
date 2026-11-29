# Round 2: rejected

**Change:** Give the existing month-end calendar trade 50% more weight at quarter-end and 25% less weight at other month-ends. Leave the threshold signal and the first-day reversal unchanged.

**Reason:** The baseline gives every month-end the same calendar exposure, but the paper reports stronger predictability near quarter-end. The two multipliers average to one across the three month-ends in a typical quarter, so the test primarily reallocates exposure rather than raising it across the board.

**Learned from earlier rounds:** Round 1's inverse-volatility sizing lowered both gross and net Sharpe, even though it reduced turnover. The next test should distinguish days by expected rebalancing pressure rather than by recent spread volatility.

**Economic mechanism:** Relative stock and bond returns cause balanced portfolios to drift from their target weights. Rebalancing creates demand for the lagging asset and selling pressure on the leading asset. That pressure can be stronger when monthly and quarterly rebalancers trade at the same time, and it can partly reverse after the month turns.

**Justification:** The quarter-end multiplier changes the size, not the direction, of the existing trade. It uses the calendar to identify when more institutions may be rebalancing in the same direction. It does not assume that the first-day reversal also scales up.

**Formula:** Compute adjusted close-to-close simple returns and use the supplied threshold_signal and calendar_signal functions unchanged, with target 0.60, threshold deltas 0, 0.001, ..., 0.025, and last_day = ($days_to_month_end == 0). Call the outputs T_t and C_t. Define M_t in this order: (1) on the first trading day of the month, M_t = sign(C on the previous month's day with $days_to_month_end == 3), or zero if that reference is unavailable; (2) otherwise, if 0 <= $days_to_month_end <= 4, M_t = -sign(C_t) times 1.50 if 0 <= $days_to_quarter_end <= 4 and times 0.75 otherwise; (3) on all other days, M_t = 0. The position decided at close t is clip(0.5 * (-T_t / 0.015) + 0.5 * M_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.65, "sharpe_before_costs": 0.733, "sharpe_if_traded_next_open_to_close": 0.401, "return_per_year": 0.0678, "volatility_per_year": 0.1042, "max_drawdown": -0.1304, "position_traded_per_year": 43.4, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

Against the paper's starting rule: {"sharpe_difference": -0.023, "share_of_resamples_better": 0.31, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 94%
Share of days on which the position differs: 24%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "Positions bet against stock\u2013bond returns that push balanced portfolios away from their target weights, give the month-end trade more weight when quarterly rebalancing coincides, and retain a first-day reversal signal.",
 "change_type": "refinement",
 "concerns": "The inherited threshold function tests pre-return weights, and the inherited calendar function resets after processing the first post-month-end return rather than immediately after month-end; both differ from the original narrative. Quarter-end amplification is plausible, but the code does not separately estimate quarterly portfolio drift.",
 "reasons": "The new multipliers change the size, not the direction, of the month-end trade based on the supplied quarter-end calendar. Direction still comes from simulated allocation drift, and the first-day reversal is not multiplied."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (refinement): The new multipliers change the size, not the direction, of the month-end trade based on the supplied quarter-end calendar. Direction still comes from simulated allocation drift, and the first-day reversal is not multiplied.

## Code change

```diff
--- previous best
+++ new
@@ -1,34 +1,15 @@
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
 
 TARGET = 0.60
 DELTAS = np.arange(26) * 0.001
 SCALE = 0.015
-WINDOW = 5  # trading days at the end of the month in which the calendar signal is traded
+WINDOW = 5
 THRESHOLD_SHARE = 0.5
-
 
 def drift(weight, stock_return, bond_return):
     grown = weight * (1.0 + stock_return)
     return grown / (grown + (1.0 - weight) * (1.0 + bond_return))
-
 
 def threshold_signal(stock_returns: pd.Series, bond_returns: pd.Series, target=TARGET, deltas=DELTAS) -> pd.Series:
     deltas = np.asarray(deltas, dtype=float)
@@ -37,10 +18,9 @@
     for i, (rs, rb) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy())):
         drifted = drift(weights, rs, rb)
         signal[i] = drifted.mean() - target
-        # the tiny allowance keeps "|w - target| >= delta" true when the two are equal apart from rounding
+        # The allowance preserves threshold equality apart from rounding.
         weights = np.where(np.abs(weights - target) >= deltas - 1e-12, target, drifted)
     return pd.Series(signal, index=stock_returns.index)
-
 
 def calendar_signal(stock_returns: pd.Series, bond_returns: pd.Series, last_day: pd.Series, target=TARGET) -> pd.Series:
     signal = np.empty(len(stock_returns))
@@ -52,34 +32,42 @@
         previous_was_last = bool(last)
     return pd.Series(signal, index=stock_returns.index)
 
-
-def position(stock_returns, bond_returns, days_to_month_end, target=TARGET, deltas=DELTAS, scale=SCALE,
-             window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
+def position(stock_returns, bond_returns, days_to_month_end, days_to_quarter_end, days_since_month_start,
+             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
     m_threshold = -threshold / scale
-    last_week = days_to_month_end <= window - 1
+
+    first_day = days_since_month_start == 0
+    month_end_window = days_to_month_end.between(0, window - 1) & ~first_day
+    quarter_end_window = days_to_quarter_end.between(0, window - 1)
     m_calendar = pd.Series(0.0, index=stock_returns.index)
-    m_calendar[last_week] = np.sign(-calendar[last_week])
-    month = stock_returns.index.to_period("M")
-    month_of_day = pd.Series(month, index=stock_returns.index)
-    first_day = month_of_day.ne(month_of_day.shift(1))
-    # one value per month (its 4th-last day when the window is five days), carried to the following month
-    previous = calendar.where(days_to_month_end == window - 2).groupby(month).max().shift(1)
-    reversal = pd.Series(previous.reindex(month).to_numpy(), index=stock_returns.index)
+    m_calendar[month_end_window] = -np.sign(calendar[month_end_window]) * np.where(
+        quarter_end_window[month_end_window], 1.50, 0.75
+    )
+
+    month = stock_returns.index.to_period('M')
+    reference_day = days_to_month_end == window - 2
+    reference = calendar[reference_day].groupby(month[reference_day.to_numpy()]).max()
+    reversal = pd.Series(reference.reindex(month - 1).to_numpy(), index=stock_returns.index)
     m_calendar[first_day] = np.sign(reversal[first_day]).fillna(0.0)
-    return threshold_share * m_threshold + (1 - threshold_share) * m_calendar
-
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
+        close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float)
+        # Compute returns before removing invalid pairs so missing closes cannot bridge dates.
+        returns = close.pct_change(fill_method=None)
+        returns = returns.loc[np.isfinite(returns).all(axis=1)]
+        if not returns.empty:
+            spy = data.xs('SPY', level='instrument').reindex(returns.index)
+            values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
+                              spy['$days_to_quarter_end'], spy['$days_since_month_start'])
+            result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
+    result.to_hdf('result.h5', key='data', mode='w')
 
-
-if __name__ == "__main__":
+if __name__ == '__main__':
     calculate_position()
```
