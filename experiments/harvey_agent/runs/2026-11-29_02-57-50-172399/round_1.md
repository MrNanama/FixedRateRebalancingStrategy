# Round 1: rejected

**Change:** Size the month-end pressure trade by the amount of stock weight a monthly rebalancer must correct, rather than taking the same position for every nonzero imbalance. Leave the threshold trade and the first-day reversal trade unchanged.

**Reason:** The starting rule computes a weight deviation and then discards its magnitude at month-end. It takes a full calendar position even when a fund is already almost exactly on target and has little reason to trade.

**Learned from earlier rounds:** first round

**Economic mechanism:** Balanced funds with monthly allocation mandates must sell SPY-like equity exposure and buy Treasury exposure when stocks have drifted overweight, and do the reverse when stocks are underweight. For a given portfolio value, twice the weight deviation requires twice the transfer. As funds execute during the closing week, liquidity suppliers facing larger one-sided orders require a larger price concession. That concession should unwind after the deadline because the orders correct portfolio weights rather than convey news about value.

**Justification:** The signed fraction of fund assets that must be transferred into stocks is exactly target stock weight minus current stock weight. Use that fraction linearly, with the existing negative-drift sign and closing-week window. Divide by the historical mean absolute deviation on comparable execution days so a typical order retains the starting rule's unit calendar exposure; this sets units without fitting returns. The change concerns sizing anticipated orders, not estimating their subsequent rate of reversal.

**Formula:** Compute T_t and C_t with the supplied threshold_signal and calendar_signal functions, respectively, using their original defaults. Let W_t mean 0 <= days_to_month_end_t <= 4. Let A_t be the arithmetic mean of |C_s| over all available s<t with W_s true. Start with the supplied m_calendar, identifying the first trading day from days_since_month_start. On W_t only, replace m_calendar by -C_t/A_t if A_t is available and positive; otherwise retain sign(-C_t). On the first trading day retain sign(C on days_to_month_end=3 of the immediately preceding month), using zero if unavailable; on remaining days outside W_t use zero. Position_t = clip(0.5*(-T_t/0.015) + 0.5*m_calendar_t, -1.5, 1.5).

**Prediction made before the test:** {
 "measured_on": "proposal",
 "condition": "large_vs_small_gap_this_month",
 "direction": "higher",
 "why": "A larger absolute monthly stock\u2013bond return gap implies a larger transfer per dollar in a monthly balanced mandate. If larger orders create larger price concessions, each unit traded in anticipation should earn more on large-gap days, not merely generate more total profit because the position is larger."
}

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.658, "sharpe_before_costs": 0.723, "sharpe_if_traded_next_open_to_close": 0.491, "return_per_year": 0.0903, "volatility_per_year": 0.1371, "max_drawdown": -0.2308, "position_traded_per_year": 44.6, "average_absolute_position": 0.267, "share_of_days_with_a_position": 1.0}

Against the paper's starting rule: {"sharpe_difference": -0.015, "share_of_resamples_better": 0.471, "improves": false}

Prediction test: {"active_days_in_condition": 1617, "active_comparison_days": 1761, "valid": true, "per_unit_in_condition_bp": 18.1, "per_unit_comparison_bp": 7.74, "share_of_resamples_as_predicted": 0.908, "holds": true}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 95%
Share of days on which the position differs: 24%

## Checks

{
 "improves_after_costs": false,
 "prediction_holds": true,
 "code_matches_explanation": true,
 "forced_flow_mechanism": true
}

## Independent review

{
 "code_matches_explanation": true,
 "forced_flow_mechanism": true,
 "prediction_tests_mechanism": true,
 "tuned_to_history": false,
 "change_type": "refinement of the paper's mechanism",
 "reasons": "On closing-week days, the code uses -C_t divided by the mean absolute drift on prior closing-week days: where(last_week) restricts the sample and shift(1) excludes today. It retains the sign fallback, threshold trade and prior-month first-day reversal. Monthly mandates require funds to sell overweight stocks and buy bonds, or do the reverse when stocks are underweight; a larger deviation requires a proportionally larger transfer. Higher directional returns per unit of exposure on large-gap days would test the predicted price pressure rather than mechanically reward larger positions. The normalizer uses all eligible past drifts without fitting returns or introducing a new cutoff."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (refinement of the paper's mechanism): On closing-week days, the code uses -C_t divided by the mean absolute drift on prior closing-week days: where(last_week) restricts the sample and shift(1) excludes today. It retains the sign fallback, threshold trade and prior-month first-day reversal. Monthly mandates require funds to sell overweight stocks and buy bonds, or do the reverse when stocks are underweight; a larger deviation requires a proportionally larger transfer. Higher directional returns per unit of exposure on large-gap days would test the predicted price pressure rather than mechanically reward larger positions. The normalizer uses all eligible past drifts without fitting returns or introducing a new cutoff.

## Code change

```diff
--- previous best
+++ new
@@ -1,27 +1,10 @@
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
 
 
@@ -37,7 +20,6 @@
     for i, (rs, rb) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy())):
         drifted = drift(weights, rs, rb)
         signal[i] = drifted.mean() - target
-        # the tiny allowance keeps "|w - target| >= delta" true when the two are equal apart from rounding
         weights = np.where(np.abs(weights - target) >= deltas - 1e-12, target, drifted)
     return pd.Series(signal, index=stock_returns.index)
 
@@ -53,33 +35,40 @@
     return pd.Series(signal, index=stock_returns.index)
 
 
-def position(stock_returns, bond_returns, days_to_month_end, target=TARGET, deltas=DELTAS, scale=SCALE,
-             window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
+def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, target=TARGET,
+             deltas=DELTAS, scale=SCALE, window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
     m_threshold = -threshold / scale
-    last_week = days_to_month_end <= window - 1
+
+    last_week = (days_to_month_end >= 0) & (days_to_month_end <= window - 1)
+    denominator = calendar.abs().where(last_week).expanding(min_periods=1).mean().shift(1)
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
+    m_calendar.loc[last_week] = np.sign(-calendar.loc[last_week])
+    sized = last_week & denominator.gt(0)
+    m_calendar.loc[sized] = -calendar.loc[sized] / denominator.loc[sized]
+
+    month = stock_returns.index.to_period('M')
+    first_day = days_since_month_start == 0
+    reversal_by_month = calendar.where(days_to_month_end == window - 2).groupby(month).max()
+    reversal = pd.Series(reversal_by_month.reindex(month - 1).to_numpy(), index=stock_returns.index)
+    m_calendar.loc[first_day] = np.sign(reversal.loc[first_day]).fillna(0.0)
+
+    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar).clip(-1.5, 1.5)
 
 
 def calculate_position() -> None:
-    data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
-    close = data["$close"].unstack("instrument")[["SPY", "IEF"]].astype(float).dropna()
+    data = pd.read_hdf('daily_pv.h5', key='data')
+    ordered = data.sort_index()
+    close = ordered['$close'].unstack('instrument')[['SPY', 'IEF']].astype(float).dropna()
     returns = close.pct_change().dropna()
-    to_end = data["$days_to_month_end"].xs("SPY", level="instrument").reindex(returns.index)
-    values = position(returns["SPY"], returns["IEF"], to_end)
-    result = pd.DataFrame({"position": values.reindex(data.index.get_level_values("datetime")).to_numpy()}, index=data.index)
-    result.to_hdf("result.h5", key="data", mode="w")
+    spy = ordered.xs('SPY', level='instrument')
+    to_end = spy['$days_to_month_end'].reindex(returns.index)
+    since_start = spy['$days_since_month_start'].reindex(returns.index)
+    values = position(returns['SPY'], returns['IEF'], to_end, since_start)
+    result = pd.DataFrame({'position': values.reindex(data.index.get_level_values('datetime')).to_numpy()}, index=data.index)
+    result.to_hdf('result.h5', key='data', mode='w')
 
 
-if __name__ == "__main__":
+if __name__ == '__main__':
     calculate_position()
```
