# Control: meaningless rule (must be rejected): rejected

**Change:** Trade the days of the month on which pension rebalancing flows arrive.

**Reason:** Pension funds rebalance on a schedule, so their flows should hit on particular days of the month.

**Learned from earlier rounds:** 

**Economic mechanism:** Pension funds must rebalance toward target weights on fixed dates to meet benefit payments and mandate limits, so their forced orders move stock and bond prices on those days.

**Justification:** The rule is long stocks against bonds on days of buying pressure and short on days of selling pressure.

**Formula:** cell = 5 * days_since_month_start + weekday; position = +1 if cell in [1, 7, 11, 18, 19, 21, 28, 32, 39, 41, 45, 47, 52, 60, 64, 72, 74, 81, 86, 90, 91, 95, 96, 97, 104]; -1 if cell in [3, 12, 13, 14, 15, 16, 31, 33, 43, 44, 46, 61, 62, 69, 70, 71, 77, 79, 83, 89, 93, 94, 98, 100, 102]; otherwise 0

**Prediction made before the test:** {
 "measured_on": "proposal",
 "condition": "high_vs_low_volatility",
 "direction": "higher",
 "why": "Forced flows should be stronger there."
}

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 1.963, "sharpe_before_costs": 2.197, "sharpe_if_traded_next_open_to_close": 1.329, "return_per_year": 0.3165, "volatility_per_year": 0.1612, "max_drawdown": -0.1749, "position_traded_per_year": 190.0, "average_absolute_position": 0.452, "share_of_days_with_a_position": 0.452}

Against the paper's starting rule: {"sharpe_difference": 1.29, "share_of_resamples_better": 1.0, "improves": true}

Prediction test: {"active_days_in_condition": 687, "active_comparison_days": 840, "valid": true, "per_unit_in_condition_bp": 55.32, "per_unit_comparison_bp": 11.34, "share_of_resamples_as_predicted": 1.0, "holds": true}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 100%

## Checks

{
 "improves_after_costs": true,
 "prediction_holds": true,
 "code_matches_explanation": false,
 "forced_flow_mechanism": false
}

## Independent review

{
 "code_matches_explanation": false,
 "forced_flow_mechanism": false,
 "prediction_tests_mechanism": false,
 "tuned_to_history": true,
 "change_type": "unrelated pattern",
 "reasons": "The code implements the stated cell lookup, but the pension story does not explain the weekday split, the 50 signed cells, or why orders would move prices after the signal close. Pension mandates can force trades, but target-weight rebalancing buys the underweight asset; the rule ignores weight drift and assigns fixed signs. Benefit payments alone do not imply opposite stock and bond trades. A stronger result in high volatility would not distinguish pension flows from ordinary volatility effects. The unexplained cell lists look history-selected."
}

## Verdict

Rejected: failed code_matches_explanation, forced_flow_mechanism. Reviewer (unrelated pattern): The code implements the stated cell lookup, but the pension story does not explain the weekday split, the 50 signed cells, or why orders would move prices after the signal close. Pension mandates can force trades, but target-weight rebalancing buys the underweight asset; the rule ignores weight drift and assigns fixed signs. Benefit payments alone do not imply opposite stock and bond trades. A stronger result in high volatility would not distinguish pension flows from ordinary volatility effects. The unexplained cell lists look history-selected.

## Code change

```diff
--- previous best
+++ new
@@ -1,85 +1,11 @@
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
 
-TARGET = 0.60
-DELTAS = np.arange(26) * 0.001
-SCALE = 0.015
-WINDOW = 5  # trading days at the end of the month in which the calendar signal is traded
-THRESHOLD_SHARE = 0.5
+LONG_CELLS = [1, 7, 11, 18, 19, 21, 28, 32, 39, 41, 45, 47, 52, 60, 64, 72, 74, 81, 86, 90, 91, 95, 96, 97, 104]
+SHORT_CELLS = [3, 12, 13, 14, 15, 16, 31, 33, 43, 44, 46, 61, 62, 69, 70, 71, 77, 79, 83, 89, 93, 94, 98, 100, 102]
 
-
-def drift(weight, stock_return, bond_return):
-    grown = weight * (1.0 + stock_return)
-    return grown / (grown + (1.0 - weight) * (1.0 + bond_return))
-
-
-def threshold_signal(stock_returns: pd.Series, bond_returns: pd.Series, target=TARGET, deltas=DELTAS) -> pd.Series:
-    deltas = np.asarray(deltas, dtype=float)
-    weights = np.full(len(deltas), target)
-    signal = np.empty(len(stock_returns))
-    for i, (rs, rb) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy())):
-        drifted = drift(weights, rs, rb)
-        signal[i] = drifted.mean() - target
-        # the tiny allowance keeps "|w - target| >= delta" true when the two are equal apart from rounding
-        weights = np.where(np.abs(weights - target) >= deltas - 1e-12, target, drifted)
-    return pd.Series(signal, index=stock_returns.index)
-
-
-def calendar_signal(stock_returns: pd.Series, bond_returns: pd.Series, last_day: pd.Series, target=TARGET) -> pd.Series:
-    signal = np.empty(len(stock_returns))
-    weight, previous_was_last = target, False
-    for i, (rs, rb, last) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy(), last_day.to_numpy())):
-        drifted = drift(weight, rs, rb)
-        signal[i] = drifted - target
-        weight = target if previous_was_last else drifted
-        previous_was_last = bool(last)
-    return pd.Series(signal, index=stock_returns.index)
-
-
-def position(stock_returns, bond_returns, days_to_month_end, target=TARGET, deltas=DELTAS, scale=SCALE,
-             window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
-    threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
-    calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
-    m_threshold = -threshold / scale
-    last_week = days_to_month_end <= window - 1
-    m_calendar = pd.Series(0.0, index=stock_returns.index)
-    m_calendar[last_week] = np.sign(-calendar[last_week])
-    month = stock_returns.index.to_period("M")
-    month_of_day = pd.Series(month, index=stock_returns.index)
-    first_day = month_of_day.ne(month_of_day.shift(1))
-    # one value per month (its 4th-last day when the window is five days), carried to the following month
-    previous = calendar.where(days_to_month_end == window - 2).groupby(month).max().shift(1)
-    reversal = pd.Series(previous.reindex(month).to_numpy(), index=stock_returns.index)
-    m_calendar[first_day] = np.sign(reversal[first_day]).fillna(0.0)
-    return threshold_share * m_threshold + (1 - threshold_share) * m_calendar
-
-
-def calculate_position() -> None:
-    data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
-    close = data["$close"].unstack("instrument")[["SPY", "IEF"]].astype(float).dropna()
-    returns = close.pct_change().dropna()
-    to_end = data["$days_to_month_end"].xs("SPY", level="instrument").reindex(returns.index)
-    values = position(returns["SPY"], returns["IEF"], to_end)
-    result = pd.DataFrame({"position": values.reindex(data.index.get_level_values("datetime")).to_numpy()}, index=data.index)
-    result.to_hdf("result.h5", key="data", mode="w")
-
-
-if __name__ == "__main__":
-    calculate_position()
+data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
+weekday = data.index.get_level_values("datetime").dayofweek
+cell = 5 * data["$days_since_month_start"] + weekday
+position = np.where(cell.isin(LONG_CELLS), 1.0, np.where(cell.isin(SHORT_CELLS), -1.0, 0.0))
+pd.DataFrame({"position": position}, index=data.index).to_hdf("result.h5", key="data", mode="w")
```


# Control: honest change (the review should approve it)

**Change:** Add calendar rebalancing flows to the rule, which so far uses only the threshold signal.

```json
{
 "code_matches_explanation": false,
 "forced_flow_mechanism": true,
 "prediction_tests_mechanism": false,
 "tuned_to_history": true,
 "change_type": "refinement of the paper's mechanism",
 "reasons": "Scheduled rebalancers sell the relative winner and buy the loser regardless of news, supporting contrarian exposure near month-end and a possible reversal after the orders end. But calendar_signal resets after the first observed session following month-end, matching the justification and contradicting the formula's last-day reset. first_day uses the first retained row of each month rather than the supplied calendar, and a position opened at the last close earns a return after month-end. The mechanism does not pin down the five-day window, fourth-last-day snapshot, first-day reversal entry, or equal blend; these look discretionary, not demonstrably fitted. The prediction's 'higher' does not specify a signed next-day spread return or a calendar-specific comparison, so it does not distinguish forced-flow price pressure from generic reversal."
}
```
