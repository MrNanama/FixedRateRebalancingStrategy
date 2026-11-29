# Round 11: rejected

**Change:** Keep the incumbent and add a slow long-SPY, short-IEF tilt when Treasuries have been a reliable equity hedge. Increase the tilt as the trailing stock–bond correlation becomes more negative, and leave it at zero when the correlation is nonnegative.

**Reason:** The incumbent trades temporary price pressure. This tests a different source of return: whether the insurance value of Treasuries lowers their expected return relative to equities. A six-month correlation estimate can change the position without requiring a fresh selloff, opening gap, or month-end event, and should add relatively little turnover.

**Learned from earlier rounds:** The intraday fade improved net Sharpe in both halves, but following opposite-signed opening gaps did not: net Sharpe fell from 0.765 to 0.727, with most of the deterioration in the second half. The lagged flight-to-safety tilt also failed. Neither result supports adding another trade keyed to the direction of a recent move.

**Economic mechanism:** When intermediate Treasuries tend to rally as stocks fall, investors may pay a premium to hold them because they cushion portfolio losses. That higher price can reduce Treasuries' prospective return relative to equities. The overlay seeks compensation for holding equity risk and giving up Treasury insurance; the incumbent still trades institutional rebalancing and temporary intraday price pressure.

**Justification:** This is a new directional forecast, not a volatility multiplier. It can establish a long spread position even when the incumbent is flat. Unlike the rejected flight-to-safety tilt, it requires neither an equity drawdown nor a Treasury rally: it measures how the two assets have moved together, not how far either has moved. Trailing correlation is a proxy for perceived hedge value, not a direct measure of what investors pay for it.

**Formula:** Use the supplied incumbent code unchanged through the calculation of its raw score, before the final clip. In notation, B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t, where T_t is the supplied threshold_signal with target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal using days_to_month_end == 0. On the first trading day of the month, M_t is the sign of the previous calendar month's C_t on the date with days_to_month_end == 3, using the maximum if multiple observations qualify and zero if none qualify. On other dates with days_to_month_end from 0 through 4, M_t = clip(-C_t/0.005, -1, 1); otherwise M_t = 0. With I_t = log(SPY adjusted close / SPY adjusted open) - log(IEF adjusted close / IEF adjusted open), U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), or zero if either open is missing or nonpositive. For the new overlay, let rho_t be the Pearson correlation of the last 126 paired daily simple adjusted close-to-close SPY and IEF returns ending at t-1. Set H_t = 0.35*clip(-rho_t/0.50, 0, 1), or zero if rho_t is unavailable or undefined. The position decided at close t is clip(B_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.604, "sharpe_before_costs": 0.681, "sharpe_if_traded_next_open_to_close": 0.394, "return_per_year": 0.0833, "volatility_per_year": 0.1378, "max_drawdown": -0.2018, "position_traded_per_year": 52.9, "average_absolute_position": 0.294, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the accepted rebalancing rule and add a bounded reversal trade against large SPY-versus-IEF moves from the open to the close. Do not fade the overnight portion of the day's move.: {"sharpe_difference": -0.16, "share_of_resamples_better": 0.124, "sharpe_difference_first_half": -0.319, "sharpe_difference_second_half": 0.085, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 86%
Share of days on which the position differs: 84%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains its rebalancing and intraday reversal signals and adds a long-SPY, short-IEF tilt when lagged stock\u2013Treasury returns are negatively correlated, using that correlation as a proxy for Treasury insurance value.",
 "change_type": "new idea",
 "concerns": "The code matches the proposal, but trailing correlation measures past co-movement, not the premium investors pay for Treasury insurance or how Treasuries behave specifically during equity selloffs.",
 "reasons": "The code adds a separate directional tilt based on 126 paired returns through the prior close: it is zero for nonnegative or unavailable correlation and rises to 0.35 as correlation becomes more negative. Investors' willingness to pay for an equity hedge gives the tilt a plausible economic basis, even though correlation alone does not establish a return premium."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The code adds a separate directional tilt based on 126 paired returns through the prior close: it is zero for nonnegative or unavailable correlation and rises to 0.35 as correlation becomes more negative. Investors' willingness to pay for an equity hedge gives the tilt a plausible economic basis, even though correlation alone does not establish a return premium.

## Code change

```diff
--- previous best
+++ new
@@ -34,7 +34,7 @@
     return pd.Series(signal, index=stock_returns.index)
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             hedge_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -51,7 +51,8 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay).clip(-1.5, 1.5)
+    raw_score = threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay
+    return (raw_score + hedge_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -67,8 +68,11 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+            rho = returns['SPY'].rolling(126, min_periods=126).corr(returns['IEF']).shift(1)
+            rho = rho.where(np.isfinite(rho))
+            hedge_overlay = (0.35 * (-rho / 0.50).clip(0.0, 1.0)).fillna(0.0)
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, hedge_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
