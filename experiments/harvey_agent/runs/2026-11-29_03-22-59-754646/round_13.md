# Round 13: rejected

**Change:** Keep the incumbent unchanged and add a Treasury-led catch-up trade: after a large intraday IEF move on a day when SPY barely moves close to close, take the spread position that benefits if SPY subsequently moves in IEF's direction.

**Reason:** The opening-gap test asked whether a move already visible in both markets would persist. This tests whether a move visible mainly in Treasuries has yet to reach equities. The muted-SPY condition selects days with scope for catch-up rather than days when both legs have already reacted.

**Learned from earlier rounds:** The intraday fade improved net Sharpe in both halves. Following opposite-signed opening gaps did not, and the risk-budget overlay improved full-sample Sharpe but lost ground in the second half. Neither result supports assuming that a large relative move will continue after the close.

**Economic mechanism:** The new return source is delayed transmission of discount-rate news from Treasuries to equities. If falling yields lift IEF before equity investors fully reflect lower discount rates in stock prices, SPY can subsequently rise relative to IEF; rising yields imply the reverse. The spread only earns this payoff if equity catch-up exceeds any further same-direction move in IEF. The incumbent retains its institutional rebalancing and intraday liquidity-provision trades.

**Justification:** This is a separate directional forecast, not a change to the intraday fade. It uses the size of the Treasury session move and the absence of a large full-day equity move, not the sign of the intraday spread. It can therefore add a position even when the incumbent's intraday fade is zero. A large IEF move is only a proxy for discount-rate news: growth shocks or Treasury-specific flows may not produce the expected equity response.

**Formula:** Use the supplied incumbent code unchanged to compute the raw score B_t = -0.5*T_t/0.015 + 0.5*M_t + U_t, before its final clip. T_t is threshold_signal with target 0.60 and deltas 0, 0.001, ..., 0.025, and C_t is calendar_signal with target 0.60 and last_day = ($days_to_month_end == 0), both on the incumbent's paired simple close-to-close returns. On the first trading day ($days_since_month_start == 0), M_t is the sign of the previous calendar month's C on dates with $days_to_month_end == 3, taking the maximum C if multiple dates qualify and using zero if none qualify. Otherwise M_t = clip(-C_t/0.005,-1,1) when 0 <= $days_to_month_end <= 4, and zero on other dates. With I_t = log(SPY adjusted close / SPY adjusted open) - log(IEF adjusted close / IEF adjusted open), keep U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015,0,1), with zero for missing or nonpositive opens. For the new overlay, let J_t = log(IEF adjusted close_t / IEF adjusted open_t) and E_t = log(SPY adjusted close_t / SPY adjusted close_{t-1}), using the previous close on the incumbent's sorted paired close series. Set A_t = clip((abs(J_t)-0.0035)/0.0065,0,1) and Q_t = clip((0.010-abs(E_t))/0.005,0,1). Set H_t = 0.25*sign(J_t)*A_t*Q_t, or zero if J_t or E_t is unavailable or nonfinite. The position decided at close t is clip(B_t + H_t,-1.5,1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.763, "sharpe_before_costs": 0.862, "sharpe_if_traded_next_open_to_close": 0.603, "return_per_year": 0.0838, "volatility_per_year": 0.1097, "max_drawdown": -0.1271, "position_traded_per_year": 54.6, "average_absolute_position": 0.272, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the accepted rebalancing rule and add a bounded reversal trade against large SPY-versus-IEF moves from the open to the close. Do not fade the overnight portion of the day's move.: {"sharpe_difference": -0.001, "share_of_resamples_better": 0.459, "sharpe_difference_first_half": 0.004, "sharpe_difference_second_half": -0.009, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 99%
Share of days on which the position differs: 12%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains portfolio-rebalancing and intraday-reversal signals and adds a stock-versus-bond trade in the direction of a large intraday Treasury move when stocks have moved little close to close.",
 "change_type": "new idea",
 "concerns": "The code matches the proposal. A large IEF move can reflect growth news or Treasury-specific flows rather than a discount-rate shock, and a small net SPY move does not establish that equities were slow to respond. The spread benefits only if the next session's move in the stock-minus-bond spread is in the predicted direction.",
 "reasons": "The overlay tests a plausible cross-asset lead\u2013lag mechanism using prices available at the decision close, and it leaves the incumbent signals intact before the final position cap."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The overlay tests a plausible cross-asset lead–lag mechanism using prices available at the decision close, and it leaves the incumbent signals intact before the final position cap.

## Code change

```diff
--- previous best
+++ new
@@ -35,7 +35,7 @@
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
              target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
-             threshold_share=THRESHOLD_SHARE) -> pd.Series:
+             threshold_share=THRESHOLD_SHARE, *, catch_up_overlay=0.0) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
     m_threshold = -threshold / scale
@@ -51,7 +51,8 @@
     reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                          index=stock_returns.index[first_day.to_numpy()])
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
-    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay).clip(-1.5, 1.5)
+    raw_score = threshold_share * m_threshold + (1 - threshold_share) * m_calendar + intraday_overlay
+    return (raw_score + catch_up_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -67,8 +68,17 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+
+            j = log_moves['IEF'].where(close['IEF'].reindex(returns.index) > 0.0)
+            spy_close = close['SPY'].where(close['SPY'] > 0.0)
+            e = np.log(spy_close / spy_close.shift(1)).reindex(returns.index)
+            a = ((j.abs() - 0.0035) / 0.0065).clip(0.0, 1.0)
+            q = ((0.010 - e.abs()) / 0.005).clip(0.0, 1.0)
+            catch_up_overlay = (0.25 * np.sign(j) * a * q).where(np.isfinite(j) & np.isfinite(e), 0.0)
+
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay,
+                              catch_up_overlay=catch_up_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
