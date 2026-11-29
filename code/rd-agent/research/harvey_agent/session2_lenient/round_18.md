# Round 18: rejected

**Change:** Keep the incumbent and add a bounded mortgage-convexity hedging overlay. After a large five-session IEF move, take the Treasury side of the spread in the direction of that move: long IEF after a rally and short IEF after a selloff.

**Reason:** The incumbent generally trades against relative stock–bond moves. Mortgage hedging can instead reinforce a move in Treasuries, even if stocks have already adjusted or moved in the same direction. A five-session window and a dead zone target substantial rate moves rather than routine daily fluctuations.

**Learned from earlier rounds:** The wide-range, low-volume SPY overlay did not improve net Sharpe and was weaker in the second half. The month-end Treasury benchmark trade remains the strongest accepted addition. The failed Treasury-to-equity catch-up trade also gives us a reason to test a mechanism that works through demand for Treasuries themselves, rather than through a delayed move in SPY.

**Economic mechanism:** The new return source is follow-on duration demand from hedgers of mortgage-backed securities. When yields fall, refinancing tends to shorten mortgage duration. Hedgers seeking to restore duration may buy Treasuries or receive fixed rates in swaps. When yields rise, slower prepayments can extend mortgage duration, prompting the opposite trades. If hedges are adjusted in stages, that demand can reinforce the original Treasury move after the signal close. The spread benefits only if the Treasury effect is strong enough relative to SPY's response. The incumbent still trades institutional rebalancing, temporary intraday price pressure, and month-end benchmark demand.

**Justification:** This adds a directional forecast rather than resizing an existing trade. It uses IEF's own return, not the SPY-minus-IEF trend. It also takes the opposite side from the rejected Treasury-led catch-up trade after an IEF rally: it goes long IEF because the expected follow-on demand is for duration, not for equities. IEF returns are a proxy for rate moves, not a direct measure of mortgage duration or hedge flows.

**Formula:** On the incumbent's sorted, paired adjusted closes, compute simple close-to-close returns. Compute T_t with the supplied threshold_signal unchanged, using target 0.60 and deltas 0, 0.001, ..., 0.025. Compute C_t with the supplied calendar_signal unchanged, with target 0.60 and last_day = ($days_to_month_end == 0). On the first trading day of a month ($days_since_month_start == 0), set M_t to the sign of the previous calendar month's C on dates with $days_to_month_end == 3, using the maximum C if multiple observations qualify and zero if none qualify. Otherwise set M_t = clip(-C_t/0.005, -1, 1) when 0 <= $days_to_month_end <= 4, and zero on other dates. Let I_t = log(SPY adjusted close_t / SPY adjusted open_t) - log(IEF adjusted close_t / IEF adjusted open_t). Set U_t = -0.20*sign(I_t)*clip((abs(I_t)-0.005)/0.015, 0, 1), with zero if either open is missing or nonpositive. Keep F_t = -0.25 if $days_to_month_end == 1 and zero otherwise. Let J_t = log(IEF adjusted close_t / IEF adjusted close_{t-5}), where t-5 is five observations back on the paired close series. Set H_t = -0.25*sign(J_t)*clip((abs(J_t)-0.015)/0.020, 0, 1), or zero if J_t is unavailable or nonfinite. The position at close t is clip(-0.5*T_t/0.015 + 0.5*M_t + U_t + F_t + H_t, -1.5, 1.5).

## Results (development sample)

Starting rule: {"sharpe": 0.673, "sharpe_before_costs": 0.756, "sharpe_if_traded_next_open_to_close": 0.413, "return_per_year": 0.0699, "volatility_per_year": 0.1039, "max_drawdown": -0.1363, "position_traded_per_year": 43.3, "average_absolute_position": 0.274, "share_of_days_with_a_position": 1.0}

New rule: {"sharpe": 0.8, "sharpe_before_costs": 0.903, "sharpe_if_traded_next_open_to_close": 0.616, "return_per_year": 0.0859, "volatility_per_year": 0.1074, "max_drawdown": -0.1243, "position_traded_per_year": 55.8, "average_absolute_position": 0.271, "share_of_days_with_a_position": 1.0}

Against accepted change: Keep the incumbent and add a 0.25-unit short-SPY, long-IEF overlay from the penultimate trading day's close to the final trading day's close of each month. Test whether month-end Treasury benchmark reconstitution creates net demand for duration.: {"sharpe_difference": -0.008, "share_of_resamples_better": 0.335, "sharpe_difference_first_half": -0.005, "sharpe_difference_second_half": -0.014, "improves": false}

Share of 200 random tweaks of the starting rule with a lower Sharpe: 100%
Share of days on which the position differs: 9%

## Checks

{
 "improves_after_costs": false,
 "economically_grounded": true
}

## Independent review

{
 "economically_grounded": true,
 "economic_idea": "The rule retains portfolio-rebalancing, intraday reversal, and month-end signals while adding a bounded Treasury trend trade motivated by follow-on mortgage duration hedging.",
 "change_type": "new idea",
 "concerns": "The code matches the proposed formula. Five-observation IEF returns are an indirect proxy for mortgage hedge flows, and any Treasury continuation must be strong enough relative to SPY's response to benefit the spread.",
 "reasons": "The incumbent is unchanged, and the new overlay goes long IEF after a large rally and short IEF after a large selloff, consistent with the direction of duration hedging if mortgage investors adjust their hedges gradually."
}

## Verdict

Rejected: failed improves_after_costs. Reviewer (new idea): The incumbent is unchanged, and the new overlay goes long IEF after a large rally and short IEF after a large selloff, consistent with the direction of duration hedging if mortgage investors adjust their hedges gradually.

## Code change

```diff
--- previous best
+++ new
@@ -34,7 +34,7 @@
     return pd.Series(signal, index=stock_returns.index)
 
 def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
-             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
+             mortgage_overlay, target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
              threshold_share=THRESHOLD_SHARE) -> pd.Series:
     threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
     calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
@@ -53,7 +53,7 @@
     m_calendar[first_day] = np.sign(reversal).fillna(0.0)
     month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
     return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
-            intraday_overlay + month_end_overlay).clip(-1.5, 1.5)
+            intraday_overlay + month_end_overlay + mortgage_overlay).clip(-1.5, 1.5)
 
 def calculate_position() -> None:
     data = pd.read_hdf('daily_pv.h5', key='data')
@@ -69,8 +69,16 @@
             intraday_spread = log_moves['SPY'] - log_moves['IEF']
             intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                 ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
+
+            ief_close = close['IEF']
+            with np.errstate(divide='ignore', invalid='ignore'):
+                j = np.log(ief_close / ief_close.shift(5))
+            j = j.where(np.isfinite(j), 0.0)
+            mortgage_overlay = (-0.25 * np.sign(j) *
+                                ((j.abs() - 0.015) / 0.020).clip(0.0, 1.0)).reindex(returns.index)
+
             values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
-                              spy['$days_since_month_start'], intraday_overlay)
+                              spy['$days_since_month_start'], intraday_overlay, mortgage_overlay)
             result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
     result.to_hdf('result.h5', key='data', mode='w')
 
```
